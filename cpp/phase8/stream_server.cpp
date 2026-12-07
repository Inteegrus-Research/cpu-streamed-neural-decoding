#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <netinet/in.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#pragma pack(push, 1)
struct NeuralHeader {
    char magic[4]; std::uint16_t version; std::uint16_t channels;
    std::uint64_t replay_seq; std::uint64_t source_index; std::uint64_t send_ns;
};
struct SeedHeader {
    char magic[4]; std::uint16_t version; std::uint16_t channels; std::uint16_t window; std::uint16_t reserved;
    std::uint64_t replay_seq; std::uint64_t source_index; std::uint64_t send_ns;
};
struct PredPacket {
    char magic[4]; std::uint16_t version; std::uint16_t reserved;
    std::uint64_t replay_seq; std::uint64_t source_index;
    std::uint64_t source_send_ns; std::uint64_t recv_ns;
    float inference_us; float total_us; float vx; float vy;
};
#pragma pack(pop)

static_assert(sizeof(NeuralHeader) == 32);
static_assert(sizeof(SeedHeader) == 36);
static_assert(sizeof(PredPacket) == 56);

std::atomic<bool> running{true};
void on_signal(int) { running = false; }

std::uint64_t now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

std::vector<float> read_bin(const std::string& path, std::size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    f.seekg(0, std::ios::end);
    const auto bytes = static_cast<std::size_t>(f.tellg());
    f.seekg(0);
    if (bytes != n * sizeof(float)) {
        std::ostringstream oss; oss << "wrong size for " << path << ": " << bytes << " bytes, expected " << n*sizeof(float);
        throw std::runtime_error(oss.str());
    }
    std::vector<float> x(n);
    f.read(reinterpret_cast<char*>(x.data()), static_cast<std::streamsize>(bytes));
    return x;
}

class CausalRuntime {
public:
    CausalRuntime(const std::string& model, std::size_t C,
                  std::vector<float> mu, std::vector<float> sigma,
                  std::vector<float> vmu, std::vector<float> vsigma)
        : C_(C), mu_(std::move(mu)), sigma_(std::move(sigma)),
          vmu_(std::move(vmu)), vsigma_(std::move(vsigma)),
          ring_(64*C), input_(64*C), input_shape_{1,64,static_cast<std::int64_t>(C)},
          env_(ORT_LOGGING_LEVEL_WARNING, "NRD_PHASE8"),
          memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        if (mu_.size()!=C_ || sigma_.size()!=C_ || vmu_.size()!=2 || vsigma_.size()!=2)
            throw std::runtime_error("deployment statistics have incorrect sizes");
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetIntraOpNumThreads(1); opts.SetInterOpNumThreads(1);
        session_ = std::make_unique<Ort::Session>(env_, model.c_str(), opts);
        auto in = session_->GetInputNameAllocated(0, allocator_);
        auto out = session_->GetOutputNameAllocated(0, allocator_);
        input_name_ = in.get(); output_name_ = out.get();
    }

    void reset() { initialized_ = false; ring_pos_ = 0; }

    std::array<float,2> seed(const float* w, double& us) {
        std::memcpy(ring_.data(), w, ring_.size()*sizeof(float));
        ring_pos_ = 63; initialized_ = true;
        return infer_window(ring_.data(), us);
    }

    std::array<float,2> push(const float* x, double& us) {
        if (!initialized_) throw std::runtime_error("sample received before SEED");
        ring_pos_ = (ring_pos_ + 1) % 64;
        std::memcpy(&ring_[ring_pos_*C_], x, C_*sizeof(float));
        for (std::size_t t=0; t<64; ++t) {
            const std::size_t src=(ring_pos_+1+t)%64;
            std::memcpy(&input_[t*C_], &ring_[src*C_], C_*sizeof(float));
        }
        return infer_window(input_.data(), us);
    }

private:
    std::array<float,2> infer_window(const float* w, double& us) {
        const auto t0=std::chrono::steady_clock::now();
        for (std::size_t t=0;t<64;++t) for (std::size_t c=0;c<C_;++c) {
            const float x=std::max(0.0f,w[t*C_+c]);
            input_[t*C_+c]=(std::sqrt(x)-mu_[c])/sigma_[c];
        }
        auto tensor=Ort::Value::CreateTensor<float>(memory_,input_.data(),input_.size(),input_shape_.data(),input_shape_.size());
        const char* ins[]={input_name_.c_str()}; const char* outs[]={output_name_.c_str()};
        auto result=session_->Run(Ort::RunOptions{nullptr},ins,&tensor,1,outs,1);
        const float* y=result[0].GetTensorData<float>();
        std::array<float,2> out{
            y[0]*vsigma_[0]+vmu_[0], y[1]*vsigma_[1]+vmu_[1]
        };
        const auto t1=std::chrono::steady_clock::now();
        us=std::chrono::duration<double,std::micro>(t1-t0).count();
        return out;
    }

    std::size_t C_; std::vector<float> mu_,sigma_,vmu_,vsigma_,ring_,input_; std::size_t ring_pos_=0; bool initialized_=false;
    std::array<std::int64_t,3> input_shape_;
    Ort::Env env_; Ort::AllocatorWithDefaultOptions allocator_; Ort::MemoryInfo memory_; std::unique_ptr<Ort::Session> session_;
    std::string input_name_,output_name_;
};

void send_pred(int sock,const sockaddr_in& dst,std::uint64_t replay_seq,std::uint64_t source_index,
               std::uint64_t source_ns,std::uint64_t recv_ns,float infer,float total,float vx,float vy) {
    PredPacket p{}; std::memcpy(p.magic,"PRED",4); p.version=1; p.reserved=0;
    p.replay_seq=replay_seq; p.source_index=source_index; p.source_send_ns=source_ns; p.recv_ns=recv_ns;
    p.inference_us=infer; p.total_us=total; p.vx=vx; p.vy=vy;
    ::sendto(sock,&p,sizeof(p),0,reinterpret_cast<const sockaddr*>(&dst),sizeof(dst));
}

int main(int argc,char**argv) {
    if (argc!=9) {
        std::cerr<<"Usage:\n"<<argv[0]<<" model.onnx channels neural_port telemetry_port neural_mu.bin neural_sigma.bin velocity_mu.bin velocity_sigma.bin\n";
        return 2;
    }
    const std::string model=argv[1]; const std::size_t C=std::stoul(argv[2]);
    const int neural_port=std::stoi(argv[3]); const int telemetry_port=std::stoi(argv[4]);
    try {
        CausalRuntime rt(model,C,read_bin(argv[5],C),read_bin(argv[6],C),read_bin(argv[7],2),read_bin(argv[8],2));
        int rx=socket(AF_INET,SOCK_DGRAM,0),tx=socket(AF_INET,SOCK_DGRAM,0);
        if(rx<0||tx<0) throw std::runtime_error("socket() failed");
        int reuse=1; setsockopt(rx,SOL_SOCKET,SO_REUSEADDR,&reuse,sizeof(reuse));
        sockaddr_in local{}; local.sin_family=AF_INET; local.sin_addr.s_addr=htonl(INADDR_LOOPBACK); local.sin_port=htons((std::uint16_t)neural_port);
        if(bind(rx,reinterpret_cast<const sockaddr*>(&local),sizeof(local))<0) throw std::runtime_error("bind failed");
        sockaddr_in dst{}; dst.sin_family=AF_INET; dst.sin_addr.s_addr=htonl(INADDR_LOOPBACK); dst.sin_port=htons((std::uint16_t)telemetry_port);

        std::filesystem::create_directories("results/phase8");
        std::ofstream csv("results/phase8/stream_log.csv");
        csv<<"replay_seq,source_index,source_send_ns,recv_ns,inference_us,total_us,vx,vy\n"<<std::fixed<<std::setprecision(9);
        std::vector<double> infer_hist,total_hist; infer_hist.reserve(5000); total_hist.reserve(5000);
        std::vector<std::uint8_t> buf(65535); std::uint64_t packets=0,bad=0; std::uint64_t resets=0;

        std::signal(SIGINT,on_signal); std::signal(SIGTERM,on_signal);
        std::cout<<"PHASE 8 C++ DECODER SERVER\n--------------------------\n"
                 <<"model      : "<<model<<"\nchannels   : "<<C<<"\nneural UDP : 127.0.0.1:"<<neural_port
                 <<"\ntelemetry  : 127.0.0.1:"<<telemetry_port<<"\nwaiting...\n";

        while(running) {
            sockaddr_in src{}; socklen_t slen=sizeof(src);
            const ssize_t n=recvfrom(rx,buf.data(),buf.size(),0,reinterpret_cast<sockaddr*>(&src),&slen);
            if(n<0) { if(!running) break; continue; }
            if(n==4 && std::memcmp(buf.data(),"DONE",4)==0) break;
            if(n==4 && std::memcmp(buf.data(),"RSET",4)==0) { rt.reset(); ++resets; continue; }

            std::uint64_t replay_seq=0,source_index=0,source_ns=0;
            std::array<float,2> y{}; double infer_us=0.0;
            bool ok=false;

            if(n>=static_cast<ssize_t>(sizeof(SeedHeader)) && std::memcmp(buf.data(),"SEED",4)==0) {
                SeedHeader h{}; std::memcpy(&h,buf.data(),sizeof(h));
                const std::size_t expected=sizeof(SeedHeader)+64ull*C*sizeof(float);
                if(h.version==1 && h.channels==C && h.window==64 && (std::size_t)n==expected) {
                    replay_seq=h.replay_seq; source_index=h.source_index; source_ns=h.send_ns;
                    y=rt.seed(reinterpret_cast<const float*>(buf.data()+sizeof(SeedHeader)),infer_us); ok=true;
                }
            } else if(n>=static_cast<ssize_t>(sizeof(NeuralHeader)) && std::memcmp(buf.data(),"NRD1",4)==0) {
                NeuralHeader h{}; std::memcpy(&h,buf.data(),sizeof(h));
                const std::size_t expected=sizeof(NeuralHeader)+C*sizeof(float);
                if(h.version==1 && h.channels==C && (std::size_t)n==expected) {
                    replay_seq=h.replay_seq; source_index=h.source_index; source_ns=h.send_ns;
                    y=rt.push(reinterpret_cast<const float*>(buf.data()+sizeof(NeuralHeader)),infer_us); ok=true;
                }
            }
            if(!ok) { ++bad; continue; }

            const auto recv_ns=now_ns();
            const double total_us=static_cast<double>(recv_ns-source_ns)/1000.0;
            csv<<replay_seq<<","<<source_index<<","<<source_ns<<","<<recv_ns<<","<<infer_us<<","<<total_us<<","<<y[0]<<","<<y[1]<<"\n";
            infer_hist.push_back(infer_us); total_hist.push_back(total_us); ++packets;
            send_pred(tx,dst,replay_seq,source_index,source_ns,recv_ns,(float)infer_us,(float)total_us,y[0],y[1]);
        }

        std::sort(infer_hist.begin(),infer_hist.end()); std::sort(total_hist.begin(),total_hist.end());
        auto pct=[](const std::vector<double>&v,double q){ if(v.empty())return 0.0; double p=q*(v.size()-1),f=p-(std::size_t)p; std::size_t i=(std::size_t)p; return i+1<v.size()?v[i]*(1-f)+v[i+1]*f:v[i]; };
        const double deadline=20000.0;
        const std::uint64_t misses=(std::uint64_t)std::count_if(total_hist.begin(),total_hist.end(),[&](double x){return x>deadline;});
        std::ofstream s("results/phase8/phase8_server_summary.json");
        s<<std::fixed<<std::setprecision(6)<<"{\n"
         <<"  \"packets\": "<<packets<<",\n  \"bad_packets\": "<<bad<<",\n  \"resets\": "<<resets<<",\n"
         <<"  \"deadline_us\": "<<deadline<<",\n  \"deadline_misses\": "<<misses<<",\n"
         <<"  \"inference_p50_us\": "<<pct(infer_hist,.50)<<",\n  \"inference_p99_us\": "<<pct(infer_hist,.99)<<",\n  \"inference_max_us\": "<<(infer_hist.empty()?0:infer_hist.back())<<",\n"
         <<"  \"e2e_p50_us\": "<<pct(total_hist,.50)<<",\n  \"e2e_p99_us\": "<<pct(total_hist,.99)<<",\n  \"e2e_max_us\": "<<(total_hist.empty()?0:total_hist.back())<<"\n}\n";
        csv.flush(); close(rx); close(tx);
        std::cout<<"\nPHASE 8 SERVER COMPLETE\npackets       : "<<packets<<"\nresets        : "<<resets<<"\n"
                 <<"bad packets   : "<<bad<<"\ninference P99 : "<<pct(infer_hist,.99)<<" us\nE2E P99       : "<<pct(total_hist,.99)
                 <<" us\nE2E max       : "<<(total_hist.empty()?0:total_hist.back())<<" us\ndeadline miss : "<<misses<<"\n";
        if(packets>0&&bad==0&&misses==0) std::cout<<"✓ PHASE 8 C++ STREAM ACCEPTED\n"; else std::cout<<"✗ PHASE 8 C++ STREAM NEEDS REVIEW\n";
        return (packets>0&&bad==0&&misses==0)?0:1;
    } catch(const std::exception&e) { std::cerr<<"FATAL: "<<e.what()<<"\n"; return 1; }
}
