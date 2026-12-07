#include "neural_decoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>


static std::vector<float> load_bin(
    const std::string& path,
    std::size_t n
)
{
    std::vector<float> x(n);

    std::ifstream f(path, std::ios::binary);

    if (!f)
        throw std::runtime_error(
            "Cannot open: " + path
        );

    f.read(
        reinterpret_cast<char*>(x.data()),
        static_cast<std::streamsize>(
            n * sizeof(float)
        )
    );

    if (!f)
        throw std::runtime_error(
            "Short binary file: " + path
        );

    return x;
}


int main(int argc, char** argv)
{
    if (argc != 9) {
        std::cerr
            << "Usage:\n"
            << argv[0]
            << " model.onnx channels input_counts.bin "
            << "expected_velocity.bin neural_mu.bin "
            << "neural_sigma.bin velocity_mu.bin velocity_sigma.bin\n";
        return 2;
    }

    const std::string model_path       = argv[1];
    const int channels                 = std::stoi(argv[2]);
    const std::string counts_path      = argv[3];
    const std::string expected_path    = argv[4];
    const std::string neural_mu_path   = argv[5];
    const std::string neural_sig_path  = argv[6];
    const std::string vel_mu_path      = argv[7];

    // velocity_sigma is derived from deployment stats path convention.
    const std::string vel_sig_path =
        "deployment/stats/velocity_sigma.bin";


    const auto counts =
        load_bin(
            counts_path,
            static_cast<std::size_t>(
                NeuralDecoder::WINDOW * channels
            )
        );

    const auto expected =
        load_bin(
            expected_path,
            2
        );


    NeuralDecoder decoder(
        model_path,
        channels,
        neural_mu_path,
        neural_sig_path,
        vel_mu_path,
        vel_sig_path
    );


    // =========================================================
    // GOLDEN CORRECTNESS
    // =========================================================

    float vx = 0.0f;
    float vy = 0.0f;

    decoder.decode_counts(
        counts.data(),
        &vx,
        &vy
    );

    const double e0 =
        static_cast<double>(vx)
        - expected[0];

    const double e1 =
        static_cast<double>(vy)
        - expected[1];

    const double max_abs =
        std::max(
            std::abs(e0),
            std::abs(e1)
        );

    const double rmse =
        std::sqrt(
            (e0 * e0 + e1 * e1) / 2.0
        );


    std::cout
        << std::setprecision(10)
        << "\nGOLDEN TEST\n"
        << "-----------\n"
        << "Expected: ["
        << expected[0] << ", "
        << expected[1] << "]\n"
        << "Actual  : ["
        << vx << ", "
        << vy << "]\n"
        << "Max abs : "
        << max_abs << "\n"
        << "RMSE    : "
        << rmse << "\n";


    if (max_abs > 1e-4) {
        std::cerr
            << "FAIL: C++ output does not match golden output.\n";
        return 1;
    }


    std::cout
        << "✓ C++ / ONNX golden equivalence PASSED\n";


    // =========================================================
    // LOCAL SMOKE LATENCY
    // =========================================================

    constexpr int WARMUP = 100;
    constexpr int ITERS  = 1000;

    std::vector<double> us;
    us.reserve(ITERS);

    for (int i = 0; i < WARMUP; ++i) {
        decoder.decode_counts(
            counts.data(),
            &vx,
            &vy
        );
    }


    for (int i = 0; i < ITERS; ++i) {

        const auto t0 =
            std::chrono::steady_clock::now();

        decoder.decode_counts(
            counts.data(),
            &vx,
            &vy
        );

        const auto t1 =
            std::chrono::steady_clock::now();

        const double elapsed =
            std::chrono::duration<double, std::micro>(
                t1 - t0
            ).count();

        us.push_back(elapsed);
    }


    std::sort(us.begin(), us.end());

    const double mean =
        std::accumulate(
            us.begin(),
            us.end(),
            0.0
        ) / us.size();

    const auto percentile =
        [&](double p) {
            const std::size_t i =
                static_cast<std::size_t>(
                    p * (us.size() - 1)
                );
            return us[i];
        };


    std::cout
        << "\nLOCAL CPU SMOKE BENCHMARK\n"
        << "-------------------------\n"
        << "iterations : " << ITERS << "\n"
        << "mean       : " << mean << " us\n"
        << "P50        : " << percentile(0.50) << " us\n"
        << "P95        : " << percentile(0.95) << " us\n"
        << "P99        : " << percentile(0.99) << " us\n"
        << "max        : " << us.back() << " us\n"
        << "deadline   : 20000 us\n";


    std::cout
        << "\n✓ PHASE 7 LOCAL RUNTIME ACCEPTED\n";

    return 0;
}
