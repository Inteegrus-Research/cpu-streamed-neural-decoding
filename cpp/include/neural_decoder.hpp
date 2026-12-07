#pragma once

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>


class NeuralDecoder {
public:
    static constexpr int WINDOW = 64;

    NeuralDecoder(
        const std::string& model_path,
        int channels,
        const std::string& neural_mu_path,
        const std::string& neural_sigma_path,
        const std::string& velocity_mu_path,
        const std::string& velocity_sigma_path
    )
        : channels_(channels),
          env_(ORT_LOGGING_LEVEL_WARNING, "neural_decoder"),
          session_options_(),
          memory_info_("Cpu", OrtArenaAllocator, 0, OrtMemTypeDefault),
          session_(nullptr),
          input_(WINDOW * channels_, 0.0f),
          neural_mu_(channels_),
          neural_sigma_(channels_),
          velocity_mu_{0.0f, 0.0f},
          velocity_sigma_{1.0f, 1.0f},
          input_shape_{1, WINDOW, channels_},
          output_shape_{1, 2},
          input_value_(nullptr),
          output_value_(nullptr)
    {
        if (channels_ <= 0)
            throw std::runtime_error("Invalid channel count");

        load_vector(neural_mu_path, neural_mu_);
        load_vector(neural_sigma_path, neural_sigma_);
        load_fixed2(velocity_mu_path, velocity_mu_);
        load_fixed2(velocity_sigma_path, velocity_sigma_);

        for (float s : neural_sigma_) {
            if (!(s > 0.0f))
                throw std::runtime_error("Invalid neural sigma");
        }

        for (float s : velocity_sigma_) {
            if (!(s > 0.0f))
                throw std::runtime_error("Invalid velocity sigma");
        }

        session_options_.SetIntraOpNumThreads(1);
        session_options_.SetInterOpNumThreads(1);
        session_options_.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL
        );

        session_ = Ort::Session(
            env_,
            model_path.c_str(),
            session_options_
        );

        input_value_ = Ort::Value::CreateTensor<float>(
            memory_info_,
            input_.data(),
            input_.size(),
            input_shape_.data(),
            input_shape_.size()
        );

        output_value_ = Ort::Value::CreateTensor<float>(
            memory_info_,
            output_.data(),
            output_.size(),
            output_shape_.data(),
            output_shape_.size()
        );
    }


    void decode_counts(
        const float* counts,
        float* vx,
        float* vy
    )
    {
        // Raw spike count -> sqrt -> train-only normalization.
        for (int t = 0; t < WINDOW; ++t) {
            for (int c = 0; c < channels_; ++c) {

                const std::size_t i =
                    static_cast<std::size_t>(t) * channels_ + c;

                const float count =
                    std::max(counts[i], 0.0f);

                const float root =
                    std::sqrt(count);

                input_[i] =
                    (root - neural_mu_[c]) /
                    neural_sigma_[c];
            }
        }

        static const char* input_names[] = {"input"};
        static const char* output_names[] = {"velocity"};

        session_.Run(
            run_options_,
            input_names,
            &input_value_,
            1,
            output_names,
            &output_value_,
            1
        );

        // Normalized velocity -> physical velocity.
        *vx =
            output_[0] * velocity_sigma_[0]
            + velocity_mu_[0];

        *vy =
            output_[1] * velocity_sigma_[1]
            + velocity_mu_[1];
    }


    int channels() const noexcept {
        return channels_;
    }


private:
    template <typename T>
    static void load_vector(
        const std::string& path,
        std::vector<T>& out
    )
    {
        std::ifstream f(path, std::ios::binary);

        if (!f)
            throw std::runtime_error(
                "Cannot open: " + path
            );

        f.read(
            reinterpret_cast<char*>(out.data()),
            static_cast<std::streamsize>(
                out.size() * sizeof(T)
            )
        );

        if (!f)
            throw std::runtime_error(
                "Short binary file: " + path
            );
    }


    static void load_fixed2(
        const std::string& path,
        std::array<float, 2>& out
    )
    {
        std::ifstream f(path, std::ios::binary);

        if (!f)
            throw std::runtime_error(
                "Cannot open: " + path
            );

        f.read(
            reinterpret_cast<char*>(out.data()),
            2 * sizeof(float)
        );

        if (!f)
            throw std::runtime_error(
                "Short binary file: " + path
            );
    }


    int channels_;

    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::MemoryInfo memory_info_;
    Ort::Session session_;

    Ort::RunOptions run_options_{nullptr};

    std::vector<float> input_;

    std::vector<float> neural_mu_;
    std::vector<float> neural_sigma_;

    std::array<float, 2> velocity_mu_;
    std::array<float, 2> velocity_sigma_;
    std::array<float, 2> output_;

    std::array<int64_t, 3> input_shape_;
    std::array<int64_t, 2> output_shape_;

    Ort::Value input_value_;
    Ort::Value output_value_;
};
