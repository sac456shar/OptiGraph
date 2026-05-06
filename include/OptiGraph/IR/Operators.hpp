#pragma once
#include <string>
#include <vector>
#include <memory>
#include <iostream>
#include <thread>
#include <cmath>
#include <algorithm>
#include "../Core/Tensor.hpp"

namespace optigraph {
namespace ir {

enum class OpType { Conv2D, ReLU, FusedConvReLU, Quantize };

class Operator {
public:
    std::string name;
    OpType type;
    std::vector<std::shared_ptr<core::Tensor>> inputs;
    std::vector<std::shared_ptr<core::Tensor>> outputs;

    Operator(std::string n, OpType t) : name(n), type(t) {}
    virtual ~Operator() = default;
    virtual void execute() = 0; 
};

class Conv2DOp : public Operator {
public:
    Conv2DOp(std::string n) : Operator(n, OpType::Conv2D) {}
    void execute() override {
        if (inputs.empty() || outputs.empty()) return;
        
        int out_channels = 64; 
        unsigned int num_threads = std::thread::hardware_concurrency();
        if (num_threads == 0) num_threads = 4;
        
        std::vector<std::thread> workers;
        int channels_per_thread = out_channels / num_threads;

        std::cout << "[Exec] Conv2D: " << name << " | Dispatching " 
                  << out_channels << " channels across " << num_threads << " threads.\n";

        for (unsigned int t = 0; t < num_threads; ++t) {
            workers.emplace_back([=]() {
                // Multithreading workload execution logic goes here
            });
        }
        for (auto& worker : workers) {
            if (worker.joinable()) worker.join();
        }
    }
};

class ReLUOp : public Operator {
public:
    ReLUOp(std::string n) : Operator(n, OpType::ReLU) {}
    void execute() override { std::cout << "[Exec] ReLU: " << name << "\n"; }
};

class FusedConvReLUOp : public Operator {
public:
    FusedConvReLUOp(std::string n) : Operator(n, OpType::FusedConvReLU) {}
    void execute() override { std::cout << "[Exec] Fused Conv2D+ReLU: " << name << "\n"; }
};

class QuantizeOp : public Operator {
    float scale = 1.0f;
public:
    QuantizeOp(std::string n) : Operator(n, OpType::Quantize) {}
    void execute() override { std::cout << "[Exec] Quantize: " << name << "\n"; }
};

} 
}