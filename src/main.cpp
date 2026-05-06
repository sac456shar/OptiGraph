#include <iostream>
#include <memory>
#include "OptiGraph/Core/Tensor.hpp"
#include "OptiGraph/IR/Operators.hpp"
#include "OptiGraph/Graph/ComputationGraph.hpp"
#include "OptiGraph/Engine/ExecutionEngine.hpp"
#include "OptiGraph/Frontend/ONNXParser.hpp"

using namespace optigraph;

int main() {
    std::cout << "==========================================\n";
    std::cout << "   OptiGraph: Deep Learning Compiler      \n";
    std::cout << "==========================================\n";

    graph::ComputationGraph graph;

    auto input_t = std::make_shared<core::Tensor>("input", std::vector<int>{1, 3, 224, 224}, core::DataType::FP32);
    auto hidden_t = std::make_shared<core::Tensor>("hidden", std::vector<int>{1, 64, 224, 224}, core::DataType::FP32);
    auto output_t = std::make_shared<core::Tensor>("output", std::vector<int>{1, 64, 224, 224}, core::DataType::FP32);

    graph.add_tensor(input_t);
    graph.add_tensor(hidden_t);
    graph.add_tensor(output_t);

    auto conv = std::make_shared<ir::Conv2DOp>("conv_layer_1");
    conv->inputs.push_back(input_t);
    conv->outputs.push_back(hidden_t);

    auto relu = std::make_shared<ir::ReLUOp>("relu_layer_1");
    relu->inputs.push_back(hidden_t);
    relu->outputs.push_back(output_t);

    graph.add_op(conv);
    graph.add_op(relu);

    engine::ExecutionEngine engine(graph);
    engine.build();
    engine.execute();

    return 0;
}