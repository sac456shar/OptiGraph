#pragma once
#include <iostream>
#include <fstream>
#include <string>
#include "../Graph/ComputationGraph.hpp"
#include "../IR/Operators.hpp"
#include "onnx.pb.h" 

namespace optigraph {
namespace frontend {

class ONNXParser {
public:
    static graph::ComputationGraph parse(const std::string& filepath) {
        std::cout << "\n--- Parsing ONNX Model ---\n";
        onnx::ModelProto model;
        std::ifstream input(filepath, std::ios::in | std::ios::binary);
        if (!input) throw std::runtime_error("Failed to open ONNX file: " + filepath);
        if (!model.ParseFromIstream(&input)) throw std::runtime_error("Failed to parse ONNX protobuf.");

        const onnx::GraphProto& onnx_graph = model.graph();
        graph::ComputationGraph my_graph;
        std::cout << "Loaded Model: " << onnx_graph.name() << "\n";
        
        for (int i = 0; i < onnx_graph.node_size(); ++i) {
            const onnx::NodeProto& node = onnx_graph.node(i);
            if (node.op_type() == "Conv") my_graph.add_op(std::make_shared<ir::Conv2DOp>(node.name()));
            else if (node.op_type() == "Relu") my_graph.add_op(std::make_shared<ir::ReLUOp>(node.name()));
        }
        return my_graph; 
    }
};

} 
}