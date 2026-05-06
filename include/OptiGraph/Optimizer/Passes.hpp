#pragma once
#include <iostream>
#include "../Graph/ComputationGraph.hpp"
#include "../IR/Operators.hpp"

namespace optigraph {
namespace optimizer {

class GraphOptimizer {
public:
    static void apply_passes(graph::ComputationGraph& graph) {
        std::cout << "\n--- Running Compiler Optimization Passes ---\n";
        fuse_conv_relu(graph);
    }

private:
    static void fuse_conv_relu(graph::ComputationGraph& graph) {
        std::cout << "  -> Pass 1: Operator Fusion (Conv + ReLU)\n";
        std::vector<std::shared_ptr<ir::Operator>> optimized_ops;
        
        for (size_t i = 0; i < graph.ops.size(); ++i) {
            auto op = graph.ops[i];
            if (op->type == ir::OpType::Conv2D && i + 1 < graph.ops.size()) {
                auto next_op = graph.ops[i+1];
                if (next_op->type == ir::OpType::ReLU && op->outputs[0] == next_op->inputs[0]) {
                    std::cout << "     * Fused: " << op->name << " + " << next_op->name << "\n";
                    auto fused_op = std::make_shared<ir::FusedConvReLUOp>(op->name + "_fused");
                    fused_op->inputs = op->inputs;     
                    fused_op->outputs = next_op->outputs; 
                    optimized_ops.push_back(fused_op);
                    i++; 
                    continue;
                }
            }
            optimized_ops.push_back(op);
        }
        graph.ops = optimized_ops;
    }
};

} 
}