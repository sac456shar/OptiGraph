#pragma once
#include <iostream>
#include <unordered_map>
#include "../Graph/ComputationGraph.hpp"
#include "../Core/Memory.hpp"
#include "../Optimizer/Passes.hpp"

namespace optigraph {
namespace engine {

struct MemoryBlock {
    void* ptr;
    size_t size;
    int freed_at_step; 
};

class ExecutionEngine {
    graph::ComputationGraph graph;
    core::ArenaAllocator arena;
    std::vector<MemoryBlock> dynamic_pool;

public:
    ExecutionEngine(graph::ComputationGraph g) : graph(g), arena(1024 * 1024 * 50) {}

    void build() {
        optimizer::GraphOptimizer::apply_passes(graph);
        std::cout << "\n--- Running Advanced Memory Planner (Liveness Analysis) ---\n";
        
        std::unordered_map<std::string, int> tensor_last_use;
        for (size_t step = 0; step < graph.ops.size(); ++step) {
            for (auto& input : graph.ops[step]->inputs) tensor_last_use[input->name] = step;
        }

        for (size_t step = 0; step < graph.ops.size(); ++step) {
            auto op = graph.ops[step];
            
            for (auto& output_tensor : op->outputs) {
                size_t req_bytes = output_tensor->get_size_bytes();
                void* assigned_ptr = nullptr;

                for (auto& block : dynamic_pool) {
                    if (block.freed_at_step != -1 && block.freed_at_step < step && block.size >= req_bytes) {
                        assigned_ptr = block.ptr;
                        block.freed_at_step = -1; 
                        std::cout << "  [Reused] Block of " << block.size << " bytes for Tensor: " << output_tensor->name << "\n";
                        break;
                    }
                }

                if (!assigned_ptr) {
                    assigned_ptr = arena.allocate(req_bytes);
                    dynamic_pool.push_back({assigned_ptr, req_bytes, -1});
                    std::cout << "  [Allocated] " << req_bytes << " bytes for Tensor: " << output_tensor->name << "\n";
                }
                output_tensor->data = assigned_ptr;
            }

            for (auto& input_tensor : op->inputs) {
                if (tensor_last_use[input_tensor->name] == step) {
                    for (auto& block : dynamic_pool) {
                        if (block.ptr == input_tensor->data) {
                            block.freed_at_step = step;
                            std::cout << "  [Freed] Tensor " << input_tensor->name << " memory returned to pool.\n";
                            break;
                        }
                    }
                }
            }
        }
        std::cout << "  Total Peak Memory Arena Used: " << arena.get_used_memory() / 1024.0 << " KB\n";
    }

    void execute() {
        std::cout << "\n--- Starting Inference Execution ---\n";
        for (const auto& op : graph.ops) op->execute();
        std::cout << "--- Inference Complete ---\n";
    }
};

} 
}