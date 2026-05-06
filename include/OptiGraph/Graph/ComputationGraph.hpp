#pragma once
#include <vector>
#include <memory>
#include "../Core/Tensor.hpp"

namespace optigraph {
namespace ir { class Operator; } // Forward declaration

namespace graph {

class ComputationGraph {
public:
    std::vector<std::shared_ptr<core::Tensor>> tensors;
    std::vector<std::shared_ptr<ir::Operator>> ops;

    void add_tensor(std::shared_ptr<core::Tensor> t) { tensors.push_back(t); }
    void add_op(std::shared_ptr<ir::Operator> op) { ops.push_back(op); }
};

} 
}