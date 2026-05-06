#pragma once
#include <string>
#include <vector>
#include <numeric>

namespace optigraph {
namespace core {

enum class DataType { FP32, INT8 };

struct Tensor {
    std::string name;
    std::vector<int> shape;
    DataType dtype;
    void* data = nullptr;

    Tensor(std::string n, std::vector<int> s, DataType dt = DataType::FP32) 
        : name(n), shape(s), dtype(dt) {}

    size_t get_num_elements() const {
        if (shape.empty()) return 0;
        return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
    }

    size_t get_size_bytes() const {
        size_t element_size = (dtype == DataType::FP32) ? sizeof(float) : sizeof(int8_t);
        return get_num_elements() * element_size;
    }
};

} 
}