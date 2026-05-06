#pragma once
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <iostream>

namespace optigraph {
namespace core {

class ArenaAllocator {
    std::vector<uint8_t> memory_pool;
    size_t offset = 0;
public:
    explicit ArenaAllocator(size_t size) { 
        memory_pool.resize(size); 
    }
    
    void* allocate(size_t bytes) {
        // Align to 32 bytes for AVX/SIMD vectorization
        size_t alignment = 32;
        size_t padding = (alignment - (offset % alignment)) % alignment;
        
        if (offset + padding + bytes > memory_pool.size()) {
            throw std::bad_alloc();
        }
        
        offset += padding;
        void* ptr = memory_pool.data() + offset;
        offset += bytes;
        return ptr;
    }

    void reset() { offset = 0; }
    size_t get_used_memory() const { return offset; }
};

} // namespace core
} // namespace optigraph