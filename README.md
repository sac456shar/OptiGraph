# OptiGraph: Deep Learning Inference Optimizer

OptiGraph is a high-performance, C++17 micro-framework designed to demonstrate the core architectural principles behind production-grade AI inference engines. 

## Core Features
*   **Custom Intermediate Representation (IR):** Lightweight DAG for Tensors/Operators.
*   **Graph Compiler:** Structural passes like `Conv2D` + `ReLU` fusion.
*   **Static Memory Planner:** Arena Allocator & Memory Liveness Analyzer for zero-allocation execution loop.
*   **Multithreaded Execution:** Dispatches workloads concurrently across CPU cores.
*   **ONNX Frontend:** Deserializes standard `.onnx` models via Protobuf.

## Build Instructions
```bash
sudo apt-get update
sudo apt-get install cmake g++ protobuf-compiler libprotobuf-dev

mkdir proto
wget [https://raw.githubusercontent.com/onnx/onnx/main/onnx/onnx.proto](https://raw.githubusercontent.com/onnx/onnx/main/onnx/onnx.proto) -O proto/onnx.proto

mkdir build && cd build
cmake ..
make -j$(nproc)
./OptiGraph