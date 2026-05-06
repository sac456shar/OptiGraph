cmake_minimum_required(VERSION 3.15)
project(OptiGraph VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -ffast-math")

include_directories(include)

# 1. Find Threads
find_package(Threads REQUIRED)

# 2. Find Protobuf (Required for ONNX)
find_package(Protobuf REQUIRED)
include_directories(${Protobuf_INCLUDE_DIRS})

# 3. Generate C++ files from ONNX proto definition
protobuf_generate_cpp(PROTO_SRCS PROTO_HDRS proto/onnx.proto)
include_directories(${CMAKE_CURRENT_BINARY_DIR})

add_executable(OptiGraph src/main.cpp ${PROTO_SRCS})
target_link_libraries(OptiGraph PRIVATE Threads::Threads ${Protobuf_LIBRARIES})