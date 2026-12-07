cmake_minimum_required(VERSION 3.20)
project(nrd_phase8 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS /usr/include/onnxruntime /usr/local/include/onnxruntime
    REQUIRED
)

find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS /usr/lib /usr/local/lib
    REQUIRED
)

add_executable(nrd_stream_server stream_server.cpp)
target_include_directories(nrd_stream_server PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(nrd_stream_server PRIVATE ${ONNXRUNTIME_LIBRARY} pthread dl)
set_target_properties(nrd_stream_server PROPERTIES BUILD_RPATH "/usr/lib")
