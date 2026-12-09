cmake_minimum_required(VERSION 3.18)
project(qwen4-ov-cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)
include(FetchContent)

set(OPENVINO_SRC_DIR "${CMAKE_SOURCE_DIR}/third_party/openvino_src"
    CACHE PATH "Path to OpenVINO source tree providing C++ public headers")

if(NOT EXISTS "${OPENVINO_SRC_DIR}/src/inference/include/openvino/openvino.hpp")
    message(FATAL_ERROR
        "OpenVINO headers not found under OPENVINO_SRC_DIR=${OPENVINO_SRC_DIR}. "
        "Pass -DOPENVINO_SRC_DIR=/path/to/openvino.")
endif()

# Discover OpenVINO runtime library directory
set(_ov_lib_candidates "")
if(DEFINED ENV{OPENVINO_LIB_DIR} AND NOT "$ENV{OPENVINO_LIB_DIR}" STREQUAL "")
    list(APPEND _ov_lib_candidates "$ENV{OPENVINO_LIB_DIR}")
endif()
file(GLOB _venv_ov_libs "${CMAKE_SOURCE_DIR}/.venv/lib/python*/site-packages/openvino/libs")
list(APPEND _ov_lib_candidates ${_venv_ov_libs})
list(APPEND _ov_lib_candidates
    "/opt/intel/openvino/runtime/lib/intel64"
    "/usr/local/lib"
    "/usr/lib64"
    "/usr/lib"
)

set(_detected_ov_lib_dir "")
foreach(_cand ${_ov_lib_candidates})
    if(EXISTS "${_cand}/libopenvino.so.2700" OR EXISTS "${_cand}/libopenvino.so")
        set(_detected_ov_lib_dir "${_cand}")
        break()
    endif()
endforeach()

set(OPENVINO_LIB_DIR "${_detected_ov_lib_dir}"
    CACHE PATH "Directory containing libopenvino.so / libopenvino.so.2700 and plugins")

find_library(OPENVINO_LIBRARY
    NAMES openvino libopenvino.so.2700 libopenvino.so
    PATHS "${OPENVINO_LIB_DIR}"
    NO_DEFAULT_PATH
)
if(NOT OPENVINO_LIBRARY)
    find_library(OPENVINO_LIBRARY
        NAMES openvino libopenvino.so.2700 libopenvino.so
    )
endif()
if(NOT OPENVINO_LIBRARY)
    message(FATAL_ERROR
        "Could not find OpenVINO runtime library (libopenvino.so / libopenvino.so.2700). "
        "Pass -DOPENVINO_LIB_DIR=/path/to/openvino/libs.")
endif()

if(NOT OPENVINO_LIB_DIR)
    get_filename_component(OPENVINO_LIB_DIR "${OPENVINO_LIBRARY}" DIRECTORY)
endif()

find_library(OPENVINO_TBB_LIBRARY
    NAMES tbb libtbb.so.12
    PATHS "${OPENVINO_LIB_DIR}"
    NO_DEFAULT_PATH
)

# Auto-detect libopenvino_tokenizers.so
file(GLOB _venv_tok_libs
    "${CMAKE_SOURCE_DIR}/.venv/lib/python*/site-packages/openvino_tokenizers/lib/libopenvino_tokenizers.so")
set(_tok_candidates
    ${_venv_tok_libs}
    "${OPENVINO_LIB_DIR}/libopenvino_tokenizers.so"
    "/usr/local/lib/libopenvino_tokenizers.so"
    "/usr/lib64/libopenvino_tokenizers.so"
    "/usr/lib/libopenvino_tokenizers.so"
)
set(_detected_tok_so "")
foreach(_tok ${_tok_candidates})
    if(EXISTS "${_tok}")
        set(_detected_tok_so "${_tok}")
        break()
    endif()
endforeach()

# Third-party header-only libraries (cpp-httplib and nlohmann_json)
find_package(httplib QUIET)
if(NOT TARGET httplib::httplib)
    set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
    set(HTTPLIB_COMPILE OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        cpp_httplib
        GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
        GIT_TAG v0.18.3
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(cpp_httplib)
endif()

find_package(nlohmann_json QUIET)
if(NOT TARGET nlohmann_json::nlohmann_json)
    set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
    set(JSON_Install OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.11.3
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(nlohmann_json)
endif()

add_executable(qwen4-ov-cpp
    src/xml_meta.cpp
    src/ngram_direct_io.cpp
    src/chat_template.cpp
    src/prefix_cache.cpp
    src/qwen4_engine.cpp
    src/main.cpp
)

# Local include/ must appear before OpenVINO's src/core/include so version.hpp shim takes precedence
target_include_directories(qwen4-ov-cpp PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${OPENVINO_SRC_DIR}/src/inference/include"
    "${OPENVINO_SRC_DIR}/src/core/include"
    "${CMAKE_SOURCE_DIR}/src"
)

target_compile_options(qwen4-ov-cpp PRIVATE
    -O3
    -march=native
    -Wall
    -Wextra
)

if(NOT "${_detected_tok_so}" STREQUAL "")
    target_compile_definitions(qwen4-ov-cpp PRIVATE
        QWEN4_DEFAULT_TOKENIZERS_SO="${_detected_tok_so}"
    )
endif()

if(NOT "${OPENVINO_LIB_DIR}" STREQUAL "")
    target_compile_definitions(qwen4-ov-cpp PRIVATE
        QWEN4_DEFAULT_OV_LIB_DIR="${OPENVINO_LIB_DIR}"
    )
endif()

target_link_libraries(qwen4-ov-cpp PRIVATE
    "${OPENVINO_LIBRARY}"
    OpenMP::OpenMP_CXX
    Threads::Threads
    httplib::httplib
    nlohmann_json::nlohmann_json
    dl
)

if(OPENVINO_TBB_LIBRARY)
    target_link_libraries(qwen4-ov-cpp PRIVATE "${OPENVINO_TBB_LIBRARY}")
endif()

set_target_properties(qwen4-ov-cpp PROPERTIES
    BUILD_RPATH "${OPENVINO_LIB_DIR}"
    INSTALL_RPATH "${OPENVINO_LIB_DIR}"
    BUILD_WITH_INSTALL_RPATH FALSE
)
