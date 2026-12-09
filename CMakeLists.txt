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

# Locate standalone OpenVINO C++ SDK (populated by ./scripts/fetch-openvino.sh)
set(_default_ov_dir "${CMAKE_SOURCE_DIR}/third_party/openvino")
if(DEFINED ENV{OPENVINO_DIR} AND NOT "$ENV{OPENVINO_DIR}" STREQUAL "")
    set(_default_ov_dir "$ENV{OPENVINO_DIR}")
endif()
set(OPENVINO_DIR "${_default_ov_dir}"
    CACHE PATH "Path to downloaded OpenVINO runtime SDK root (containing runtime/include and runtime/lib)")

set(OPENVINO_SRC_DIR "${CMAKE_SOURCE_DIR}/third_party/openvino_src"
    CACHE PATH "Fallback path to OpenVINO source tree if OPENVINO_DIR headers are absent")

set(_ov_include_dirs "")
if(EXISTS "${OPENVINO_DIR}/runtime/include/openvino/openvino.hpp")
    list(APPEND _ov_include_dirs
        "${OPENVINO_DIR}/runtime/include"
        "${CMAKE_SOURCE_DIR}/src"
    )
elseif(EXISTS "${OPENVINO_SRC_DIR}/src/inference/include/openvino/openvino.hpp")
    # Local include/ must appear before OpenVINO's src/core/include so version.hpp shim takes precedence
    list(APPEND _ov_include_dirs
        "${CMAKE_SOURCE_DIR}/include"
        "${OPENVINO_SRC_DIR}/src/inference/include"
        "${OPENVINO_SRC_DIR}/src/core/include"
        "${CMAKE_SOURCE_DIR}/src"
    )
else()
    message(FATAL_ERROR
        "OpenVINO C++ headers not found. Run ./scripts/fetch-openvino.sh "
        "or pass -DOPENVINO_DIR=/path/to/openvino.")
endif()

# Discover OpenVINO runtime library directory (zero .venv dependency)
set(_ov_lib_candidates "")
if(DEFINED ENV{OPENVINO_LIB_DIR} AND NOT "$ENV{OPENVINO_LIB_DIR}" STREQUAL "")
    list(APPEND _ov_lib_candidates "$ENV{OPENVINO_LIB_DIR}")
endif()
list(APPEND _ov_lib_candidates
    "${OPENVINO_DIR}/runtime/lib/intel64"
    "${CMAKE_SOURCE_DIR}/third_party/openvino_libs"
    "/opt/intel/openvino/runtime/lib/intel64"
    "/usr/local/lib"
    "/usr/lib64"
    "/usr/lib"
)

set(_detected_ov_lib_dir "")
foreach(_cand ${_ov_lib_candidates})
    if(EXISTS "${_cand}/libopenvino.so" OR EXISTS "${_cand}/libopenvino.so.2700")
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
        "Run ./scripts/fetch-openvino.sh or pass -DOPENVINO_LIB_DIR=/path/to/openvino/libs.")
endif()

if(NOT OPENVINO_LIB_DIR)
    get_filename_component(OPENVINO_LIB_DIR "${OPENVINO_LIBRARY}" DIRECTORY)
endif()

find_library(OPENVINO_TBB_LIBRARY
    NAMES tbb libtbb.so.12
    PATHS
        "${OPENVINO_DIR}/runtime/3rdparty/tbb/lib"
        "${OPENVINO_LIB_DIR}"
        "${OPENVINO_LIB_DIR}/../3rdparty/tbb/lib"
    NO_DEFAULT_PATH
)

set(_ov_rpath_dirs "${OPENVINO_LIB_DIR}")
if(OPENVINO_TBB_LIBRARY)
    get_filename_component(_ov_tbb_dir "${OPENVINO_TBB_LIBRARY}" DIRECTORY)
    list(APPEND _ov_rpath_dirs "${_ov_tbb_dir}")
endif()
list(REMOVE_DUPLICATES _ov_rpath_dirs)

# Auto-detect libopenvino_tokenizers.so
set(_tok_candidates
    "${OPENVINO_LIB_DIR}/libopenvino_tokenizers.so"
    "${OPENVINO_DIR}/runtime/lib/intel64/libopenvino_tokenizers.so"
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

target_include_directories(qwen4-ov-cpp PRIVATE ${_ov_include_dirs})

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
    BUILD_RPATH "${_ov_rpath_dirs}"
    INSTALL_RPATH "${_ov_rpath_dirs}"
    BUILD_WITH_INSTALL_RPATH FALSE
)
