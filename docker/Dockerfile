# Multi-stage, zero-Python Dockerfile for qwen4-ov-cpp (CPU + Intel Arc GPU).
#
# Build from the repository root:
#   docker build -f docker/Dockerfile -t qwen4-ov-cpp .
#
# Optional build arguments:
#   --build-arg OV_VERSION=2027.0.0.0.dev20261208
#   --build-arg OV_ARCHIVE_URL=https://...
#   --build-arg TARGET_MARCH=native

ARG UBUNTU_VERSION=24.04

# -----------------------------------------------------------------------------
# Stage 1: Fetch standalone OpenVINO C++ SDK & build qwen4-ov-cpp
# -----------------------------------------------------------------------------
FROM ubuntu:${UBUNTU_VERSION} AS builder

ARG OV_PLATFORM=ubuntu24_x86_64
ARG OV_VERSION=""
ARG OV_ARCHIVE_URL=""
ARG TARGET_MARCH=x86-64-v3

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        curl \
        ca-certificates \
        tar \
        gzip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

COPY scripts/fetch-openvino.sh ./scripts/fetch-openvino.sh

RUN chmod +x ./scripts/fetch-openvino.sh \
    && OPENVINO_DIR=/opt/openvino \
       OV_PLATFORM="${OV_PLATFORM}" \
       OV_VERSION="${OV_VERSION}" \
       OV_ARCHIVE_URL="${OV_ARCHIVE_URL}" \
       ./scripts/fetch-openvino.sh

COPY CMakeLists.txt ./
COPY src ./src

RUN cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DOPENVINO_DIR=/opt/openvino \
        -DQWEN4_MARCH="${TARGET_MARCH}" \
    && cmake --build build -j"$(nproc)"

# Stage only the OpenVINO runtime libraries and plugins required by qwen4-ov-cpp
RUN mkdir -p /stage/opt/openvino/runtime/lib/intel64 \
             /stage/opt/openvino/runtime/3rdparty/tbb/lib \
    && cp -a /opt/openvino/runtime/lib/intel64/libopenvino.so* \
             /opt/openvino/runtime/lib/intel64/libopenvino_ir_frontend.so* \
             /opt/openvino/runtime/lib/intel64/libopenvino_intel_cpu_plugin.so \
             /opt/openvino/runtime/lib/intel64/libopenvino_intel_gpu_plugin.so \
             /opt/openvino/runtime/lib/intel64/libopenvino_tokenizers.so \
             /stage/opt/openvino/runtime/lib/intel64/ \
    && for f in libopenvino_auto_plugin.so \
                libopenvino_auto_batch_plugin.so \
                libopenvino_hetero_plugin.so \
                cache.json \
                plugins.xml; do \
           if [ -e "/opt/openvino/runtime/lib/intel64/${f}" ]; then \
               cp -a "/opt/openvino/runtime/lib/intel64/${f}" \
                     /stage/opt/openvino/runtime/lib/intel64/; \
           fi; \
       done \
    && cp -a /opt/openvino/runtime/3rdparty/tbb/lib/*.so* \
             /stage/opt/openvino/runtime/3rdparty/tbb/lib/

# -----------------------------------------------------------------------------
# Stage 2: Minimal Ubuntu 24.04 runtime with Intel OpenCL & Level Zero drivers
# -----------------------------------------------------------------------------
FROM ubuntu:${UBUNTU_VERSION} AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        ocl-icd-libopencl1 \
        clinfo \
    && mkdir -p /etc/apt/keyrings \
    && curl -fsSL "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x0C0E6AF955CE463C03FC51574D098D70AFBE5E1F" \
        -o /etc/apt/keyrings/kobuk-team-intel-graphics.asc \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/kobuk-team-intel-graphics.asc] https://ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu noble main" \
        > /etc/apt/sources.list.d/kobuk-team-intel-graphics.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        intel-opencl-icd \
        libze1 \
        libze-intel-gpu1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /stage/opt/openvino /opt/openvino
COPY --from=builder /src/build/qwen4-ov-cpp /usr/local/bin/qwen4-ov-cpp

RUN printf '/opt/openvino/runtime/lib/intel64\n/opt/openvino/runtime/3rdparty/tbb/lib\n' \
        > /etc/ld.so.conf.d/openvino.conf \
    && ldconfig \
    && chmod a+rx /usr/local/bin/qwen4-ov-cpp \
    && chmod -R a+rX /opt/openvino \
    && mkdir -p /models

ENV LD_LIBRARY_PATH=/opt/openvino/runtime/lib/intel64:/opt/openvino/runtime/3rdparty/tbb/lib \
    OV_TOKENIZERS_PATH=/opt/openvino/runtime/lib/intel64/libopenvino_tokenizers.so \
    MODEL_DIR=/models \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /models
EXPOSE 8000
VOLUME ["/models"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8000}/health" > /dev/null || exit 1

ENTRYPOINT ["/usr/local/bin/qwen4-ov-cpp"]
