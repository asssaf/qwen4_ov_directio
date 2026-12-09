#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEST_DIR="${OPENVINO_DIR:-${REPO_ROOT}/third_party/openvino}"
OV_PLATFORM="${OV_PLATFORM:-ubuntu24_x86_64}"
OV_VERSION="${OV_VERSION:-}"
OV_ARCHIVE_URL="${OV_ARCHIVE_URL:-}"
FORCE=0

LATEST_INDEX_URL="https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/latest.txt"

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Downloads and extracts the standalone OpenVINO C++ runtime (headers, libopenvino,
CPU/GPU plugins, libopenvino_tokenizers.so, and bundled oneTBB) with zero Python
dependencies into third_party/openvino/.

Options:
  --dir PATH        Destination directory (env: OPENVINO_DIR, default: third_party/openvino)
  --platform KEY    Target platform key in nightly index (env: OV_PLATFORM, default: ubuntu24_x86_64)
                    Examples: ubuntu24_x86_64, ubuntu22_x86_64, ubuntu26_x86_64, rhel9_x86_64
  --version VER     Specific nightly version (e.g. 2027.0.0.0.dev20261208)
  --url URL         Explicit archive URL (.tar.gz/.tgz)
  --force           Re-download and overwrite existing installation
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            DEST_DIR="$2"
            shift 2
            ;;
        --platform)
            OV_PLATFORM="$2"
            shift 2
            ;;
        --version)
            OV_VERSION="$2"
            shift 2
            ;;
        --url)
            OV_ARCHIVE_URL="$2"
            shift 2
            ;;
        --force)
            FORCE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[fetch-openvino] Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

for cmd in curl tar mkdir mktemp; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[fetch-openvino] Required tool not found: $cmd" >&2
        exit 1
    fi
done

resolve_url() {
    if [[ -n "$OV_ARCHIVE_URL" ]]; then
        echo "$OV_ARCHIVE_URL"
        return 0
    fi

    if [[ -n "$OV_VERSION" ]]; then
        local os_part=""
        local arch_part=""
        if [[ "$OV_PLATFORM" == *_x86_64 ]]; then
            os_part="${OV_PLATFORM%_x86_64}"
            arch_part="x86_64"
        elif [[ "$OV_PLATFORM" == *_arm64 ]]; then
            os_part="${OV_PLATFORM%_arm64}"
            arch_part="arm64"
        else
            echo "[fetch-openvino] Unsupported --platform format for --version: ${OV_PLATFORM}" >&2
            return 1
        fi
        echo "https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/nightly/${OV_VERSION}/openvino_genai_${os_part}_${OV_VERSION}_${arch_part}.tar.gz"
        return 0
    fi

    local index_body
    index_body="$(curl -fsSL "$LATEST_INDEX_URL")"
    local line
    line="$(printf '%s\n' "$index_body" | tr -d '\r' | grep -E "^${OV_PLATFORM}:" | head -n 1 || true)"
    if [[ -z "$line" ]]; then
        echo "[fetch-openvino] Platform '${OV_PLATFORM}' not found in ${LATEST_INDEX_URL}" >&2
        echo "[fetch-openvino] Available platforms:" >&2
        printf '%s\n' "$index_body" | tr -d '\r' | cut -d: -f1 | sed 's/^/  - /' >&2
        return 1
    fi
    echo "${line#*:}"
}

ARCHIVE_URL="$(resolve_url)"

is_installed() {
    [[ -f "${DEST_DIR}/runtime/include/openvino/openvino.hpp" ]] &&
    [[ -e "${DEST_DIR}/runtime/lib/intel64/libopenvino.so" || -e "${DEST_DIR}/runtime/lib/intel64/libopenvino.so.2700" ]] &&
    [[ -e "${DEST_DIR}/runtime/lib/intel64/libopenvino_tokenizers.so" ]] &&
    [[ -e "${DEST_DIR}/runtime/3rdparty/tbb/lib/libtbb.so.12" ]]
}

if [[ "$FORCE" -eq 0 ]] && is_installed; then
    if [[ -f "${DEST_DIR}/.openvino_source_url" ]] && [[ "$(cat "${DEST_DIR}/.openvino_source_url")" == "$ARCHIVE_URL" ]]; then
        echo "[fetch-openvino] OpenVINO runtime already present at ${DEST_DIR} (up to date)."
        exit 0
    elif [[ -z "$OV_VERSION" && -z "$OV_ARCHIVE_URL" ]]; then
        echo "[fetch-openvino] OpenVINO runtime already present at ${DEST_DIR} (pass --force to update)."
        exit 0
    fi
fi

mkdir -p "$(dirname "$DEST_DIR")"
WORK_TMP="$(mktemp -d "${TMPDIR:-/tmp}/fetch-openvino.XXXXXX")"
cleanup() {
    rm -rf "$WORK_TMP"
}
trap cleanup EXIT

TAR_PATH="${WORK_TMP}/openvino_runtime.tar.gz"
STAGE_DIR="${WORK_TMP}/stage"
mkdir -p "$STAGE_DIR"

echo "[fetch-openvino] Downloading ${ARCHIVE_URL}..."
curl -fSL "$ARCHIVE_URL" -o "$TAR_PATH"

echo "[fetch-openvino] Extracting runtime headers & C++ libraries..."
tar -xzf "$TAR_PATH" -C "$STAGE_DIR" --strip-components=1 --wildcards '*/runtime/*'

if [[ ! -f "${STAGE_DIR}/runtime/include/openvino/openvino.hpp" ]] ||
   [[ ! -e "${STAGE_DIR}/runtime/lib/intel64/libopenvino_tokenizers.so" ]]; then
    echo "[fetch-openvino] Extracted archive is missing expected runtime headers or libraries." >&2
    exit 1
fi

printf '%s\n' "$ARCHIVE_URL" > "${STAGE_DIR}/.openvino_source_url"

rm -rf "$DEST_DIR"
mv "$STAGE_DIR" "$DEST_DIR"

echo "[fetch-openvino] Installed OpenVINO runtime to ${DEST_DIR}"
echo "[fetch-openvino] Headers:    ${DEST_DIR}/runtime/include"
echo "[fetch-openvino] Libraries:  ${DEST_DIR}/runtime/lib/intel64"
echo "[fetch-openvino] Tokenizers: ${DEST_DIR}/runtime/lib/intel64/libopenvino_tokenizers.so"
