: ${IMAGE:=ghcr.io/asssaf/qwen4_ov_directio:latest}
: ${MODEL_PATH:=/var/cache/models/OpenVINO//Qwen4-35B-A3B-int4-ov}

docker run --rm -it \
      --device /dev/dri \
      --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
      -p 8000:8000 \
      -v "${MODEL_PATH}:/models" \
      ${IMAGE} "$@"
