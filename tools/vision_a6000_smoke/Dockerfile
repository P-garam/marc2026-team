FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

ARG DEBIAN_FRONTEND=noninteractive

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_AUTOINSTALL=false

# Build-time network access is used only to prepare the immutable test image.
# The compose service runs with network_mode: none.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        libgl1 \
        libglib2.0-0 \
    && python -m pip install --no-cache-dir ultralytics==8.4.115 \
    && python -m pip install --no-cache-dir \
        "git+https://github.com/ultralytics/CLIP.git@488e81a6711eea7346872b46ea928b367da8889d" \
    && python -m pip check \
    && python -c "import clip, cv2, numpy, torch, torchvision, ultralytics; assert torch.__version__.startswith('2.9.1'); assert torchvision.__version__.startswith('0.24.1'); assert ultralytics.__version__ == '8.4.115'" \
    && apt-get purge -y --auto-remove git \
    && rm -rf /var/lib/apt/lists/*

COPY run_smoke.py /opt/vision-smoke/run_smoke.py
COPY run_target_stability.py /opt/vision-smoke/run_target_stability.py
COPY run_selected_camera_precise.py /opt/vision-smoke/run_selected_camera_precise.py
COPY run_lightweight_label_audit.py /opt/vision-smoke/run_lightweight_label_audit.py
COPY target_stability_profiles.json /opt/vision-smoke/target_stability_profiles.json

WORKDIR /workspace

ENTRYPOINT ["python", "/opt/vision-smoke/run_smoke.py"]
