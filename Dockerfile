# Imagem de runtime do monitoramento viário.
# PyTorch + CUDA 12.4 + cuDNN 9 já vêm da base oficial. O pip não reinstala o torch.

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MPLBACKEND=Agg \
    YOLO_CONFIG_DIR=/cache/ultralytics \
    TORCH_HOME=/cache/torch \
    MPLCONFIGDIR=/cache/matplotlib \
    HOME=/cache/home \
    TZ=America/Sao_Paulo

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        ffmpeg \
        fonts-dejavu-core \
        git \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        tzdata \
        util-linux \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && echo "$TZ" > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt

# Falha o build se o pip trocar o torch CUDA da imagem base.
RUN python -c "import torch; open('/tmp/torch_version','w').write(torch.__version__); assert torch.version.cuda, 'imagem base sem CUDA'" \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --upgrade-strategy only-if-needed -r /tmp/requirements.txt \
    && (pip uninstall -y opencv-python opencv-contrib-python >/dev/null 2>&1 || true) \
    && pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless==4.10.0.84 \
    && python -c "import torch; prev=open('/tmp/torch_version').read().strip(); assert torch.__version__==prev, (prev, torch.__version__); assert torch.version.cuda; import cv2, ultralytics, fastapi, onnx, sklearn, pandas, seaborn, yaml; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('cv2', cv2.__version__); print('ultralytics', ultralytics.__version__)"

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh \
    && mkdir -p /cache/ultralytics/weights /cache/torch /cache/matplotlib /cache/home /app/src

# Ultralytics baixa os pesos com curl. Camada separada para não reinstalar o PyTorch.
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY config.yaml /app/config.yaml
COPY configs /app/configs
COPY src /app/src

ENTRYPOINT ["/entrypoint.sh"]
CMD ["python", "-c", "import torch; print('cuda_available', torch.cuda.is_available())"]
