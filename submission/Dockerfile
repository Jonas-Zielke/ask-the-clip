ARG BASE_IMAGE=python:3.12@sha256:2575347025c314e37d89d4b353904edbe1824a6117b8eeffe52254879e4f6146
FROM ${BASE_IMAGE}

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/app/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/opt/app/src \
    TORCH_CUDA_ARCH_LIST="8.0"

RUN python -m venv /opt/app/.venv
ENV PATH=/opt/app/.venv/bin:$PATH

COPY requirements.txt /opt/app/requirements.txt
RUN pip install --upgrade pip && pip install -r /opt/app/requirements.txt

COPY models/Qwen3-VL-4B-Instruct /opt/app/models/Qwen3-VL-4B-Instruct

COPY src /opt/app/src
COPY run.py /opt/app/run.py
COPY preflight.py /opt/app/preflight.py
COPY LICENSE /opt/app/LICENSE
COPY NOTICE /opt/app/NOTICE

COPY adapters /opt/app/adapters
COPY fusion_weights.json /opt/app/fusion_weights.json
COPY ego /opt/app/ego

RUN python /opt/app/preflight.py --build
