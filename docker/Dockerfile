# Lock CUDA version to 11.8 for compatibility with the test server
FROM nvidia/cuda:11.8.0-runtime-ubuntu20.04

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Print Python logs immediately in Docker
ENV PYTHONUNBUFFERED=1

# Install Python
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common curl ca-certificates \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-distutils \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.10 \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python \
    && ln -sf /usr/local/bin/pip /usr/local/bin/pip3 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies
RUN pip install --no-cache-dir "numpy<2" pillow tqdm \
    && pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118

# Copy your code and model artifact to the container
COPY . /app
WORKDIR /app

# Produce inference results
ENTRYPOINT ["python", "/app/main.py"]
