# General Submission Guideline

## 1. Finalize Model Training

Ensure your model is fully trained and ready for inference before preparing the final submission. In this guideline we provide a toy dataset and a model checkpoint to showcase the submission preparation workflow and the input/output format.

The inference script expects the model artifact at:

```text
checkpoints/multibypass_dinov3_vits16_bs128_triplet_torchscript.pt
```

If the checkpoint file is not already present at that path, download it from the [v0.1.0 GitHub Release](https://github.com/CAMMA-public/multibypasstriplets2026_starter_kit/releases/tag/v0.1.0) before building the Docker image:

```bash
test -f checkpoints/multibypass_dinov3_vits16_bs128_triplet_torchscript.pt || (mkdir -p checkpoints && wget -O checkpoints/multibypass_dinov3_vits16_bs128_triplet_torchscript.pt https://github.com/CAMMA-public/multibypasstriplets2026_starter_kit/releases/download/v0.1.0/multibypass_dinov3_vits16_bs128_triplet_torchscript.pt)
```

## 2. Prepare the Inference Code
Here for simplicity, we wrap all neccesary steps into one main.py entry script. The `main.py` script handles the following tasks:

1. Read input data from `/data`.
2. Run MultiBypassTriplets2026 triplet inference.
3. Save predictions to `/results`.

This path convention is mandatory. The evaluation server will mount the official test dataset to `/data` and will mount a dedicated result directory for each team to `/results`. The submitted code should therefore hard-code or default to these container paths for inference.

The expected mounted input layout is:

```text
/data/
└── MultiBypass-4C-T40/
    ├── videos/
    │   └── C1V1/
    │       ├── 000000.jpg
    │       └── 000001.jpg
    └── label_files_challenge/
        └── C1V1.json
```

The prediction file is written to:

```text
/results/multibypass_triplet_predictions.json
```

The prediction file should be a JSON object keyed by video ID, then frame ID:

```json
{
  "C1V1": {
    "0": [0.001, 0.002, "... 85 scores total ..."],
    "1": [0.003, 0.004, "... 85 scores total ..."]
  }
}
```

Each frame prediction is an 85-length score vector ordered by triplet class ID. The score at index `0` is the score for triplet class `0`, the score at index `1` is for triplet class `1`, and so on through class `84`.

The source of the 85 triplet classes is the `multibypasst40` triplet mapping in `utils/triplet_mappings.py`, which enumerates triplet IDs `0` through `84`. The same value is used by the starter kit config as `--model.num_triplet_classes 85`.

## 3. Prepare the submission directory
The submission directory is intended to be self-contained and can be compressed directly into a zip file for submission. In this guideline, it includes:

- `Dockerfile`: container definition.
- `main.py`: inference entry point.
- `checkpoints/`: serialized model artifact used directly by `main.py`.

The Dockerfile only enforce the cuda 11.8 constraint for compatibility with the test server, please refer to below example:

```dockerfile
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

```

---

## 4. Test Your Docker Container Locally

Before submission, make sure the Docker image runs correctly with mounted data and result directories. Installing Docker please refer to https://docs.docker.com/engine/install/.

```bash
# Navigate to the submission directory
cd docker

# Build the Docker image
sudo docker build -t multibypass-submission .

# Run the container locally with the toy dataset
DATA_PATH=$PWD/toy_data
RES_PATH=$PWD/results
mkdir -p $RES_PATH
sudo docker run --rm --gpus all -v $DATA_PATH:/data:ro -v $RES_PATH:/results multibypass-submission
```

In this command, `DATA_PATH` and `RES_PATH` are only used by Docker on the host machine. The code inside the container still reads from `/data` and writes to `/results`.

For a CPU-only smoke test:

```bash
DATA_PATH=$PWD/toy_data
RES_PATH=$PWD/results
mkdir -p $RES_PATH
sudo docker run --rm -e DEVICE=cpu -v $DATA_PATH:/data:ro -v $RES_PATH:/results multibypass-submission
```

---

## 5. Create the Submission Zip

Create the final zip file from inside the submission directory. This puts `Dockerfile`, `main.py`, and `checkpoints/` at the zip root instead of nesting them under a top-level `docker/` folder:

```bash
cd docker
zip -r ../multibypass_submission.zip .
```

The submitted zip should include `Dockerfile`, `main.py`, `checkpoints/`, and any files needed for inference.

---

## 6. After Submission

Your Dockerfile will be executed on the test server with the following behavior:

- The server will set `DATA_PATH` to the official test data path on the host machine.
- The server will set `RES_PATH` to a dedicated result path for each team on the host machine.
- Docker will mount `$DATA_PATH` to `/data` inside the container.
- Docker will mount `$RES_PATH` to `/results` inside the container.
- Your predictions will be evaluated automatically based on the output in `/results`.
