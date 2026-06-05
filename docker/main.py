from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", "/data"))
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", "/results"))
MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        APP_DIR / "checkpoints" / "multibypass_dinov3_vits16_bs128_triplet_torchscript.pt",
    )
)

NUM_TRIPLET_CLASSES = 85
CLIP_LEN = int(os.environ.get("CLIP_LEN", "4"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))


@dataclass(frozen=True)
class FrameRecord:
    video_id: str
    frame_id: int
    image_path: Path
    raw_id: int | None = None


def select_device() -> torch.device:
    requested = os.environ.get("DEVICE", "auto").lower()
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(device: torch.device) -> torch.jit.ScriptModule:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    model = torch.jit.load(str(MODEL_PATH), map_location="cpu")
    model = model.to(device)
    model.eval()
    print(f"Loaded model artifact: {MODEL_PATH}")
    print(f"Using device: {device}")
    return model


def load_label_records(labels_dir: Path, videos_dir: Path) -> list[FrameRecord]:
    records: list[FrameRecord] = []
    for label_path in sorted(labels_dir.glob("*.json")):
        video_id = label_path.stem
        with label_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        for image_info in payload.get("images", []):
            frame_id = int(image_info["id"])
            file_name = image_info.get("file_name") or f"{frame_id:06d}.jpg"
            image_path = videos_dir / video_id / file_name
            if not image_path.exists():
                image_path = videos_dir / video_id / f"{frame_id:06d}.jpg"
            records.append(
                FrameRecord(
                    video_id=video_id,
                    frame_id=frame_id,
                    raw_id=image_info.get("raw_id"),
                    image_path=image_path,
                )
            )
    return records


def discover_frame_records(videos_dir: Path) -> list[FrameRecord]:
    records: list[FrameRecord] = []
    for video_dir in sorted(p for p in videos_dir.iterdir() if p.is_dir()):
        for image_path in sorted(video_dir.glob("*.jpg")):
            try:
                frame_id = int(image_path.stem)
            except ValueError:
                frame_id = len(records)
            records.append(FrameRecord(video_id=video_dir.name, frame_id=frame_id, image_path=image_path))
    return records


def find_records() -> list[FrameRecord]:
    root = DATA_DIR / "MultiBypass-4C-T40"
    videos_dir = root / "videos"
    labels_dir = root / "label_files_challenge"
    if labels_dir.exists():
        records = load_label_records(labels_dir, videos_dir)
        if records:
            return records
    if videos_dir.exists():
        return discover_frame_records(videos_dir)
    raise FileNotFoundError(f"Expected videos under {videos_dir}")


class MultiBypassInferenceDataset(Dataset):
    def __init__(self, records: list[FrameRecord]) -> None:
        self.records = records
        self.by_video_frame = {(r.video_id, r.frame_id): r.image_path for r in records}
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        frame_ids = list(range(max(0, record.frame_id - CLIP_LEN + 1), record.frame_id + 1))
        if len(frame_ids) < CLIP_LEN:
            frame_ids = [frame_ids[0]] * (CLIP_LEN - len(frame_ids)) + frame_ids
        images = []
        for frame_id in frame_ids:
            image_path = self.by_video_frame.get((record.video_id, frame_id), record.image_path)
            image = Image.open(image_path).convert("RGB")
            images.append(self.transform(image))
        return {
            "image": torch.stack(images),
            "video_id": record.video_id,
            "frame_id": record.frame_id,
            "raw_id": -1 if record.raw_id is None else int(record.raw_id),
            "file_name": record.image_path.name,
        }


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "video_id": [item["video_id"] for item in batch],
        "frame_id": [item["frame_id"] for item in batch],
        "raw_id": [item["raw_id"] for item in batch],
        "file_name": [item["file_name"] for item in batch],
    }


def run() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = select_device()
    records = find_records()
    dataset = MultiBypassInferenceDataset(records)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate)
    model = build_model(device)

    predictions: dict[str, dict[str, list[float]]] = {}
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            b, t, c, h, w = images.shape
            logits_ivt = model(images.view(b * t, c, h, w))
            probs = torch.sigmoid(logits_ivt).cpu()
            for i in range(b):
                scores = probs[i]
                if scores.numel() != NUM_TRIPLET_CLASSES:
                    raise ValueError(f"Expected {NUM_TRIPLET_CLASSES} triplet scores, got {scores.numel()}")
                video_id = str(batch["video_id"][i])
                frame_id = str(int(batch["frame_id"][i]))
                predictions.setdefault(video_id, {})[frame_id] = [
                    round(float(score), 6) for score in scores.tolist()
                ]

    output_path = RESULTS_DIR / "multibypass_triplet_predictions.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2)
    frame_count = sum(len(video_preds) for video_preds in predictions.values())
    print(f"Wrote {frame_count} frame predictions to {output_path}")


if __name__ == "__main__":
    run()
