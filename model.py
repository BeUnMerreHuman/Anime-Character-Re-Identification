from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from transformers import AutoModel
from ultralytics import YOLO

_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))


class Letterbox:
    def __init__(self, size: int, fill: int = 128):
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        w, h = img.size
        scale = self.size / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resample = Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.BILINEAR
        img = img.resize((nw, nh), resample=resample)
        canvas = Image.new("RGB", (self.size, self.size), (self.fill, self.fill, self.fill))
        canvas.paste(img, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


class Embedder:
    def __init__(
        self, 
        model_path: str, 
        device: str | None = None,
        local_files_only: bool = False,
    ) -> None: 
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = (
            AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            .to(self.device)
            .eval()
        )
        self.config = self.model.config
        self.threshold = getattr(self.config, "threshold", None)
        self.transform = T.Compose([
            Letterbox(self.config.img_size, fill=self.config.letterbox_fill),
            T.ToTensor(),
            T.Normalize(self.config.normalize_mean, self.config.normalize_std),
        ])
        self._lock = threading.Lock()

    def _prep_crop(self, crop) -> torch.Tensor:
        img = crop if isinstance(crop, Image.Image) else Image.fromarray(crop)
        return self.transform(img)

    def embed_batch(self, raw_crops: list, max_batch: int = 64) -> np.ndarray:
        if not raw_crops:
            return np.empty((0, 0), np.float32)

        prepped = list(_POOL.map(self._prep_crop, raw_crops))

        out = []
        with self._lock, torch.no_grad():
            for i in range(0, len(prepped), max_batch):
                batch = torch.stack(prepped[i:i + max_batch]).to(self.device)
                emb = self.model(batch)
                if not isinstance(emb, torch.Tensor):
                    raise TypeError(f"Expected Tensor from embedder model, got {type(emb).__name__}")
                out.append(F.normalize(emb.float()).cpu().numpy())

        return np.concatenate(out)


class Detector:
    def __init__(self, weights: str, device: str | None = None) -> None: 
        self.weights = weights
        self.device = device
        self._model = YOLO(weights)
        self._lock = threading.Lock()

    @property
    def infer_kwargs(self) -> dict:
        return {"device": self.device}

    def new_tracking_model(self) -> YOLO:
        return YOLO(self.weights)

    def predict(self, image, conf: float | None = None, iou: float | None = None):
        kwargs = {"verbose": False}
        for key, val in (("device", self.device), ("conf", conf), ("iou", iou)):
            if val is not None:
                kwargs[key] = val

        with self._lock:
            res = self._model.predict(image, **kwargs)[0]

        b = res.boxes
        if b is None or len(b) == 0:
            return np.empty((0, 4), np.float32), np.array([], np.float32), np.array([], np.int64)

        boxes = b.xyxy.cpu().numpy()
        scores = b.conf.cpu().numpy()
        labels = b.cls.cpu().numpy().astype(np.int64)

        ok = ((boxes[:, 2] - boxes[:, 0]) >= 2) & ((boxes[:, 3] - boxes[:, 1]) >= 2)
        return boxes[ok], scores[ok], labels[ok]


def run_detector(
    detector: Detector,
    image,
    conf: float | None = None,
    iou: float | None = None,
):
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
    else:
        image = np.ascontiguousarray(image[:, :, ::-1])
    return detector.predict(image, conf=conf, iou=iou)


def load_pipeline(
    detector_weights: str = "models/best.pt",
    embedder_path: str = "models/embedder",
    local_files_only: bool = False,
):
    detector = Detector(detector_weights)
    embedder = Embedder(
        embedder_path,
        device=detector.device,
        local_files_only=local_files_only,
    )

    print(f"Detector: YOLO on {detector.device or 'auto'}")
    print(
        f"Embedder: Transformers on {embedder.device} "
        f"(img_size={embedder.config.img_size}, threshold={embedder.threshold})"
    )

    run_detector(detector, np.zeros((640, 640, 3), dtype=np.uint8))
    size = embedder.config.img_size
    run_embedder_batch(embedder, [np.zeros((size, size, 3), dtype=np.uint8)])
    return detector, embedder


def run_embedder_batch(
    embedder: Embedder,
    raw_crops: list,
    max_batch: int = 64,
) -> np.ndarray:
    return embedder.embed_batch(raw_crops, max_batch=max_batch)


def run_embedder(embedder: Embedder, raw_crop) -> np.ndarray:
    return run_embedder_batch(embedder, [raw_crop])[0]