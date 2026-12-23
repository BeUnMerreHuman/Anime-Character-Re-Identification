from __future__ import annotations

import itertools
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import spaces
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
from huggingface_hub.errors import EntryNotFoundError
from PIL import Image
from transformers import AutoModel
from ultralytics import YOLO

DETECTOR_REPO_ID = "Be-Un-Merre-Human/Anime-Character-Detector"
DETECTOR_FILENAME = "best.pt"
EMBEDDER_REPO_ID = "Be-Un-Merre-Human/Anime-Character-Embedder"

_POOL: ThreadPoolExecutor | None = None
_POOL_PID: int | None = None

_ID_COUNTER = itertools.count()
_DETECTORS: dict[str, Detector] = {}
_EMBEDDERS: dict[str, Embedder] = {}


def _normalize_repo_id(repo_or_url: str) -> str:
    s = repo_or_url.strip().rstrip("/")
    for prefix in ("https://huggingface.co/", "http://huggingface.co/"):
        if s.startswith(prefix):
            return s[len(prefix):]
    return s


def _find_detector_filename(
    repo_id: str,
    preferred: str,
    token: str | None = None,
) -> str:
    pt_files = [
        f
        for f in list_repo_files(repo_id=repo_id, repo_type="model", token=token)
        if f.endswith(".pt")
    ]
    if preferred in pt_files:
        return preferred
    basename_matches = [f for f in pt_files if os.path.basename(f) == preferred]
    if len(basename_matches) == 1:
        return basename_matches[0]
    if len(pt_files) == 1:
        return pt_files[0]
    raise FileNotFoundError(
        f"Could not uniquely locate '{preferred}' in '{repo_id}'. "
        f"Available .pt files: {pt_files}"
    )


def download_detector_weights(
    source: str = DETECTOR_REPO_ID,
    filename: str = DETECTOR_FILENAME,
    local_files_only: bool = False,
    token: str | None = None,
) -> str:
    """Return a local path to detector weights, downloading from HF Hub if needed."""
    if os.path.isfile(source):
        return source
    if source.endswith(".pt") or source.startswith(("./", "../", "/")):
        raise FileNotFoundError(f"Local detector weights not found: {source}")

    repo_id = _normalize_repo_id(source)
    try:
        return hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
            local_files_only=local_files_only,
            token=token,
        )
    except EntryNotFoundError:
        if local_files_only:
            raise
        resolved_filename = _find_detector_filename(repo_id, filename, token=token)
        return hf_hub_download(
            repo_id=repo_id,
            filename=resolved_filename,
            repo_type="model",
            local_files_only=False,
            token=token,
        )


def download_embedder(
    source: str = EMBEDDER_REPO_ID,
    local_files_only: bool = False,
    token: str | None = None,
) -> str:
    """Return a local directory for the embedder repo, downloading from HF Hub if needed."""
    if os.path.isdir(source):
        return source
    if source.startswith(("./", "../", "/")):
        raise FileNotFoundError(f"Local embedder directory not found: {source}")

    repo_id = _normalize_repo_id(source)
    return snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_files_only=local_files_only,
        token=token,
    )


def _get_pool() -> ThreadPoolExecutor:
    """Lazily create a per-process thread pool (safe across ZeroGPU forks)."""
    global _POOL, _POOL_PID
    pid = os.getpid()
    if _POOL is None or _POOL_PID != pid:
        _POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
        _POOL_PID = pid
    return _POOL


def _ensure_cuda_if_needed(device: str | int) -> None:
    if str(device) != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Target device is '{device}', but CUDA is unavailable. "
            "Ensure this Space runs on ZeroGPU hardware (or pass device='cpu' for local testing)."
        )


@spaces.GPU
def _embed_batches_gpu(key: str, stacked_np: np.ndarray, max_batch: int) -> np.ndarray:
    if key not in _EMBEDDERS:
        raise KeyError(
            f"Embedder '{key}' not found in ZeroGPU worker. "
            "Call load_pipeline() / construct Embedder at startup before demo.launch()."
        )
    return _EMBEDDERS[key]._forward_on_device(stacked_np, max_batch=max_batch)


@spaces.GPU
def _run_detector_gpu(
    key: str,
    image,
    conf: float | None = None,
    iou: float | None = None,
):
    if key not in _DETECTORS:
        raise KeyError(
            f"Detector '{key}' not found in ZeroGPU worker. "
            "Call load_pipeline() / construct Detector at startup before demo.launch()."
        )
    return _DETECTORS[key]._predict_on_device(image, conf=conf, iou=iou)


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
        device: str | int | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_path = model_path
        self.device = device if device is not None else "cuda:0"
        self.model = (
            AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            .to("cpu")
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
        self._key = f"embedder:{next(_ID_COUNTER)}"
        _EMBEDDERS[self._key] = self

    def _prep_crop(self, crop) -> torch.Tensor:
        img = crop if isinstance(crop, Image.Image) else Image.fromarray(crop)
        return self.transform(img)

    def _forward_on_device(self, stacked_np: np.ndarray, max_batch: int = 64) -> np.ndarray:
        _ensure_cuda_if_needed(self.device)
        target = torch.device(self.device)
        stacked = torch.from_numpy(stacked_np)

        out = []
        with self._lock, torch.no_grad():
            param = next(self.model.parameters(), None)
            if param is None or (
                param.device.type != target.type
                or (target.index is not None and param.device.index != target.index)
            ):
                self.model.to(target)

            for i in range(0, len(stacked), max_batch):
                batch = stacked[i:i + max_batch].to(target)
                emb = self.model(batch)
                if not isinstance(emb, torch.Tensor):
                    raise TypeError(f"Expected Tensor from embedder model, got {type(emb).__name__}")
                out.append(F.normalize(emb.float()).cpu().numpy())

        return np.concatenate(out)

    def embed_batch(self, raw_crops: list, max_batch: int = 64) -> np.ndarray:
        if not raw_crops:
            return np.empty((0, 0), np.float32)

        prepped = list(_get_pool().map(self._prep_crop, raw_crops))
        stacked_np = torch.stack(prepped).numpy()
        del prepped

        if str(self.device) == "cpu":
            return self._forward_on_device(stacked_np, max_batch=max_batch)
        return _embed_batches_gpu(self._key, stacked_np, max_batch=max_batch)


class Detector:
    def __init__(self, weights: str, device: str | int | None = None) -> None:
        self.weights = weights
        self.device = device if device is not None else "cuda:0"
        self._model = YOLO(weights)
        self._lock = threading.Lock()
        self._key = f"detector:{next(_ID_COUNTER)}"
        _DETECTORS[self._key] = self

    @property
    def infer_kwargs(self) -> dict:
        return {"device": self.device}

    def new_tracking_model(self) -> YOLO:
        return YOLO(self.weights)

    def _predict_on_device(self, image, conf: float | None = None, iou: float | None = None):
        _ensure_cuda_if_needed(self.device)
        kwargs = {"verbose": False, "device": self.device}
        for key, val in (("conf", conf), ("iou", iou)):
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

    def predict(self, image, conf: float | None = None, iou: float | None = None):
        if str(self.device) == "cpu":
            return self._predict_on_device(image, conf=conf, iou=iou)
        return _run_detector_gpu(self._key, image, conf=conf, iou=iou)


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
    detector_weights: str = DETECTOR_REPO_ID,
    detector_filename: str = DETECTOR_FILENAME,
    embedder_path: str = EMBEDDER_REPO_ID,
    local_files_only: bool = False,
    token: str | None = None,
):
    print(f"Downloading detector from {detector_weights} …")
    resolved_detector = download_detector_weights(
        detector_weights,
        filename=detector_filename,
        local_files_only=local_files_only,
        token=token,
    )
    print(f"Downloading embedder from {embedder_path} …")
    resolved_embedder = download_embedder(
        embedder_path,
        local_files_only=local_files_only,
        token=token,
    )

    detector = Detector(resolved_detector)
    embedder = Embedder(
        resolved_embedder,
        device=detector.device,
        local_files_only=local_files_only,
    )

    print(f"Detector: YOLO loaded on cpu from {resolved_detector} (inference device={detector.device})")
    print(
        f"Embedder: Transformers loaded on cpu from {resolved_embedder} "
        f"(inference device={embedder.device}, "
        f"img_size={embedder.config.img_size}, threshold={embedder.threshold})"
    )
    return detector, embedder


def run_embedder_batch(
    embedder: Embedder,
    raw_crops: list,
    max_batch: int = 64,
) -> np.ndarray:
    return embedder.embed_batch(raw_crops, max_batch=max_batch)


def run_embedder(embedder: Embedder, raw_crop) -> np.ndarray:
    return run_embedder_batch(embedder, [raw_crop])[0]