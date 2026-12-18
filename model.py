from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from ultralytics import YOLO

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_SCALE = (1.0 / (255.0 * IMAGENET_STD)).astype(np.float32)
_BIAS = (IMAGENET_MEAN / IMAGENET_STD).astype(np.float32)

EMBED_SIZE = (448, 448)
EMBED_PAD_COLOR = 128

# YOLO detector defaults (same values as the Colab notebook)
DET_CONF  = 0.35
DET_IOU   = 0.50
DET_IMGSZ = 640

_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))


# --------------------------------------------------------------------------- #
#  Pre-processing helpers
# --------------------------------------------------------------------------- #
def as_rgb_array(image) -> np.ndarray:
    """PIL image or HxWx3 uint8 RGB ndarray -> HxWx3 uint8 RGB ndarray."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    return image


def preprocess_image(image) -> np.ndarray:
    """RGB image (PIL or ndarray) -> normalised CHW float32."""
    arr = as_rgb_array(image).astype(np.float32) * _SCALE - _BIAS
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def letterbox(rgb: np.ndarray, size: int, fill: int = 128):
    """Aspect-preserving resize + centre pad to size x size."""
    h, w = rgb.shape[:2]
    ratio = min(size / w, size / h)
    new_w, new_h = max(1, int(w * ratio)), max(1, int(h * ratio))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    pad_w, pad_h = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
    return canvas, ratio, pad_w, pad_h


# --------------------------------------------------------------------------- #
#  ONNX session creation for the embedder (RTX 3060 / CUDA)
# --------------------------------------------------------------------------- #
def _make_session(path: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "do_copy_in_default_stream": True,
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(path, sess_options=so, providers=providers)


# --------------------------------------------------------------------------- #
#  YOLO detector (Ultralytics)
# --------------------------------------------------------------------------- #
def _default_device() -> str:
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class YoloDetector:
    """
    Wrapper around the fine-tuned Ultralytics YOLO weights.

    * `predict()`            -> plain detection for single images (image mode).
    * `new_tracking_model()` -> a FRESH YOLO instance for `model.track(...)` (video mode).

    Image detection and video tracking deliberately use separate YOLO instances: after `.track()` an
    Ultralytics predictor keeps its tracker callbacks (so a later `.predict()` would start assigning IDs),
    and tracker state must never leak from one video into the next one.
    """

    def __init__(self, weights: str, device: str | None = None,
                 half: bool | None = None, imgsz: int = DET_IMGSZ) -> None:
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"Detector weights not found: {weights}")
        self.weights = weights
        self.imgsz   = imgsz
        self.device  = device or _default_device()
        self.half    = (not self.device.startswith("cpu")) if half is None else half
        self._model  = YOLO(weights)
        self._lock   = threading.Lock()          # Ultralytics predictors are not thread-safe

    @property
    def infer_kwargs(self) -> dict:
        return {"imgsz": self.imgsz, "device": self.device, "half": self.half}

    def new_tracking_model(self) -> YOLO:
        return YOLO(self.weights)

    def predict(self, bgr: np.ndarray, conf: float = DET_CONF, iou: float = DET_IOU):
        with self._lock:
            res = self._model.predict(bgr, conf=conf, iou=iou, verbose=False, **self.infer_kwargs)[0]

        b = res.boxes
        if b is None or len(b) == 0:
            return np.empty((0, 4), np.float32), np.array([], np.float32), np.array([], np.int64)

        img_h, img_w = res.orig_shape
        boxes  = b.xyxy.cpu().numpy().astype(np.float32)
        scores = b.conf.cpu().numpy().astype(np.float32)
        labels = b.cls.cpu().numpy().astype(np.int64)

        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img_h)
        ok = ((boxes[:, 2] - boxes[:, 0]) >= 2) & ((boxes[:, 3] - boxes[:, 1]) >= 2)
        return boxes[ok], scores[ok], labels[ok]


def run_detector(detector: YoloDetector, image, conf: float = DET_CONF, iou: float = DET_IOU):
    """PIL image / RGB ndarray -> (boxes_xyxy [N,4], scores [N], labels [N]); boxes are clipped to the image."""
    bgr = np.ascontiguousarray(as_rgb_array(image)[:, :, ::-1])    # Ultralytics expects BGR ndarrays
    return detector.predict(bgr, conf, iou)


def load_pipeline(
    detector_weights: str = "models/best.pt",
    embedder_onnx: str = "models/dino_v3.onnx",
):
    """Returns (YoloDetector, embedder_session)."""
    detector = YoloDetector(detector_weights)
    embedder = _make_session(embedder_onnx)

    print(f"Detector: YOLO on {detector.device} (fp16={detector.half})")
    active = embedder.get_providers()[0]
    print("Embedder: GPU (CUDAExecutionProvider)" if active.startswith("CUDA")
          else "Embedder: CUDA not available. Using CPU. (install onnxruntime-gpu)")

    # Warm-up
    run_detector(detector, np.zeros((640, 640, 3), dtype=np.uint8))
    run_embedder_batch(embedder, [np.zeros((EMBED_SIZE[0], EMBED_SIZE[1], 3), dtype=np.uint8)])
    return detector, embedder


# --------------------------------------------------------------------------- #
#  Embedder
# --------------------------------------------------------------------------- #
def _prep_crop(crop) -> np.ndarray:
    canvas, _, _, _ = letterbox(as_rgb_array(crop), EMBED_SIZE[0], fill=EMBED_PAD_COLOR)
    return preprocess_image(canvas)


def run_embedder_batch(embedder_session, raw_crops: list, max_batch: int = 64) -> np.ndarray:
    """List of RGB ndarrays or PIL crops -> (N, D) float32 L2-normalised embeddings."""
    if not raw_crops:
        return np.empty((0, 0), np.float32)

    input_name = embedder_session.get_inputs()[0].name
    prepped = list(_POOL.map(_prep_crop, raw_crops))

    out = [
        embedder_session.run(None, {input_name: np.stack(prepped[i:i + max_batch], axis=0)})[0]
        for i in range(0, len(prepped), max_batch)
    ]

    emb = np.concatenate(out, axis=0).astype(np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def run_embedder(embedder_session, raw_crop) -> np.ndarray:
    return run_embedder_batch(embedder_session, [raw_crop])[0]