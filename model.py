from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# (x / 255 - mean) / std  ==  x * (1 / (255 * std)) - mean / std   -> one fused multiply-add
_SCALE = (1.0 / (255.0 * IMAGENET_STD)).astype(np.float32)
_BIAS = (IMAGENET_MEAN / IMAGENET_STD).astype(np.float32)

EMBED_SIZE = (448, 448)
EMBED_PAD_COLOR = (128, 128, 128)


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
    """Aspect-preserving resize + centre pad to size x size (cv2, no PIL round-trip)."""
    h, w = rgb.shape[:2]
    ratio = min(size / w, size / h)
    new_w, new_h = max(1, int(w * ratio)), max(1, int(h * ratio))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    pad_w, pad_h = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = resized
    return canvas, ratio, pad_w, pad_h


# --------------------------------------------------------------------------- #
#  Session creation (RTX 3060 / CUDA)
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
                    # EXHAUSTIVE (the default) re-benchmarks every time the batch size
                    # changes, which causes latency spikes with a variable crop count.
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "arena_extend_strategy": "kNextPowerOfTwo",
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(path, sess_options=so, providers=providers)


def load_pipeline(
    detector_onnx: str = "models/deimv2_anime.onnx",
    embedder_onnx: str = "models/dino_v3.onnx",
):
    """Returns (detector_session, embedder_session)."""
    detector = _make_session(detector_onnx)
    embedder = _make_session(embedder_onnx)

    active = detector.get_providers()[0]
    print("Using GPU (CUDAExecutionProvider)" if active.startswith("CUDA")
          else "CUDA not available. Using CPU. (install onnxruntime-gpu)")

    # Warm-up: pays CUDA context / kernel-selection cost once, not on the first user request.
    run_detector(detector, np.zeros((640, 640, 3), dtype=np.uint8))
    run_embedder_batch(embedder, [Image.new("RGB", EMBED_SIZE)])
    return detector, embedder


# --------------------------------------------------------------------------- #
#  Detector
# --------------------------------------------------------------------------- #
def run_detector(detector_session, image, size: int = 640, thrh: float = 0.4):
    """
    image: PIL image or RGB ndarray.
    Returns (boxes_xyxy [N,4] float32 clipped to the image, scores [N], labels [N]).
    """
    rgb = as_rgb_array(image)
    img_h, img_w = rgb.shape[:2]

    canvas, ratio, pad_w, pad_h = letterbox(rgb, size)
    im_data = preprocess_image(canvas)[None]
    orig_size = np.array([[size, size]], dtype=np.int64)

    labels, boxes, scores = detector_session.run(
        output_names=None,
        input_feed={"images": im_data, "orig_target_sizes": orig_size},
    )
    labels, boxes, scores = labels[0], boxes[0], scores[0]

    keep = scores > thrh
    labels, boxes, scores = labels[keep], boxes[keep], scores[keep]
    if len(boxes) == 0:
        return np.empty((0, 4), np.float32), np.array([], np.float32), np.array([], np.int64)

    boxes = (boxes.astype(np.float32) - np.array([pad_w, pad_h, pad_w, pad_h], np.float32)) / ratio
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img_h)

    ok = ((boxes[:, 2] - boxes[:, 0]) >= 2) & ((boxes[:, 3] - boxes[:, 1]) >= 2)
    return boxes[ok], scores[ok].astype(np.float32), labels[ok]


# --------------------------------------------------------------------------- #
#  Embedder
# --------------------------------------------------------------------------- #
def _prep_crop(crop: Image.Image) -> np.ndarray:
    # Same PIL pad as before, so new embeddings stay comparable with the ones already in the DB.
    return preprocess_image(ImageOps.pad(crop.convert("RGB"), EMBED_SIZE, color=EMBED_PAD_COLOR))


def run_embedder_batch(embedder_session, raw_crops: list[Image.Image], max_batch: int = 16) -> np.ndarray:
    """List of PIL crops -> (N, D) float32 L2-normalised embeddings."""
    if not raw_crops:
        return np.empty((0, 0), np.float32)

    input_name = embedder_session.get_inputs()[0].name
    out = []
    for i in range(0, len(raw_crops), max_batch):
        batch = np.stack([_prep_crop(c) for c in raw_crops[i:i + max_batch]], axis=0)
        out.append(embedder_session.run(None, {input_name: batch})[0])

    emb = np.concatenate(out, axis=0).astype(np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def run_embedder(embedder_session, raw_crop: Image.Image) -> np.ndarray:
    return run_embedder_batch(embedder_session, [raw_crop])[0]