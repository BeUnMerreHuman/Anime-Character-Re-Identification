from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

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

# YOLO detector defaults (kept fixed to preserve trained calibration)
DET_CONF  = 0.35
DET_IOU   = 0.50
DET_IMGSZ = 640

_GIB = 1024 ** 3

# Hugging Face Hub model repositories & filenames (set EMBEDDER_DATA_FILENAME="" if single-file ONNX)
DETECTOR_HF_MODEL_REPO = os.environ.get(
    "DETECTOR_HF_MODEL_REPO", "Be-Un-Merre-Human/Anime-Character-Detector"
)
EMBEDDER_HF_MODEL_REPO = os.environ.get(
    "EMBEDDER_HF_MODEL_REPO", "Be-Un-Merre-Human/Anime-Character-Embedder"
)
DETECTOR_FILENAME = os.environ.get("DETECTOR_FILENAME", "best.pt")
EMBEDDER_FILENAME = os.environ.get("EMBEDDER_FILENAME", "dino_v3.onnx")
EMBEDDER_DATA_FILENAME = os.environ.get("EMBEDDER_DATA_FILENAME", "dino_v3.onnx.data")

# --------------------------------------------------------------------------- #
#  Fork-safe thread pool & per-PID ONNX session cache
# --------------------------------------------------------------------------- #
_POOL: ThreadPoolExecutor | None = None
_POOL_PID: int | None = None
_POOL_LOCK = threading.Lock()

_EMBEDDER_CACHE: dict[tuple[int, str, str, str], ort.InferenceSession] = {}
_EMBEDDER_LOCK = threading.Lock()
_ORT_DLLS_PRELOADED_PID: int | None = None


def _reset_after_fork() -> None:
    global _POOL, _POOL_PID, _POOL_LOCK, _EMBEDDER_LOCK, _ORT_DLLS_PRELOADED_PID
    _POOL = None
    _POOL_PID = None
    _POOL_LOCK = threading.Lock()
    _EMBEDDER_CACHE.clear()
    _EMBEDDER_LOCK = threading.Lock()
    _ORT_DLLS_PRELOADED_PID = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _get_pool() -> ThreadPoolExecutor:
    global _POOL, _POOL_PID
    pid = os.getpid()
    if _POOL is None or _POOL_PID != pid:
        with _POOL_LOCK:
            if _POOL is None or _POOL_PID != pid:
                _POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
                _POOL_PID = pid
    return _POOL


# --------------------------------------------------------------------------- #
#  Dynamic GPU / VRAM profile detection (call INSIDE @spaces.GPU)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GPUProfile:
    name: str
    device: str
    is_cuda: bool
    total_vram_gb: float
    free_vram_gb: float
    cc_major: int
    cc_minor: int
    yolo_half: bool
    use_tf32: bool
    embed_batch: int
    jobs_per_pass: int
    ort_mem_limit_bytes: int | None
    ort_arena_strategy: str
    tier: str

    def summary(self) -> str:
        if not self.is_cuda:
            return f"CPU ({self.tier}, batch={self.embed_batch})"
        ort_gb = (self.ort_mem_limit_bytes or 0) / _GIB
        return (
            f"{self.name} [{self.tier}] | "
            f"VRAM {self.free_vram_gb:.1f}/{self.total_vram_gb:.1f} GB free | "
            f"cc={self.cc_major}.{self.cc_minor} | fp16={self.yolo_half} tf32={self.use_tf32} | "
            f"embed_batch={self.embed_batch} ort_cap={ort_gb:.1f} GB"
        )


def _apply_batch_override(batch: int) -> int:
    override = os.environ.get("EMBED_BATCH_OVERRIDE")
    if not override:
        return batch
    try:
        return max(1, int(override))
    except ValueError:
        return batch


def detect_gpu_profile() -> GPUProfile:
    """Inspect the active GPU inside @spaces.GPU and pick safe VRAM-scaled settings."""
    try:
        import torch
        if not torch.cuda.is_available():
            return GPUProfile(
                name="CPU", device="cpu", is_cuda=False,
                total_vram_gb=0.0, free_vram_gb=0.0, cc_major=0, cc_minor=0,
                yolo_half=False, use_tf32=False,
                embed_batch=_apply_batch_override(8), jobs_per_pass=2,
                ort_mem_limit_bytes=None, ort_arena_strategy="kSameAsRequested",
                tier="cpu",
            )

        props = torch.cuda.get_device_properties(0)
        cc_major, cc_minor = torch.cuda.get_device_capability(0)
        total_gb = props.total_memory / _GIB
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            free_gb = free_bytes / _GIB
            total_gb = total_bytes / _GIB
        except Exception:
            free_gb = total_gb

        yolo_half = cc_major >= 7      # FP16 Tensor Cores on Volta+
        use_tf32 = cc_major >= 8       # TF32 acceleration on Ampere/Hopper+
        torch.backends.cuda.matmul.allow_tf32 = use_tf32
        torch.backends.cudnn.allow_tf32 = use_tf32

        if free_gb < 8.0:
            tier = "low-vram"
            embed_batch = 16
            jobs_per_pass = 4
            ort_limit_gb = max(0.5, min(free_gb * 0.65, free_gb - 1.2 if free_gb > 2.2 else free_gb * 0.60))
        elif free_gb < 18.0:
            tier = "mid-vram"
            embed_batch = 32
            jobs_per_pass = 8
            ort_limit_gb = min(10.0, max(4.0, free_gb * 0.55))
        elif free_gb < 36.0:
            tier = "high-vram"
            embed_batch = 64
            jobs_per_pass = 16
            ort_limit_gb = min(14.0, free_gb * 0.55)
        else:
            tier = "datacenter"
            embed_batch = 128
            jobs_per_pass = 32
            ort_limit_gb = min(28.0, free_gb * 0.50)

        return GPUProfile(
            name=props.name,
            device="cuda:0",
            is_cuda=True,
            total_vram_gb=total_gb,
            free_vram_gb=free_gb,
            cc_major=cc_major,
            cc_minor=cc_minor,
            yolo_half=yolo_half,
            use_tf32=use_tf32,
            embed_batch=_apply_batch_override(embed_batch),
            jobs_per_pass=jobs_per_pass,
            ort_mem_limit_bytes=int(ort_limit_gb * _GIB),
            ort_arena_strategy="kSameAsRequested",
            tier=tier,
        )
    except Exception as exc:
        print(f"[gpu] CUDA probe failed ({exc!r}); falling back to CPU.", flush=True)
        return GPUProfile(
            name="CPU", device="cpu", is_cuda=False,
            total_vram_gb=0.0, free_vram_gb=0.0, cc_major=0, cc_minor=0,
            yolo_half=False, use_tf32=False,
            embed_batch=_apply_batch_override(8), jobs_per_pass=2,
            ort_mem_limit_bytes=None, ort_arena_strategy="kSameAsRequested",
            tier="cpu",
        )


# --------------------------------------------------------------------------- #
#  Model resolution (local first, otherwise download from Hugging Face Hub)
# --------------------------------------------------------------------------- #
def _resolve_detector_file(local_path: str) -> str:
    if os.path.isfile(local_path):
        return local_path

    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    print(f"[models] Downloading detector {DETECTOR_HF_MODEL_REPO}/{DETECTOR_FILENAME} …", flush=True)
    return hf_hub_download(
        repo_id=DETECTOR_HF_MODEL_REPO,
        filename=DETECTOR_FILENAME,
        token=token,
    )


def _resolve_embedder_file(local_path: str) -> str:
    local_data = (
        os.path.join(os.path.dirname(local_path), os.path.basename(EMBEDDER_DATA_FILENAME))
        if EMBEDDER_DATA_FILENAME
        else None
    )
    if os.path.isfile(local_path) and (local_data is None or os.path.isfile(local_data)):
        return local_path

    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    allow = [EMBEDDER_FILENAME]
    if EMBEDDER_DATA_FILENAME:
        allow.append(EMBEDDER_DATA_FILENAME)

    print(f"[models] Downloading embedder {EMBEDDER_HF_MODEL_REPO} ({', '.join(allow)}) …", flush=True)
    snapshot_dir = snapshot_download(
        repo_id=EMBEDDER_HF_MODEL_REPO,
        allow_patterns=allow,
        token=token,
    )
    onnx_path = os.path.join(snapshot_dir, EMBEDDER_FILENAME)
    if not os.path.isfile(onnx_path):
        raise FileNotFoundError(
            f"'{EMBEDDER_FILENAME}' not found in {EMBEDDER_HF_MODEL_REPO} ({snapshot_dir})"
        )
    if EMBEDDER_DATA_FILENAME:
        data_path = os.path.join(snapshot_dir, EMBEDDER_DATA_FILENAME)
        if not os.path.isfile(data_path):
            raise FileNotFoundError(
                f"'{EMBEDDER_DATA_FILENAME}' not found in {EMBEDDER_HF_MODEL_REPO} "
                "(required external weights for dino_v3.onnx)"
            )
    return onnx_path


def resolve_model_paths(
    detector_weights: str = "models/best.pt",
    embedder_onnx: str = "models/dino_v3.onnx",
) -> tuple[str, str]:
    return _resolve_detector_file(detector_weights), _resolve_embedder_file(embedder_onnx)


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
#  ONNX session creation & caching (lazy inside @spaces.GPU)
# --------------------------------------------------------------------------- #
def _maybe_preload_ort_dlls() -> None:
    global _ORT_DLLS_PRELOADED_PID
    pid = os.getpid()
    if _ORT_DLLS_PRELOADED_PID == pid:
        return
    _ORT_DLLS_PRELOADED_PID = pid
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            print(f"[embedder] ort.preload_dlls() skipped: {exc!r}", flush=True)


def _smoke_test_session(session: ort.InferenceSession) -> None:
    inp = session.get_inputs()[0]
    batch_dim = inp.shape[0] if inp.shape else 1
    b = batch_dim if isinstance(batch_dim, int) and batch_dim > 0 else 1
    dummy = np.zeros((b, 3, EMBED_SIZE[0], EMBED_SIZE[1]), dtype=np.float32)
    session.run(None, {inp.name: dummy})


def _make_session(path: str, profile: GPUProfile) -> ort.InferenceSession:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Embedder ONNX model not found: {path}")

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if profile.is_cuda:
        _maybe_preload_ort_dlls()
        if "CUDAExecutionProvider" in ort.get_available_providers():
            cuda_opts: dict = {
                "device_id": 0,
                "cudnn_conv_algo_search": "HEURISTIC",
                "arena_extend_strategy": profile.ort_arena_strategy,
                "do_copy_in_default_stream": True,
            }
            if profile.ort_mem_limit_bytes:
                cuda_opts["gpu_mem_limit"] = int(profile.ort_mem_limit_bytes)

            try:
                sess = ort.InferenceSession(
                    path,
                    sess_options=so,
                    providers=[("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"],
                )
                # Catch lazy cuDNN/CUDA initialization failures immediately
                _smoke_test_session(sess)
                return sess
            except Exception as exc:
                print(
                    f"[embedder] CUDAExecutionProvider failed ({exc!r}); "
                    "falling back to CPUExecutionProvider.",
                    flush=True,
                )

    sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
    _smoke_test_session(sess)
    return sess


def get_embedder_session(path: str, profile: GPUProfile) -> ort.InferenceSession:
    """Return a per-PID cached ONNX Runtime session configured for `profile`."""
    key = (os.getpid(), path, profile.device, profile.tier)
    with _EMBEDDER_LOCK:
        sess = _EMBEDDER_CACHE.get(key)
        if sess is None:
            sess = _make_session(path, profile)
            _EMBEDDER_CACHE[key] = sess
            print(f"[embedder] Active provider: {sess.get_providers()[0]}", flush=True)
        return sess


# --------------------------------------------------------------------------- #
#  YOLO detector (Ultralytics)
# --------------------------------------------------------------------------- #
class YoloDetector:
    """
    Wrapper around the fine-tuned Ultralytics YOLO weights.

    * `predict()`            -> plain detection for single images (image mode).
    * `new_tracking_model()` -> a FRESH YOLO instance for `model.track(...)` (video mode).

    Weights load onto CPU at startup so module import never touches CUDA on ZeroGPU.
    Pass runtime `device` and `half` from `detect_gpu_profile()` inside `@spaces.GPU`.
    """

    def __init__(
        self,
        weights: str,
        device: str = "cpu",
        half: bool = False,
        imgsz: int = DET_IMGSZ,
    ) -> None:
        if not os.path.isfile(weights):
            raise FileNotFoundError(f"Detector weights not found: {weights}")
        self.weights = weights
        self.imgsz   = imgsz
        self.device  = device
        self.half    = half
        self._model  = YOLO(weights)
        self._lock   = threading.Lock()

    @property
    def infer_kwargs(self) -> dict:
        return {"imgsz": self.imgsz, "device": self.device, "half": self.half}

    def new_tracking_model(self) -> YOLO:
        return YOLO(self.weights)

    def predict(
        self,
        bgr: np.ndarray,
        conf: float = DET_CONF,
        iou: float = DET_IOU,
        device: str | None = None,
        half: bool | None = None,
    ):
        dev = device or self.device
        use_half = (not dev.startswith("cpu")) if half is None else half
        with self._lock:
            res = self._model.predict(
                bgr,
                conf=conf,
                iou=iou,
                verbose=False,
                imgsz=self.imgsz,
                device=dev,
                half=use_half,
            )[0]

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


def run_detector(
    detector: YoloDetector,
    image,
    conf: float = DET_CONF,
    iou: float = DET_IOU,
    device: str | None = None,
    half: bool | None = None,
):
    """PIL image / RGB ndarray -> (boxes_xyxy [N,4], scores [N], labels [N]); boxes clipped."""
    bgr = np.ascontiguousarray(as_rgb_array(image)[:, :, ::-1])
    return detector.predict(bgr, conf, iou, device=device, half=half)


def load_models_cpu(
    detector_weights: str = "models/best.pt",
    embedder_onnx: str = "models/dino_v3.onnx",
) -> tuple[YoloDetector, str]:
    """Startup loader for ZeroGPU: downloads on CPU (0 GPU quota) and loads YOLO on CPU."""
    detector_weights, embedder_onnx = resolve_model_paths(detector_weights, embedder_onnx)
    detector = YoloDetector(detector_weights, device="cpu", half=False)
    print(f"Detector weights ready (CPU startup): {detector_weights}", flush=True)
    print(f"Embedder ONNX path ready (lazy GPU init): {embedder_onnx}", flush=True)
    return detector, embedder_onnx


def load_pipeline(
    detector_weights: str = "models/best.pt",
    embedder_onnx: str = "models/dino_v3.onnx",
):
    """Backwards-compatible eager loader (for local CLI/scripts outside ZeroGPU)."""
    detector_weights, embedder_onnx = resolve_model_paths(detector_weights, embedder_onnx)
    profile = detect_gpu_profile()
    detector = YoloDetector(detector_weights, device=profile.device, half=profile.yolo_half)
    embedder = get_embedder_session(embedder_onnx, profile)

    print(f"Pipeline profile: {profile.summary()}", flush=True)
    print(f"Embedder provider: {embedder.get_providers()[0]}", flush=True)

    run_detector(
        detector,
        np.zeros((DET_IMGSZ, DET_IMGSZ, 3), dtype=np.uint8),
        device=profile.device,
        half=profile.yolo_half,
    )
    return detector, embedder


# --------------------------------------------------------------------------- #
#  Embedder
# --------------------------------------------------------------------------- #
def _prep_crop(crop) -> np.ndarray:
    canvas, _, _, _ = letterbox(as_rgb_array(crop), EMBED_SIZE[0], fill=EMBED_PAD_COLOR)
    return preprocess_image(canvas)


_OOM_TOKENS = (
    "out of memory",
    "cuda_error_out_of_memory",
    "failed to allocate",
    "bfcarena",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
)


def _clear_cuda_cache() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def run_embedder_batch(embedder_session, raw_crops: list, max_batch: int = 64) -> np.ndarray:
    """List of RGB ndarrays or PIL crops -> (N, D) float32 L2-normalised embeddings."""
    if not raw_crops:
        return np.empty((0, 0), np.float32)

    inp = embedder_session.get_inputs()[0]
    input_name = inp.name
    if len(raw_crops) == 1:
        prepped = [_prep_crop(raw_crops[0])]
    else:
        prepped = list(_get_pool().map(_prep_crop, raw_crops))

    batch_size = max(1, min(int(max_batch), len(prepped)))
    batch_dim = inp.shape[0] if inp.shape else None
    if isinstance(batch_dim, int) and batch_dim > 0:
        batch_size = min(batch_size, batch_dim)

    out: list[np.ndarray] = []
    i = 0
    while i < len(prepped):
        cur = min(batch_size, len(prepped) - i)
        try:
            batch_arr = np.stack(prepped[i:i + cur], axis=0)
            res = embedder_session.run(None, {input_name: batch_arr})[0]
            out.append(res)
            i += cur
        except Exception as exc:
            msg = str(exc).lower()
            if any(tok in msg for tok in _OOM_TOKENS) and cur > 1:
                batch_size = max(1, cur // 2)
                print(f"[embedder] OOM at batch={cur}; retrying with batch={batch_size}", flush=True)
                _clear_cuda_cache()
                continue
            raise

    emb = np.concatenate(out, axis=0).astype(np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def run_embedder(embedder_session, raw_crop) -> np.ndarray:
    return run_embedder_batch(embedder_session, [raw_crop])[0]