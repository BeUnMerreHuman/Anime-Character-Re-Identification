from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image
from ultralytics import YOLO

EMBED_SIZE      = 384
EMBED_DIM       = 512
EMBED_PAD_COLOR = 128
NORMALIZE_MEAN  = (0.485, 0.456, 0.406)
NORMALIZE_STD   = (0.229, 0.224, 0.225)

# YOLO detector defaults (kept fixed to preserve trained calibration)
DET_CONF  = 0.35
DET_IOU   = 0.50
DET_IMGSZ = 640

_GIB = 1024 ** 3

# Hugging Face Hub model repositories
DETECTOR_HF_MODEL_REPO = "Be-Un-Merre-Human/Anime-Character-Detector"
EMBEDDER_HF_MODEL_REPO = "Be-Un-Merre-Human/Anime-Character-Embedder"
DETECTOR_FILENAME      = "best.pt"

# --------------------------------------------------------------------------- #
#  Fork-safe thread pool & per-PID PyTorch embedder cache
# --------------------------------------------------------------------------- #
_POOL: ThreadPoolExecutor | None = None
_POOL_PID: int | None = None
_POOL_LOCK = threading.Lock()

_EMBEDDER_CACHE: dict[tuple[int, str, str, str], "EmbedderSession"] = {}
_EMBEDDER_LOCK = threading.Lock()


def _reset_after_fork() -> None:
    global _POOL, _POOL_PID, _POOL_LOCK, _EMBEDDER_LOCK
    _POOL = None
    _POOL_PID = None
    _POOL_LOCK = threading.Lock()
    _EMBEDDER_CACHE.clear()
    _EMBEDDER_LOCK = threading.Lock()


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
    amp_dtype: str      # "bf16", "fp16", or "fp32"
    embed_batch: int
    jobs_per_pass: int
    tier: str

    def summary(self) -> str:
        if not self.is_cuda:
            return f"CPU ({self.tier}, dtype={self.amp_dtype}, batch={self.embed_batch})"
        return (
            f"{self.name} [{self.tier}] | "
            f"VRAM {self.free_vram_gb:.1f}/{self.total_vram_gb:.1f} GB free | "
            f"cc={self.cc_major}.{self.cc_minor} | yolo_fp16={self.yolo_half} "
            f"amp={self.amp_dtype} tf32={self.use_tf32} | embed_batch={self.embed_batch}"
        )


def detect_gpu_profile() -> GPUProfile:
    """Inspect the active GPU inside @spaces.GPU and pick safe VRAM-scaled settings."""
    try:
        import torch
        if not torch.cuda.is_available():
            return GPUProfile(
                name="CPU", device="cpu", is_cuda=False,
                total_vram_gb=0.0, free_vram_gb=0.0, cc_major=0, cc_minor=0,
                yolo_half=False, use_tf32=False, amp_dtype="fp32",
                embed_batch=8, jobs_per_pass=2, tier="cpu",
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

        yolo_half = cc_major >= 7
        use_tf32 = cc_major >= 8
        use_bf16 = cc_major >= 8 and torch.cuda.is_bf16_supported()
        amp_dtype = "bf16" if use_bf16 else ("fp16" if cc_major >= 7 else "fp32")

        torch.backends.cuda.matmul.allow_tf32 = use_tf32
        torch.backends.cudnn.allow_tf32 = use_tf32

        if free_gb < 8.0:
            tier = "low-vram"
            embed_batch = 16
            jobs_per_pass = 4
        elif free_gb < 18.0:
            tier = "mid-vram"
            embed_batch = 32
            jobs_per_pass = 8
        elif free_gb < 36.0:
            tier = "high-vram"
            embed_batch = 64
            jobs_per_pass = 16
        else:
            tier = "datacenter"
            embed_batch = 128
            jobs_per_pass = 32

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
            amp_dtype=amp_dtype,
            embed_batch=embed_batch,
            jobs_per_pass=jobs_per_pass,
            tier=tier,
        )
    except Exception as exc:
        print(f"[gpu] CUDA probe failed ({exc!r}); falling back to CPU.", flush=True)
        return GPUProfile(
            name="CPU", device="cpu", is_cuda=False,
            total_vram_gb=0.0, free_vram_gb=0.0, cc_major=0, cc_minor=0,
            yolo_half=False, use_tf32=False, amp_dtype="fp32",
            embed_batch=8, jobs_per_pass=2, tier="cpu",
        )


# --------------------------------------------------------------------------- #
#  Model resolution (download on CPU during ZeroGPU startup)
# --------------------------------------------------------------------------- #
def _resolve_detector_path(local_path: str = "models/best.pt") -> str:
    if os.path.isfile(local_path):
        return local_path

    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    print(f"[models] Downloading detector {DETECTOR_HF_MODEL_REPO}/{DETECTOR_FILENAME} …", flush=True)
    return hf_hub_download(repo_id=DETECTOR_HF_MODEL_REPO, filename=DETECTOR_FILENAME, token=token)


def _resolve_embedder_path(repo_id: str = EMBEDDER_HF_MODEL_REPO) -> str:
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    print(f"[models] Downloading embedder {repo_id} …", flush=True)
    return snapshot_download(
        repo_id=repo_id,
        token=token,
        ignore_patterns=["*.md", "*.jpg", "*.jpeg", "*.png", "*.webp", "*.mp4", "*.pt", "*.pth"],
    )


def resolve_model_paths(
    detector_weights: str = "models/best.pt",
    embedder_repo: str = EMBEDDER_HF_MODEL_REPO,
) -> tuple[str, str]:
    det_path = _resolve_detector_path(detector_weights)
    emb_path = _resolve_embedder_path(embedder_repo)
    return det_path, emb_path


# --------------------------------------------------------------------------- #
#  Pre-processing helpers (matched to training Letterbox & Normalize)
# --------------------------------------------------------------------------- #
class Letterbox:
    def __init__(self, size: int, fill: int = EMBED_PAD_COLOR) -> None:
        self.size = int(size)
        self.fill = int(fill)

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


def as_rgb_array(image) -> np.ndarray:
    """PIL image or HxWx3 uint8 RGB ndarray -> HxWx3 uint8 RGB ndarray."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    return image


def _to_pil_rgb(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(image).convert("RGB")


# --------------------------------------------------------------------------- #
#  Hugging Face AutoModel embedder (safetensors head, 512d)
# --------------------------------------------------------------------------- #
@dataclass
class EmbedderSession:
    """Runtime wrapper around Be-Un-Merre-Human/Anime-Character-Embedder."""
    model: object
    transform: object
    device: str
    is_cuda: bool
    amp_dtype: object
    amp_dtype_name: str
    img_size: int
    emb_dim: int
    model_id: str

    @property
    def runtime(self) -> str:
        return f"PyTorch ({self.device}, {self.amp_dtype_name})"


def _make_embedder(model_ref: str, profile: GPUProfile) -> EmbedderSession:
    import torch
    import torchvision.transforms as T
    from transformers import AutoModel

    is_local = os.path.isdir(model_ref)
    token = None if is_local else (os.environ.get("HF_TOKEN") or None)

    model = AutoModel.from_pretrained(
        model_ref,
        trust_remote_code=True,
        token=token,
    ).to(device=profile.device, dtype=torch.float32).eval()

    cfg = model.config
    img_size = int(getattr(cfg, "img_size", EMBED_SIZE))
    letterbox_fill = int(getattr(cfg, "letterbox_fill", EMBED_PAD_COLOR))
    normalize_mean = tuple(getattr(cfg, "normalize_mean", NORMALIZE_MEAN))
    normalize_std = tuple(getattr(cfg, "normalize_std", NORMALIZE_STD))
    emb_dim = int(getattr(cfg, "emb_dim", EMBED_DIM))

    if emb_dim != EMBED_DIM:
        raise ValueError(
            f"Embedder config reports emb_dim={emb_dim}, expected {EMBED_DIM} "
            "for LanceDB table 'identities'."
        )

    transform = T.Compose([
        Letterbox(img_size, fill=letterbox_fill),
        T.ToTensor(),
        T.Normalize(normalize_mean, normalize_std),
    ])

    amp_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    amp_dtype = amp_map.get(profile.amp_dtype, torch.float32)

    sess = EmbedderSession(
        model=model,
        transform=transform,
        device=profile.device,
        is_cuda=profile.is_cuda,
        amp_dtype=amp_dtype,
        amp_dtype_name=profile.amp_dtype,
        img_size=img_size,
        emb_dim=emb_dim,
        model_id=EMBEDDER_HF_MODEL_REPO,
    )

    # Smoke test to catch shape or CUDA/cuDNN issues immediately
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=profile.is_cuda):
        dummy = torch.zeros(1, 3, img_size, img_size, device=profile.device, dtype=torch.float32)
        out = sess.model(dummy)
    if not isinstance(out, torch.Tensor) or tuple(out.shape) != (1, emb_dim):
        got = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
        raise RuntimeError(f"Embedder smoke test returned {got}, expected Tensor{(1, emb_dim)}.")

    print(
        f"[embedder] Loaded {sess.model_id} | img_size={img_size} | fill={letterbox_fill} | "
        f"dim={emb_dim} | runtime={sess.runtime}",
        flush=True,
    )
    return sess


def get_embedder_session(model_ref: str, profile: GPUProfile) -> EmbedderSession:
    """Return a per-PID cached PyTorch embedder session configured for `profile`."""
    key = (os.getpid(), model_ref, profile.device, profile.tier)
    with _EMBEDDER_LOCK:
        sess = _EMBEDDER_CACHE.get(key)
        if sess is None:
            sess = _make_embedder(model_ref, profile)
            _EMBEDDER_CACHE[key] = sess
        return sess


# --------------------------------------------------------------------------- #
#  YOLO detector (Ultralytics)
# --------------------------------------------------------------------------- #
class YoloDetector:
    """
    Wrapper around the fine-tuned Ultralytics YOLO weights.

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
    embedder_repo: str = EMBEDDER_HF_MODEL_REPO,
) -> tuple[YoloDetector, str]:
    """Startup loader for ZeroGPU: downloads on CPU (0 GPU quota) and loads YOLO on CPU."""
    detector_path, embedder_path = resolve_model_paths(detector_weights, embedder_repo)
    detector = YoloDetector(detector_path, device="cpu", half=False)
    print(f"Detector weights ready (CPU startup): {detector_path}", flush=True)
    print(f"Embedder snapshot ready (lazy GPU init): {embedder_path}", flush=True)
    return detector, embedder_path


# --------------------------------------------------------------------------- #
#  Embedder inference
# --------------------------------------------------------------------------- #
_OOM_TOKENS = (
    "out of memory",
    "cuda_error_out_of_memory",
    "failed to allocate",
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


def run_embedder_batch(
    embedder_session: EmbedderSession,
    raw_crops: list,
    max_batch: int = 64,
) -> np.ndarray:
    """List of RGB ndarrays or PIL crops -> (N, D) float32 L2-normalised embeddings."""
    if not raw_crops:
        return np.empty((0, embedder_session.emb_dim), np.float32)

    import torch
    import torch.nn.functional as F

    transform = embedder_session.transform
    if len(raw_crops) == 1:
        prepped = [transform(_to_pil_rgb(raw_crops[0]))]
    else:
        prepped = list(_get_pool().map(lambda c: transform(_to_pil_rgb(c)), raw_crops))

    batch_size = max(1, min(int(max_batch), len(prepped)))
    out: list[np.ndarray] = []
    i = 0
    while i < len(prepped):
        cur = min(batch_size, len(prepped) - i)
        try:
            batch_t = torch.stack(prepped[i:i + cur], dim=0).to(
                device=embedder_session.device,
                dtype=torch.float32,
            ).contiguous()
            with torch.inference_mode(), torch.amp.autocast(
                "cuda", dtype=embedder_session.amp_dtype, enabled=embedder_session.is_cuda
            ):
                embs = embedder_session.model(batch_t)
            embs = F.normalize(embs.float(), p=2, dim=1).cpu().numpy().astype(np.float32)
            out.append(embs)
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