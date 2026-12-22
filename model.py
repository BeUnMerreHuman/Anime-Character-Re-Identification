from __future__ import annotations

import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image
from ultralytics import YOLO

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_SCALE = (1.0 / (255.0 * IMAGENET_STD)).astype(np.float32)
_BIAS = (IMAGENET_MEAN / IMAGENET_STD).astype(np.float32)

EMBED_SIZE = (384, 384)
EMBED_DIM = 512
EMBED_PAD_COLOR = 128

# YOLO detector defaults (kept fixed to preserve trained calibration)
DET_CONF  = 0.35
DET_IOU   = 0.50
DET_IMGSZ = 640

_GIB = 1024 ** 3

# Hugging Face Hub model repositories & filenames
DETECTOR_HF_MODEL_REPO = os.environ.get(
    "DETECTOR_HF_MODEL_REPO", "Be-Un-Merre-Human/Anime-Character-Detector"
)
EMBEDDER_HF_MODEL_REPO = os.environ.get(
    "EMBEDDER_HF_MODEL_REPO", "Be-Un-Merre-Human/Anime-Character-Embedder"
)
DETECTOR_FILENAME = os.environ.get("DETECTOR_FILENAME", "best.pt")
EMBEDDER_FILENAME = os.environ.get("EMBEDDER_FILENAME", "best_model_head.pt")

# Standard DINOv3 ViT head counts by hidden_size (S/S+: 384, B: 768, L: 1024, H+: 1280, 7B: 4096)
_DINOV3_HEADS_BY_DIM = {
    384: 6,
    768: 12,
    1024: 16,
    1280: 20,
    4096: 32,
}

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
                yolo_half=False, use_tf32=False, amp_dtype="fp32",
                embed_batch=_apply_batch_override(8), jobs_per_pass=2,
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
            embed_batch=_apply_batch_override(embed_batch),
            jobs_per_pass=jobs_per_pass,
            tier=tier,
        )
    except Exception as exc:
        print(f"[gpu] CUDA probe failed ({exc!r}); falling back to CPU.", flush=True)
        return GPUProfile(
            name="CPU", device="cpu", is_cuda=False,
            total_vram_gb=0.0, free_vram_gb=0.0, cc_major=0, cc_minor=0,
            yolo_half=False, use_tf32=False, amp_dtype="fp32",
            embed_batch=_apply_batch_override(8), jobs_per_pass=2,
            tier="cpu",
        )


# --------------------------------------------------------------------------- #
#  Model resolution (local first, otherwise download from Hugging Face Hub)
# --------------------------------------------------------------------------- #
def _resolve_hf_file(local_path: str, repo_id: str, filename: str, label: str) -> str:
    if os.path.isfile(local_path):
        return local_path

    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    print(f"[models] Downloading {label} {repo_id}/{filename} …", flush=True)
    return hf_hub_download(repo_id=repo_id, filename=filename, token=token)


def resolve_model_paths(
    detector_weights: str = "models/best.pt",
    embedder_ckpt: str = "models/best_model_head.pt",
) -> tuple[str, str]:
    det_path = _resolve_hf_file(
        detector_weights, DETECTOR_HF_MODEL_REPO, DETECTOR_FILENAME, "detector"
    )
    emb_path = _resolve_hf_file(
        embedder_ckpt, EMBEDDER_HF_MODEL_REPO, EMBEDDER_FILENAME, "embedder"
    )
    return det_path, emb_path


# --------------------------------------------------------------------------- #
#  Pre-processing helpers (matched to training Letterbox & Normalize)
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


def letterbox(rgb, size: int = EMBED_SIZE[0], fill: int = EMBED_PAD_COLOR):
    """
    Aspect-preserving resize + centre pad to size x size.
    Matches the PIL `Letterbox` transform used during training:
    BICUBIC when upscaling, BILINEAR when downscaling, rounded dimensions, gray pad.
    """
    pil_img = rgb.convert("RGB") if isinstance(rgb, Image.Image) else Image.fromarray(rgb).convert("RGB")
    w, h = pil_img.size
    ratio = size / max(w, h)
    new_w, new_h = max(1, round(w * ratio)), max(1, round(h * ratio))
    resample = Image.Resampling.BICUBIC if ratio > 1 else Image.Resampling.BILINEAR
    resized = pil_img.resize((new_w, new_h), resample=resample)
    canvas = Image.new("RGB", (size, size), (fill, fill, fill))
    pad_w, pad_h = (size - new_w) // 2, (size - new_h) // 2
    canvas.paste(resized, (pad_w, pad_h))
    return np.asarray(canvas), ratio, pad_w, pad_h


# --------------------------------------------------------------------------- #
#  PyTorch AnimeEmbedder (matches training script architecture)
# --------------------------------------------------------------------------- #
@dataclass
class EmbedderSession:
    """Runtime wrapper around the merged PyTorch AnimeEmbedder checkpoint."""
    model: object
    device: str
    is_cuda: bool
    amp_dtype: object
    amp_dtype_name: str
    img_size: int
    emb_dim: int
    eval_space: str
    threshold: float | None
    model_id: str

    def get_providers(self) -> list[str]:
        """Compatibility helper for stats/logging callers expecting ORT-like output."""
        return [f"PyTorch ({self.device}, {self.amp_dtype_name})"]


def _pool_features(out, num_registers: int = 4):
    import torch.nn.functional as F  # noqa: F401  (kept local for ZeroGPU import safety)

    lhs = out.last_hidden_state
    if lhs.dim() == 4:  # ConvNeXt fallback: (B, C, H, W)
        return lhs.mean(dim=(2, 3)).float(), lhs.amax(dim=(2, 3)).float()

    cls_tok = out.pooler_output.float()
    patches = lhs[:, 1 + num_registers:, :].float()
    patch_mean = patches.mean(dim=1)
    return cls_tok, patch_mean


def _has_param_bias(state_dict: dict, prefix: str) -> bool:
    return f"{prefix}.bias" in state_dict or f"{prefix}.base_layer.bias" in state_dict


def _build_base_backbone(state_dict: dict, ckpt_cfg: dict):
    """
    Build the bare DINOv3 backbone architecture without downloading gated base weights.
    The checkpoint's `state_dict` already contains all base + LoRA + head weights.
    """
    from transformers import AutoConfig, AutoModel

    env_base = os.environ.get("EMBEDDER_BASE_MODEL_REPO", "").strip()
    local_base = str(ckpt_cfg.get("model_path", "") or "").strip()

    if env_base:
        token = os.environ.get("HF_TOKEN") or None
        cfg = AutoConfig.from_pretrained(env_base, token=token)
        return AutoModel.from_config(cfg)

    if local_base and os.path.isdir(local_base) and os.path.isfile(os.path.join(local_base, "config.json")):
        cfg = AutoConfig.from_pretrained(local_base)
        return AutoModel.from_config(cfg)

    from transformers import DINOv3ViTConfig

    bb_prefix = "backbone.base_model.model."
    patch_key = f"{bb_prefix}embeddings.patch_embeddings.weight"
    if patch_key not in state_dict:
        raise KeyError(
            f"Could not find '{patch_key}' in checkpoint state_dict. "
            "Set EMBEDDER_BASE_MODEL_REPO to the base model repo/path to load its config.json."
        )

    patch_w = state_dict[patch_key]
    hidden_size = int(patch_w.shape[0])
    num_channels = int(patch_w.shape[1])
    patch_size = int(patch_w.shape[-1])

    reg_key = f"{bb_prefix}embeddings.register_tokens"
    inferred_regs = int(state_dict[reg_key].shape[1]) if reg_key in state_dict else 0
    num_register_tokens = int(ckpt_cfg.get("num_register_tokens", inferred_regs))

    layer_re = re.compile(r"\.layer\.(\d+)\.")
    layer_idxs = [int(m.group(1)) for k in state_dict if (m := layer_re.search(k))]
    if not layer_idxs:
        raise ValueError("Could not infer num_hidden_layers from checkpoint state_dict.")
    num_hidden_layers = max(layer_idxs) + 1

    up_key = next(
        (
            k for k in (
                f"{bb_prefix}layer.0.mlp.up_proj.weight",
                f"{bb_prefix}layer.0.mlp.up_proj.base_layer.weight",
            )
            if k in state_dict
        ),
        None,
    )
    intermediate_size = int(state_dict[up_key].shape[0]) if up_key else hidden_size * 4
    use_gated_mlp = any(".mlp.gate_proj." in k for k in state_dict)
    num_attention_heads = _DINOV3_HEADS_BY_DIM.get(hidden_size, max(1, hidden_size // 64))

    cfg = DINOv3ViTConfig(
        patch_size=patch_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
        rope_theta=100.0,
        image_size=int(ckpt_cfg.get("img_size", EMBED_SIZE[0])),
        num_channels=num_channels,
        query_bias=_has_param_bias(state_dict, f"{bb_prefix}layer.0.attention.q_proj"),
        key_bias=_has_param_bias(state_dict, f"{bb_prefix}layer.0.attention.k_proj"),
        value_bias=_has_param_bias(state_dict, f"{bb_prefix}layer.0.attention.v_proj"),
        proj_bias=_has_param_bias(state_dict, f"{bb_prefix}layer.0.attention.o_proj"),
        mlp_bias=_has_param_bias(state_dict, f"{bb_prefix}layer.0.mlp.up_proj"),
        use_gated_mlp=use_gated_mlp,
        num_register_tokens=num_register_tokens,
    )
    return AutoModel.from_config(cfg)


def _make_embedder(path: str, profile: GPUProfile) -> EmbedderSession:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Embedder checkpoint not found: {path}")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(f"Unexpected checkpoint format in {path}: missing 'state_dict'.")

    state_dict = ckpt["state_dict"]
    ckpt_cfg = ckpt.get("config", {}) or {}

    img_size = int(ckpt_cfg.get("img_size", EMBED_SIZE[0]))
    emb_dim = int(ckpt_cfg.get("emb_dim", EMBED_DIM))
    lora_r = int(ckpt_cfg.get("lora_r", 16))
    lora_alpha = int(ckpt_cfg.get("lora_alpha", 32))
    lora_targets = list(ckpt_cfg.get("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"]))
    eval_space = str(ckpt_cfg.get("eval_space", "head"))
    threshold_raw = ckpt.get("threshold")
    threshold = float(threshold_raw) if threshold_raw is not None else None

    base_backbone = _build_base_backbone(state_dict, ckpt_cfg)
    hidden = int(base_backbone.config.hidden_size)
    num_registers = int(
        ckpt_cfg.get("num_register_tokens", getattr(base_backbone.config, "num_register_tokens", 0))
    )

    class _AnimeEmbedder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_registers = num_registers
            self.eval_space = eval_space
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=lora_targets,
                bias="none",
            )
            self.backbone = get_peft_model(base_backbone, lora_cfg)
            self.head = nn.Sequential(
                nn.LayerNorm(hidden * 2),
                nn.Linear(hidden * 2, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(512, emb_dim, bias=False),
            )

        def forward(self, pixel_values):
            cls_tok, patch_mean = _pool_features(
                self.backbone(pixel_values=pixel_values), self.num_registers
            )
            if self.eval_space == "backbone":
                return F.normalize(
                    torch.cat([F.normalize(cls_tok, dim=1), F.normalize(patch_mean, dim=1)], dim=1),
                    p=2,
                    dim=1,
                )
            return F.normalize(self.head(torch.cat([cls_tok, patch_mean], dim=1)), p=2, dim=1)

    def _remap_backbone_state_dict(src: dict, target_keys: set[str]) -> tuple[dict, int]:
        p1 = "backbone.base_model.model."
        p2 = "backbone.base_model.model.model."
        out, count = {}, 0
        for k, v in src.items():
            if k in target_keys:
                out[k] = v
            elif k.startswith(p1) and (alt := p2 + k[len(p1):]) in target_keys:
                out[alt] = v
                count += 1
            elif k.startswith(p2) and (alt := p1 + k[len(p2):]) in target_keys:
                out[alt] = v
                count += 1
            else:
                out[k] = v
        return out, count

    model = _AnimeEmbedder()
    remapped_sd, n_remapped = _remap_backbone_state_dict(
    state_dict, set(model.state_dict().keys())
    )
    if n_remapped:
        print(
            f"[embedder] Remapped {n_remapped} backbone key(s) to match installed transformers layout.",
            flush=True,
        )
    model.load_state_dict(remapped_sd, strict=True)
    model.eval()

    # Bake LoRA adapters into base linear layers to remove runtime adapter overhead
    if hasattr(model.backbone, "merge_and_unload"):
        model.backbone = model.backbone.merge_and_unload()
    model.backbone.eval()

    model = model.to(device=profile.device, dtype=torch.float32, memory_format=torch.contiguous_format)

    amp_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    amp_dtype = amp_map.get(profile.amp_dtype, torch.float32)
    out_dim = hidden * 2 if eval_space == "backbone" else emb_dim

    model_id = f"{EMBEDDER_HF_MODEL_REPO}:{os.path.basename(path)}:{eval_space}:{out_dim}d"
    sess = EmbedderSession(
        model=model,
        device=profile.device,
        is_cuda=profile.is_cuda,
        amp_dtype=amp_dtype,
        amp_dtype_name=profile.amp_dtype,
        img_size=img_size,
        emb_dim=out_dim,
        eval_space=eval_space,
        threshold=threshold,
        model_id=model_id,
    )

    # Smoke test to catch shape or CUDA/cuDNN issues immediately
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=profile.is_cuda):
        dummy = torch.zeros(1, 3, img_size, img_size, device=profile.device, dtype=torch.float32)
        out = sess.model(dummy)
    if tuple(out.shape) != (1, out_dim):
        raise RuntimeError(f"Embedder smoke test returned shape {tuple(out.shape)}, expected (1, {out_dim}).")

    print(
        f"[embedder] Loaded {model_id} | img_size={img_size} | dim={out_dim} | "
        f"val_thr={threshold if threshold is not None else 'n/a'} | "
        f"provider={sess.get_providers()[0]}",
        flush=True,
    )
    return sess


def get_embedder_session(path: str, profile: GPUProfile) -> EmbedderSession:
    """Return a per-PID cached PyTorch embedder session configured for `profile`."""
    key = (os.getpid(), path, profile.device, profile.tier)
    with _EMBEDDER_LOCK:
        sess = _EMBEDDER_CACHE.get(key)
        if sess is None:
            sess = _make_embedder(path, profile)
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
    embedder_ckpt: str = "models/best_model_head.pt",
) -> tuple[YoloDetector, str]:
    """Startup loader for ZeroGPU: downloads on CPU (0 GPU quota) and loads YOLO on CPU."""
    detector_weights, embedder_ckpt = resolve_model_paths(detector_weights, embedder_ckpt)
    detector = YoloDetector(detector_weights, device="cpu", half=False)
    print(f"Detector weights ready (CPU startup): {detector_weights}", flush=True)
    print(f"Embedder checkpoint ready (lazy GPU init): {embedder_ckpt}", flush=True)
    return detector, embedder_ckpt


def load_pipeline(
    detector_weights: str = "models/best.pt",
    embedder_ckpt: str = "models/best_model_head.pt",
):
    """Backwards-compatible eager loader (for local CLI/scripts outside ZeroGPU)."""
    detector_weights, embedder_ckpt = resolve_model_paths(detector_weights, embedder_ckpt)
    profile = detect_gpu_profile()
    detector = YoloDetector(detector_weights, device=profile.device, half=profile.yolo_half)
    embedder = get_embedder_session(embedder_ckpt, profile)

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
#  Embedder inference
# --------------------------------------------------------------------------- #
def _prep_crop(crop, img_size: int = EMBED_SIZE[0]) -> np.ndarray:
    canvas, _, _, _ = letterbox(crop, img_size, fill=EMBED_PAD_COLOR)
    return preprocess_image(canvas)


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

    img_size = embedder_session.img_size
    if len(raw_crops) == 1:
        prepped = [_prep_crop(raw_crops[0], img_size)]
    else:
        prepped = list(_get_pool().map(lambda c: _prep_crop(c, img_size), raw_crops))

    batch_size = max(1, min(int(max_batch), len(prepped)))
    out: list[np.ndarray] = []
    i = 0
    while i < len(prepped):
        cur = min(batch_size, len(prepped) - i)
        try:
            batch_np = np.stack(prepped[i:i + cur], axis=0)
            batch_t = torch.from_numpy(batch_np).to(
                device=embedder_session.device,
                dtype=torch.float32,
                non_blocking=embedder_session.is_cuda,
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


def run_embedder(embedder_session: EmbedderSession, raw_crop) -> np.ndarray:
    return run_embedder_batch(embedder_session, [raw_crop])[0]