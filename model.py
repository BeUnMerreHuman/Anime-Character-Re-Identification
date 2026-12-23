from __future__ import annotations

import contextlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
from PIL import Image
from transformers import AutoModel
from ultralytics import YOLO

DEFAULT_DETECTOR_WEIGHTS = "models/detector/best.pt"
DEFAULT_EMBEDDER_DIR = "models/embedder"
DEFAULT_DETECTOR_REPO_ID = "Be-Un-Merre-Human/Anime-Character-Detector"
DEFAULT_EMBEDDER_REPO_ID = "Be-Un-Merre-Human/Anime-Character-Embedder"

# Tunable YOLO defaults (forwarded to both predict() and video_inference model.track())
DEFAULT_DETECTOR_CONF = 0.45            # Ultralytics default: ~0.25 (predict) / ~0.10 (track)
DEFAULT_DETECTOR_IOU = 0.50             # Ultralytics default: 0.70 (lower kills duplicate boxes)
DEFAULT_DETECTOR_IMGSZ = 640            # Try 960 or 1280 for small/distant characters
DEFAULT_DETECTOR_MAX_DET = 100          # Ultralytics default: 300
DEFAULT_DETECTOR_AGNOSTIC_NMS = False   # Set True if different classes box the same character
DEFAULT_DETECTOR_HALF = True            # FP16 on CUDA only (set False if warnings appear)
DEFAULT_DETECTOR_AUGMENT = False        # TTA (slower; keep False for video)
DEFAULT_DETECTOR_CLASSES: list[int] | None = None

DEFAULT_EMBEDDER_AMP = True             # FP16 autocast on CUDA (outputs stay FP32 after L2 norm)

_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))


def _resolve_device(device: str | int | None = None) -> str:
    if device is None:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    dev = str(device).strip()
    if dev.isdigit():
        return f"cuda:{dev}"
    if dev == "cuda":
        return "cuda:0"
    return dev


def _format_device(device_str: str) -> str:
    dev = str(device_str).strip().lower()
    if dev.startswith("cuda"):
        if torch.cuda.is_available():
            try:
                idx = int(dev.split(":", 1)[1]) if ":" in dev else 0
                return f"{device_str} (GPU: {torch.cuda.get_device_name(idx)})"
            except (ValueError, RuntimeError, IndexError):
                pass
        return f"{device_str} (GPU)"
    if dev == "mps":
        return f"{device_str} (GPU)"
    return f"{device_str} (CPU)"


def _is_valid_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _has_required_auto_map_files(model_dir: Path) -> bool:
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False

    auto_map = cfg.get("auto_map")
    if not isinstance(auto_map, dict):
        return True

    for ref in auto_map.values():
        entries = ref if isinstance(ref, list) else [ref]
        for entry in entries:
            if not isinstance(entry, str) or "--" in entry or "." not in entry:
                continue
            module_name = entry.rsplit(".", 1)[0]
            py_file = model_dir / Path(*module_name.split(".")).with_suffix(".py")
            if not _is_valid_file(py_file):
                return False
    return True


def _is_model_downloaded(model_dir: Path) -> bool:
    if not model_dir.is_dir() or not _is_valid_file(model_dir / "config.json"):
        return False

    if not _has_required_auto_map_files(model_dir):
        return False

    for index_pattern in ("*.safetensors.index.json", "*.bin.index.json"):
        index_files = list(model_dir.glob(index_pattern))
        if index_files:
            try:
                data = json.loads(index_files[0].read_text(encoding="utf-8"))
                weight_map = data.get("weight_map") if isinstance(data, dict) else None
                if not isinstance(weight_map, dict) or not weight_map:
                    return False
                return all(
                    _is_valid_file(model_dir / shard)
                    for shard in set(weight_map.values())
                )
            except (OSError, ValueError):
                return False

    return any(
        _is_valid_file(p)
        for pattern in ("*.safetensors", "*.bin")
        for p in model_dir.glob(pattern)
    )


def _ensure_embedder_model(
    model_path: str,
    repo_id: str | None = DEFAULT_EMBEDDER_REPO_ID,
    local_files_only: bool = False,
) -> Path:
    model_dir = Path(model_path)
    if _is_model_downloaded(model_dir):
        print(f"Embedder found locally at '{model_dir}'. Skipping download.")
        return model_dir

    if local_files_only:
        raise FileNotFoundError(
            f"Embedder model not found in '{model_dir}' and local_files_only=True."
        )

    if not repo_id:
        raise ValueError(
            f"Embedder model not found in '{model_dir}'. "
            f"Pass `repo_id` (e.g. '{DEFAULT_EMBEDDER_REPO_ID}') to download it from Hugging Face."
        )

    print(f"Embedder not found in '{model_dir}'. Downloading '{repo_id}' from Hugging Face...")
    model_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(model_dir),
    )
    if not _is_model_downloaded(model_dir):
        raise FileNotFoundError(
            f"Downloaded '{repo_id}' into '{model_dir}', but expected config.json, "
            "weights (.safetensors/.bin), or auto_map .py files are missing."
        )
    return model_dir


def _find_pt_in_dir(directory: Path, recursive: bool = False) -> Path | None:
    if not directory.is_dir():
        return None
    iterator = directory.rglob("*.pt") if recursive else directory.glob("*.pt")
    candidates = sorted(
        p for p in iterator
        if ".cache" not in p.parts and _is_valid_file(p)
    )
    return candidates[0] if candidates else None


def _find_local_detector(weights_path: Path) -> Path | None:
    if _is_valid_file(weights_path):
        return weights_path

    if weights_path.is_dir():
        default_in_dir = weights_path / Path(DEFAULT_DETECTOR_WEIGHTS).name
        if _is_valid_file(default_in_dir):
            return default_in_dir
        recursive = weights_path.name == "detector"
        direct = _find_pt_in_dir(weights_path, recursive=recursive)
        if direct is not None:
            return direct
        return None if recursive else _find_pt_in_dir(weights_path / "detector", recursive=True)

    if weights_path.name == Path(DEFAULT_DETECTOR_WEIGHTS).name:
        return _find_pt_in_dir(weights_path.parent / "detector", recursive=True)

    return None


def _pick_remote_pt_file(repo_files: list[str], preferred_name: str | None) -> str | None:
    pt_files = [f for f in repo_files if f.lower().endswith(".pt")]
    if not pt_files:
        return None
    if preferred_name:
        for f in pt_files:
            if f == preferred_name:
                return f
        for f in pt_files:
            if Path(f).name == preferred_name:
                return f
    pt_files.sort(key=lambda f: (f.count("/"), f))
    return pt_files[0]


def _ensure_detector_weights(
    weights_path: str,
    repo_id: str | None = DEFAULT_DETECTOR_REPO_ID,
    local_files_only: bool = False,
) -> Path:
    target = Path(weights_path)
    local = _find_local_detector(target)
    if local is not None:
        print(f"Detector found locally at '{local}'. Skipping download.")
        return local

    if local_files_only:
        raise FileNotFoundError(
            f"Detector weights not found at '{target}' and local_files_only=True."
        )

    if not repo_id:
        raise ValueError(
            f"Detector weights not found at '{target}'. "
            f"Pass `repo_id` (e.g. '{DEFAULT_DETECTOR_REPO_ID}') to download them from Hugging Face."
        )

    print(f"Detector not found at '{target}'. Checking '{repo_id}' on Hugging Face...")
    repo_files = list_repo_files(repo_id=repo_id)
    is_dir_target = target.is_dir() or not target.suffix
    preferred = None if is_dir_target else target.name
    remote_file = _pick_remote_pt_file(repo_files, preferred_name=preferred)
    if remote_file is None:
        raise FileNotFoundError(
            f"No YOLO '.pt' weight file found in '{repo_id}'. "
            f"Available files: {repo_files}"
        )

    if is_dir_target:
        if target.name == "detector" or remote_file == Path(remote_file).name:
            download_dir = target
        else:
            download_dir = target / "detector"
    elif remote_file == target.name:
        download_dir = target.parent
    else:
        download_dir = target.parent / "detector"

    download_dir.mkdir(parents=True, exist_ok=True)
    expected_local = download_dir / remote_file
    force = expected_local.is_file() and not _is_valid_file(expected_local)
    print(f"Downloading '{remote_file}' from '{repo_id}' to '{download_dir}'...")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=remote_file,
        local_dir=str(download_dir),
        force_download=force,
    )
    return Path(downloaded)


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
        model_path: str = DEFAULT_EMBEDDER_DIR,
        device: str | int | None = None,
        local_files_only: bool = False,
        repo_id: str | None = DEFAULT_EMBEDDER_REPO_ID,
        use_amp: bool = DEFAULT_EMBEDDER_AMP,
    ) -> None:
        self.device = _resolve_device(device)
        self.use_amp = bool(use_amp and self.device.startswith("cuda"))
        resolved_path = _ensure_embedder_model(
            model_path,
            repo_id=repo_id,
            local_files_only=local_files_only,
        )
        self.model = (
            AutoModel.from_pretrained(
                str(resolved_path),
                trust_remote_code=True,
                local_files_only=True,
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

    @property
    def actual_device(self) -> str:
        try:
            return str(next(self.model.parameters()).device)
        except StopIteration:
            return self.device

    def _prep_crop(self, crop) -> torch.Tensor:
        img = crop if isinstance(crop, Image.Image) else Image.fromarray(crop)
        return self.transform(img)

    def embed_batch(self, raw_crops: list, max_batch: int = 64) -> np.ndarray:
        if not raw_crops:
            return np.empty((0, 0), np.float32)

        prepped = list(_POOL.map(self._prep_crop, raw_crops))
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if self.use_amp
            else contextlib.nullcontext()
        )

        out = []
        with self._lock, torch.inference_mode(), amp_ctx:
            for i in range(0, len(prepped), max_batch):
                batch = torch.stack(prepped[i:i + max_batch]).to(self.device)
                emb = self.model(batch)
                if not isinstance(emb, torch.Tensor):
                    raise TypeError(f"Expected Tensor from embedder model, got {type(emb).__name__}")
                out.append(F.normalize(emb.float()).cpu().numpy())

        return np.concatenate(out)


class Detector:
    def __init__(
        self,
        weights: str = DEFAULT_DETECTOR_WEIGHTS,
        device: str | int | None = None,
        local_files_only: bool = False,
        repo_id: str | None = DEFAULT_DETECTOR_REPO_ID,
        conf: float = DEFAULT_DETECTOR_CONF,
        iou: float = DEFAULT_DETECTOR_IOU,
        imgsz: int = DEFAULT_DETECTOR_IMGSZ,
        max_det: int = DEFAULT_DETECTOR_MAX_DET,
        agnostic_nms: bool = DEFAULT_DETECTOR_AGNOSTIC_NMS,
        half: bool = DEFAULT_DETECTOR_HALF,
        augment: bool = DEFAULT_DETECTOR_AUGMENT,
        classes: list[int] | None = DEFAULT_DETECTOR_CLASSES,
    ) -> None:
        resolved_path = _ensure_detector_weights(
            weights,
            repo_id=repo_id,
            local_files_only=local_files_only,
        )
        self.weights = str(resolved_path)
        self.device = _resolve_device(device)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.max_det = max_det
        self.agnostic_nms = agnostic_nms
        self.half = bool(half and self.device.startswith("cuda"))
        self.augment = augment
        self.classes = list(classes) if classes is not None else None
        self._model = YOLO(self.weights)
        self._lock = threading.Lock()

    @property
    def actual_device(self) -> str:
        predictor = getattr(self._model, "predictor", None)
        if predictor is not None and getattr(predictor, "device", None) is not None:
            return str(predictor.device)
        inner = getattr(self._model, "model", None)
        if inner is not None:
            try:
                return str(next(inner.parameters()).device)
            except StopIteration:
                pass
        return self.device

    @property
    def infer_kwargs(self) -> dict:
        kwargs: dict = {
            "device": self.device,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "max_det": self.max_det,
            "agnostic_nms": self.agnostic_nms,
            "half": self.half,
            "augment": self.augment,
        }
        if self.classes is not None:
            kwargs["classes"] = list(self.classes)
        return kwargs

    def _build_kwargs(
        self,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        max_det: int | None = None,
        agnostic_nms: bool | None = None,
        half: bool | None = None,
        augment: bool | None = None,
        classes: list[int] | None = None,
    ) -> dict:
        kwargs = self.infer_kwargs
        kwargs["verbose"] = False
        overrides = {
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz,
            "max_det": max_det,
            "agnostic_nms": agnostic_nms,
            "half": half,
            "augment": augment,
            "classes": classes,
        }
        for key, val in overrides.items():
            if val is not None:
                kwargs[key] = (
                    bool(val and self.device.startswith("cuda"))
                    if key == "half"
                    else val
                )
        return kwargs

    @staticmethod
    def _format_boxes(res):
        b = res.boxes
        if b is None or len(b) == 0:
            return np.empty((0, 4), np.float32), np.array([], np.float32), np.array([], np.int64)

        boxes = b.xyxy.cpu().numpy()
        scores = b.conf.cpu().numpy()
        labels = b.cls.cpu().numpy().astype(np.int64)

        ok = ((boxes[:, 2] - boxes[:, 0]) >= 2) & ((boxes[:, 3] - boxes[:, 1]) >= 2)
        return boxes[ok], scores[ok], labels[ok]

    def new_tracking_model(self) -> YOLO:
        return YOLO(self.weights)

    def predict(
        self,
        image,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        max_det: int | None = None,
        agnostic_nms: bool | None = None,
        half: bool | None = None,
        augment: bool | None = None,
        classes: list[int] | None = None,
    ):
        kwargs = self._build_kwargs(
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            half=half,
            augment=augment,
            classes=classes,
        )
        with self._lock:
            res = self._model.predict(image, **kwargs)[0]
        return self._format_boxes(res)

    def predict_batch(
        self,
        images: list,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        max_det: int | None = None,
        agnostic_nms: bool | None = None,
        half: bool | None = None,
        augment: bool | None = None,
        classes: list[int] | None = None,
    ):
        if not images:
            return []
        kwargs = self._build_kwargs(
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            agnostic_nms=agnostic_nms,
            half=half,
            augment=augment,
            classes=classes,
        )
        with self._lock:
            results = self._model.predict(images, **kwargs)
        return [self._format_boxes(res) for res in results]


def run_detector(
    detector: Detector,
    image,
    conf: float | None = None,
    iou: float | None = None,
    imgsz: int | None = None,
    max_det: int | None = None,
    agnostic_nms: bool | None = None,
    half: bool | None = None,
    augment: bool | None = None,
    classes: list[int] | None = None,
):
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
    else:
        image = np.ascontiguousarray(image[:, :, ::-1])
    return detector.predict(
        image,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=max_det,
        agnostic_nms=agnostic_nms,
        half=half,
        augment=augment,
        classes=classes,
    )


def load_pipeline(
    detector_weights: str = DEFAULT_DETECTOR_WEIGHTS,
    embedder_path: str = DEFAULT_EMBEDDER_DIR,
    local_files_only: bool = False,
    detector_repo_id: str | None = DEFAULT_DETECTOR_REPO_ID,
    embedder_repo_id: str | None = DEFAULT_EMBEDDER_REPO_ID,
    device: str | int | None = None,
    conf: float = DEFAULT_DETECTOR_CONF,
    iou: float = DEFAULT_DETECTOR_IOU,
    imgsz: int = DEFAULT_DETECTOR_IMGSZ,
    max_det: int = DEFAULT_DETECTOR_MAX_DET,
    agnostic_nms: bool = DEFAULT_DETECTOR_AGNOSTIC_NMS,
    half: bool = DEFAULT_DETECTOR_HALF,
    augment: bool = DEFAULT_DETECTOR_AUGMENT,
    classes: list[int] | None = DEFAULT_DETECTOR_CLASSES,
    embedder_amp: bool = DEFAULT_EMBEDDER_AMP,
):
    detector = Detector(
        detector_weights,
        device=device,
        local_files_only=local_files_only,
        repo_id=detector_repo_id,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        max_det=max_det,
        agnostic_nms=agnostic_nms,
        half=half,
        augment=augment,
        classes=classes,
    )
    embedder = Embedder(
        embedder_path,
        device=detector.device,
        local_files_only=local_files_only,
        repo_id=embedder_repo_id,
        use_amp=embedder_amp,
    )

    # Warm up first so Ultralytics initializes predictor and moves weights onto the target device.
    if isinstance(detector.imgsz, (tuple, list)):
        wh, ww = int(detector.imgsz[0]), int(detector.imgsz[1])
    else:
        wh = ww = int(detector.imgsz)
    run_detector(detector, np.zeros((wh, ww, 3), dtype=np.uint8))
    size = embedder.config.img_size
    run_embedder_batch(embedder, [np.zeros((size, size, 3), dtype=np.uint8)])

    cls_str = f", classes={detector.classes}" if detector.classes is not None else ""
    print(
        f"Detector: YOLO ({detector.weights}) on {_format_device(detector.actual_device)} "
        f"(conf={detector.conf}, iou={detector.iou}, imgsz={detector.imgsz}, "
        f"max_det={detector.max_det}, agnostic_nms={detector.agnostic_nms}, "
        f"half={detector.half}, augment={detector.augment}{cls_str})"
    )
    print(
        f"Embedder: Transformers on {_format_device(embedder.actual_device)} "
        f"(img_size={embedder.config.img_size}, threshold={embedder.threshold}, "
        f"amp={embedder.use_amp})"
    )
    return detector, embedder


def run_embedder_batch(
    embedder: Embedder,
    raw_crops: list,
    max_batch: int = 16,
) -> np.ndarray:
    return embedder.embed_batch(raw_crops, max_batch=max_batch)


def run_embedder(embedder: Embedder, raw_crop) -> np.ndarray:
    return run_embedder_batch(embedder, [raw_crop])[0]