from __future__ import annotations

import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import spaces  # Import before torch/CUDA libraries for ZeroGPU
import cv2
import numpy as np
import torch
from PIL import Image

from database import PersonDatabase
from model import _DETECTORS, _EMBEDDERS, Detector, _ensure_cuda_if_needed

TRACKER_CFG               = "tracktrack.yaml"
SCENE_CUT_THRESHOLD       = 32.0

TOP_CROPS_PER_TRACK       = 4       # crops sent to the embedder per TID (3-4 recommended)
MIN_FRAME_GAP             = 12      # selected crops of one TID must be >= this many frames apart
CAND_MIN_CONF             = 0.65    # detector confidence gate for a crop to be considered
BLUR_THRESHOLD            = 50.0    # Laplacian-variance gate (UI slider overrides)
BLUR_EVAL_SIZE            = 128
MIN_CROP_SIDE             = 40      # px, shorter side of the crop
SHARP_CAP                 = 400.0   # Laplacian variance at which the sharpness score saturates
SIZE_CAP                  = 384.0   # fallback if embedder.config.img_size is unavailable
W_CONF, W_SHARP, W_SIZE   = 0.45, 0.30, 0.25   # prioritize detector confidence over raw edge sharpness

ID_AFTER_FRAMES           = 60      # a TID that has been visible this long (and has a full crop set) is identified early
TRACK_IDLE_FRAMES         = 60      # a TID unseen this long is considered finished and is identified

REID_SIMILARITY_THRESHOLD = 0.78    # centroid median threshold to assign an existing UID
MIN_CROP_SIM              = 0.70    # every inlier crop must clear this centroid similarity
INTRA_TRACK_MIN_SIM       = 0.73    # crops in one TID must agree with the track medoid
ADD_EMB_MIN_SIM           = 0.80    # write floor (strictly > match thr so borderline matches don't drift DB)
ADD_EMB_MAX_SIM           = 0.93    # write ceiling (skip near-duplicate viewpoints)
COVIS_MIN_FRAMES          = 5       # ignore transient <5-frame co-visibility glitches
MAX_EMBS_PER_UID          = 64
MAX_EMBED_BATCH           = 64      # crops sent to the embedder per GPU pass
DEBUG_REID                = False   # set True to print per-track scores for threshold calibration

RENDER_CHUNK              = 16      # frames drawn in parallel per chunk
PASS1_SHARE               = 0.65    # share of progress bar for GPU tracking + embedding
PASS2_SHARE               = 0.70    # cumulative share after CPU DB identification

_VIDEO_POOL: ThreadPoolExecutor | None = None
_VIDEO_POOL_PID: int | None = None
_EPOCH_STRIDE = 1_000_000           # key = epoch * stride + tracker id (epoch bumps on every scene cut)

_PALETTE = [
    (231,  76,  60), ( 46, 204, 113), ( 52, 152, 219), (241, 196,  15),
    (155,  89, 182), (230, 126,  34), (236,  64, 122), ( 39, 174,  96),
    (142,  68, 173), ( 22, 160, 133), (243, 156,  18), (192,  57,  43),
    (  0, 188, 212), (103,  58, 183), (255, 112,  67), ( 96, 125, 139),
]
_UNLABELED_COLOR = (170, 170, 170)


def _get_video_pool() -> ThreadPoolExecutor:
    """Lazily create a per-process thread pool (safe across ZeroGPU forks)."""
    global _VIDEO_POOL, _VIDEO_POOL_PID
    pid = os.getpid()
    if _VIDEO_POOL is None or _VIDEO_POOL_PID != pid:
        _VIDEO_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
        _VIDEO_POOL_PID = pid
    return _VIDEO_POOL


def get_colour_for_id(uid: int) -> tuple[int, int, int]:
    return _PALETTE[(uid - 1) % len(_PALETTE)]


def _build_output_path(input_path: str) -> str:
    stem = os.path.splitext(os.path.basename(input_path))[0]
    return os.path.join(tempfile.gettempdir(), f"{stem}_{uuid.uuid4().hex[:8]}_output.mp4")


def laplacian_variance(bgr_crop: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (BLUR_EVAL_SIZE, BLUR_EVAL_SIZE), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def quality_score(conf: float, sharp: float, w: int, h: int, size_cap: float = SIZE_CAP) -> float:
    size = math.sqrt(max(w * h, 0))
    return (
        W_CONF  * min(max(conf, 0.0), 1.0)
        + W_SHARP * min(sharp / SHARP_CAP, 1.0)
        + W_SIZE  * min(size / max(size_cap, 1.0), 1.0)
    )


class _Cand:
    __slots__ = ("score", "frame", "crop")

    def __init__(self, score: float, frame: int, crop: np.ndarray) -> None:
        self.score, self.frame, self.crop = score, frame, crop


class _Track:
    __slots__ = ("key", "first", "last", "seen", "cands", "closed")

    def __init__(self, key: int, first: int) -> None:
        self.key, self.first, self.last, self.seen = key, first, first, 0
        self.cands: list[_Cand] = []
        self.closed = False


def _slot(cands: list[_Cand], score: float, frame: int) -> int | None:
    for i, o in enumerate(cands):
        if abs(o.frame - frame) < MIN_FRAME_GAP:
            return i if score > o.score else None
    if len(cands) < TOP_CROPS_PER_TRACK:
        return len(cands)
    worst = min(range(len(cands)), key=lambda i: cands[i].score)
    return worst if score > cands[worst].score else None


def _take_closed_track(st: _Track) -> tuple[int, int, list[np.ndarray]] | None:
    if not st.cands:
        return None
    st.closed = True
    crops = [c.crop for c in sorted(st.cands, key=lambda c: -c.score)]
    st.cands = []
    return (st.key, st.first, crops)


def _filter_inliers(
    embs: np.ndarray,
    crops: list[np.ndarray],
) -> tuple[bool, np.ndarray, list[np.ndarray]]:
    embs = np.asarray(embs, dtype=np.float32)
    embs = embs / np.maximum(np.linalg.norm(embs, axis=-1, keepdims=True), 1e-12)
    S = embs @ embs.T
    medoid = int(np.argmax((S >= INTRA_TRACK_MIN_SIM).sum(axis=1)))
    inliers = sorted(i for i in range(len(embs)) if float(S[medoid, i]) >= INTRA_TRACK_MIN_SIM)
    if not inliers:
        inliers = [medoid]
    is_pure = (len(inliers) == len(embs))
    return is_pure, np.ascontiguousarray(embs[inliers]), [crops[i] for i in inliers]


def _embed_on_device(embedder, raw_crops: list[np.ndarray], max_batch: int = MAX_EMBED_BATCH) -> np.ndarray:
    """CPU preprocessing + direct forward pass (safe inside an active @spaces.GPU call)."""
    if not raw_crops:
        return np.empty((0, 0), np.float32)
    prepped = list(_get_video_pool().map(embedder._prep_crop, raw_crops))
    stacked_np = torch.stack(prepped).numpy()
    del prepped
    return embedder._forward_on_device(stacked_np, max_batch=max_batch)


class _FrameReader:
    def __init__(self, cap: cv2.VideoCapture, maxsize: int = 64) -> None:
        self.cap, self.q = cap, queue.Queue(maxsize)
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._t.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self.q.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = self.cap.read()
                if not ok or not self._put(frame):
                    break
        finally:
            self._put(None)

    def get(self):
        return self.q.get()

    def stop(self) -> None:
        self._stop.set()
        self._t.join(timeout=5)
        self.cap.release()


@lru_cache(maxsize=1)
def _pick_encoder() -> str | None:
    # Rendering runs strictly on CPU outside @spaces.GPU, so avoid probing h264_nvenc
    # (note: `import spaces` makes torch.cuda.is_available() return True even off-GPU).
    if shutil.which("ffmpeg") is None:
        return None
    return "libx264"


class _FfmpegWriter:
    def __init__(self, src: str, dst: str, w: int, h: int, fps: float, encoder: str) -> None:
        self.name = encoder
        enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
            "-i", src,
            "-map", "0:v:0", "-map", "1:a:0?",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            *enc, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", "-movflags", "+faststart", dst,
        ]
        self._err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._err)
        self.q: queue.Queue = queue.Queue(maxsize=64)
        self.failed = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            if self.failed:
                continue
            try:
                self.proc.stdin.write(item)
            except OSError:
                self.failed = True

    def write(self, frame: np.ndarray) -> None:
        self.q.put(np.ascontiguousarray(frame))

    def close(self) -> None:
        self.q.put(None)
        self._t.join()
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        rc = self.proc.wait()
        self._err.seek(0)
        err = self._err.read().decode(errors="ignore").strip()
        self._err.close()
        if rc != 0 or self.failed:
            raise RuntimeError(f"ffmpeg ({self.name}) failed: {err or 'unknown error'}")


class _CvWriter:
    name = "cv2-mp4v"

    def __init__(self, dst: str, w: int, h: int, fps: float) -> None:
        self.w = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, frame: np.ndarray) -> None:
        self.w.write(frame)

    def close(self) -> None:
        self.w.release()


def _open_writer(src: str, dst: str, w: int, h: int, fps: float):
    enc = _pick_encoder()
    return _FfmpegWriter(src, dst, w, h, fps, enc) if enc else _CvWriter(dst, w, h, fps)


def _resolve_tracker_cfg(cfg: str) -> str:
    if os.path.isfile(cfg):
        return cfg
    try:
        import ultralytics
        bundled = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", os.path.basename(cfg))
        if os.path.isfile(bundled):
            return cfg
    except Exception:
        pass
    print(f"[video] tracker config '{cfg}' not found - falling back to bytetrack.yaml")
    return "bytetrack.yaml"


def _reset_tracker(model) -> None:
    for t in getattr(getattr(model, "predictor", None), "trackers", None) or []:
        try:
            t.reset()
        except Exception:
            pass


def _extract(res, epoch: int):
    b = res.boxes
    if b is None or b.id is None or len(b) == 0:
        return np.empty(0, np.int64), np.empty((0, 4), np.int32), np.empty(0, np.float32)
    keys  = b.id.int().cpu().numpy().astype(np.int64) + epoch * _EPOCH_STRIDE
    boxes = b.xyxy.cpu().numpy().round().astype(np.int32)
    confs = b.conf.cpu().numpy().astype(np.float32)
    return keys, boxes, confs


def _estimate_gpu_duration(
    input_path: str,
    detector_key: str,
    embedder_key: str,
    blur_threshold: float,
    total_frames: int,
    fps: float,
) -> int:
    """Reserve a ZeroGPU duration scaled to frame count; tune against stats['track_seconds']."""
    if total_frames <= 0:
        return 60
    return int(max(30, min(120, math.ceil(15 + total_frames * 0.1))))


def _track_and_embed_core(
    input_path: str,
    detector: Detector,
    embedder,
    blur_threshold: float,
):
    """Run tracking + batched embedding synchronously with no DB access."""
    using_gpu = str(detector.device) != "cpu" or str(embedder.device) != "cpu"
    _ensure_cuda_if_needed(detector.device)
    _ensure_cuda_if_needed(embedder.device)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    size_cap = float(getattr(getattr(embedder, "config", None), "img_size", SIZE_CAP))
    model = detector.new_tracking_model()
    track_kw = dict(
        persist=True,
        tracker=_resolve_tracker_cfg(TRACKER_CFG),
        verbose=False,
        **detector.infer_kwargs,
    )

    tracks: dict[int, _Track] = {}
    active: dict[int, _Track] = {}
    covis: dict[int, dict[int, int]] = {}
    frame_keys: list[np.ndarray] = []
    frame_boxes: list[np.ndarray] = []

    pending_jobs: list[tuple[int, int, list[np.ndarray]]] = []
    pending_crop_count = 0
    closed_records: list[tuple[int, int, bool, np.ndarray, list[np.ndarray]]] = []
    n_embedded = 0

    def flush_pending() -> None:
        nonlocal pending_crop_count, n_embedded
        if not pending_jobs:
            return
        all_crops: list[np.ndarray] = []
        spans: list[tuple[int, int]] = []
        for _, _, crops in pending_jobs:
            spans.append((len(all_crops), len(crops)))
            all_crops.extend(crops)

        embs = _embed_on_device(embedder, all_crops, max_batch=MAX_EMBED_BATCH)
        n_embedded += len(all_crops)

        for (key, first_frame, crops), (s, n) in zip(pending_jobs, spans):
            is_pure, in_embs, in_crops = _filter_inliers(embs[s:s + n], crops)
            closed_records.append((key, first_frame, is_pure, in_embs, in_crops))

        pending_jobs.clear()
        pending_crop_count = 0

    def enqueue_close(st: _Track) -> None:
        nonlocal pending_crop_count
        job = _take_closed_track(st)
        if job is not None:
            pending_jobs.append(job)
            pending_crop_count += len(job[2])
            if pending_crop_count >= MAX_EMBED_BATCH:
                flush_pending()

    epoch, prev_small, frame_idx = 0, None, 0
    reader = _FrameReader(cap)
    reader.start()
    try:
        while True:
            frame = reader.get()
            if frame is None:
                break

            small = cv2.cvtColor(
                cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            if prev_small is not None and cv2.absdiff(small, prev_small).mean() > SCENE_CUT_THRESHOLD:
                for st in active.values():
                    enqueue_close(st)
                active.clear()
                epoch += 1
                _reset_tracker(model)
            prev_small = small

            res = model.track(frame, **track_kw)[0]
            keys, boxes, confs = _extract(res, epoch)
            frame_keys.append(keys)
            frame_boxes.append(boxes)

            keys_l = keys.tolist()
            unique_keys = list(dict.fromkeys(keys_l))
            if len(unique_keys) > 1:
                for a in unique_keys:
                    cnts = covis.setdefault(a, {})
                    for b in unique_keys:
                        if b != a:
                            cnts[b] = cnts.get(b, 0) + 1

            img_h, img_w = frame.shape[:2]
            for k, (x1, y1, x2, y2), cf in zip(keys_l, boxes.tolist(), confs.tolist()):
                st = tracks.get(k)
                if st is None:
                    st = _Track(k, frame_idx)
                    tracks[k] = st
                st.last = frame_idx
                st.seen += 1
                if st.closed:
                    continue
                active.setdefault(k, st)

                x1, y1 = max(x1, 0), max(y1, 0)
                x2, y2 = min(x2, img_w), min(y2, img_h)
                cw, ch = x2 - x1, y2 - y1
                if min(cw, ch) < MIN_CROP_SIDE or cf < CAND_MIN_CONF:
                    continue
                view = frame[y1:y2, x1:x2]
                sharp = laplacian_variance(view)
                if sharp < blur_threshold:
                    continue
                score = quality_score(cf, sharp, cw, ch, size_cap=size_cap)
                slot = _slot(st.cands, score, frame_idx)
                if slot is None:
                    continue
                cand = _Cand(score, frame_idx, cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
                if slot == len(st.cands):
                    st.cands.append(cand)
                else:
                    st.cands[slot] = cand

            for k, st in list(active.items()):
                full = len(st.cands) >= TOP_CROPS_PER_TRACK and st.seen >= ID_AFTER_FRAMES
                if full or frame_idx - st.last > TRACK_IDLE_FRAMES:
                    enqueue_close(st)
                    del active[k]

            frame_idx += 1

        for st in active.values():
            enqueue_close(st)
        active.clear()
        flush_pending()
    finally:
        reader.stop()
        del model
        if using_gpu and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if frame_idx == 0:
        raise RuntimeError(f"Video contains no decodable frames: {input_path}")

    all_track_keys = list(tracks.keys())
    return all_track_keys, frame_keys, frame_boxes, covis, closed_records, n_embedded


@spaces.GPU(duration=_estimate_gpu_duration)
def _track_and_embed_gpu(
    input_path: str,
    detector_key: str,
    embedder_key: str,
    blur_threshold: float,
    total_frames: int,
    fps: float,
):
    if detector_key not in _DETECTORS:
        raise KeyError(
            f"Detector '{detector_key}' not found in ZeroGPU worker. "
            "Call load_pipeline() / construct Detector at startup before demo.launch()."
        )
    if embedder_key not in _EMBEDDERS:
        raise KeyError(
            f"Embedder '{embedder_key}' not found in ZeroGPU worker. "
            "Call load_pipeline() / construct Embedder at startup before demo.launch()."
        )
    return _track_and_embed_core(
        input_path,
        _DETECTORS[detector_key],
        _EMBEDDERS[embedder_key],
        blur_threshold,
    )


def _identify_tracks_cpu(
    db: PersonDatabase,
    covis: dict[int, dict[int, int]],
    closed_records: list[tuple[int, int, bool, np.ndarray, list[np.ndarray]]],
    report,
) -> tuple[dict[int, tuple[int, str | None]], dict[int, dict]]:
    """Run all LanceDB matching and writes strictly in the main CPU process."""
    key_uid: dict[int, int] = {}
    key_info: dict[int, tuple[int, str | None]] = {}
    uid_info: dict[int, dict] = {}
    total = len(closed_records)

    with db.defer_writes():
        for idx, (key, first_frame, is_pure, in_embs, in_crops) in enumerate(closed_records, start=1):
            neighbours = [
                k for k, cnt in covis.get(key, {}).items() if cnt >= COVIS_MIN_FRAMES
            ]
            exclude = {u for u in (key_uid.get(k) for k in neighbours) if u is not None}

            matched_uid, label, score, per_crop = db.match_track(
                in_embs, REID_SIMILARITY_THRESHOLD, exclude, min_crop_sim=MIN_CROP_SIM
            )
            pils = [Image.fromarray(np.ascontiguousarray(c)) for c in in_crops]

            if matched_uid is None:
                uid, label = db.create_identity(in_embs[0], pils[0]), None
                kept = [in_embs[0]]
                extra = (
                    [
                        i for i in range(1, len(in_embs))
                        if float(in_embs[i] @ in_embs[0]) >= ADD_EMB_MIN_SIM
                    ]
                    if is_pure else []
                )
            else:
                uid = matched_uid
                kept = []
                if is_pure and score is not None and score >= ADD_EMB_MIN_SIM:
                    max_row_sims = db.get_max_sims(uid, in_embs)
                    extra = [
                        i for i in range(len(in_embs))
                        if float(per_crop[i]) >= ADD_EMB_MIN_SIM
                        and float(max_row_sims[i]) < ADD_EMB_MAX_SIM
                    ]
                else:
                    extra = []

            added = 0
            for i in extra:
                if db.get_embedding_count(uid) >= MAX_EMBS_PER_UID:
                    break
                if kept and max(float(in_embs[i] @ k) for k in kept) >= ADD_EMB_MAX_SIM:
                    continue
                db.add_embedding(uid, in_embs[i], pils[i])
                kept.append(in_embs[i])
                added += 1

            if DEBUG_REID:
                sc_s = f"{score:.3f}" if score is not None else "n/a"
                pc_s = f"[{per_crop.min():.3f}..{per_crop.max():.3f}]" if per_crop is not None else "n/a"
                print(
                    f"[reid] key={key} inliers={len(in_embs)} pure={is_pure} "
                    f"matched={matched_uid} -> uid={uid} score={sc_s} per_crop={pc_s} "
                    f"excl={sorted(exclude)} added={added}"
                )

            key_uid[key] = uid
            key_info[key] = (uid, label)
            uid_info.setdefault(uid, {"label": label, "thumbnail": pils[0], "first_frame": first_frame})

            if total > 0:
                report(idx / total, f"Matching track {idx}/{total}")

    return key_info, uid_info


def _draw(frame: np.ndarray, keys: np.ndarray, boxes: np.ndarray, key_info: dict[int, tuple]) -> None:
    for k, (x1, y1, x2, y2) in zip(keys.tolist(), boxes.tolist()):
        uid, label = key_info.get(k, (None, None))
        if uid is None:
            cv2.rectangle(frame, (x1, y1), (x2, y2), _UNLABELED_COLOR, 2)
            continue
        color = get_colour_for_id(uid)
        text = label if label else f"ID:{uid}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(y1, th + 6)
        cv2.rectangle(frame, (x1, top - th - 6), (x1 + tw + 4, top), color, -1)
        cv2.putText(frame, text, (x1 + 2, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)


def _render(input_path, out_path, fps, frame_keys, frame_boxes, key_info, report) -> str:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot reopen video: {input_path}")

    n = len(frame_keys)
    reader = _FrameReader(cap)
    reader.start()
    writer, idx, done = None, 0, False
    try:
        while not done and idx < n:
            chunk: list[np.ndarray] = []
            while len(chunk) < RENDER_CHUNK and idx + len(chunk) < n:
                f = reader.get()
                if f is None:
                    done = True
                    break
                chunk.append(f)
            if not chunk:
                break

            if writer is None:
                h, w = chunk[0].shape[:2]
                writer = _open_writer(input_path, out_path, w, h, fps)

            list(_get_video_pool().map(
                lambda a: _draw(a[0], a[1], a[2], key_info),
                [(f, frame_keys[idx + i], frame_boxes[idx + i]) for i, f in enumerate(chunk)],
            ))
            for f in chunk:
                writer.write(f)

            idx += len(chunk)
            report(idx / n, f"Rendering frame {idx}/{n}")
    finally:
        reader.stop()
        encoder_name = writer.name if writer else "n/a"
        if writer is not None:
            writer.close()
    return encoder_name


def process_video(
    input_path: str,
    detector: Detector,
    embedder_session,
    db: PersonDatabase,
    blur_threshold: float = BLUR_THRESHOLD,
    progress_callback=None,
) -> tuple[str, dict, dict]:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    out_path = _build_output_path(input_path)

    def report(frac: float, msg: str, lo: float = 0.0, hi: float = 1.0) -> None:
        if progress_callback:
            progress_callback(min(lo + (hi - lo) * frac, 0.99), msg)

    use_gpu = str(detector.device) != "cpu" or str(embedder_session.device) != "cpu"

    t0 = time.perf_counter()
    report(0.0, "Tracking and embedding on GPU..." if use_gpu else "Tracking and embedding on CPU...", 0.0, PASS1_SHARE)
    if use_gpu:
        all_track_keys, frame_keys, frame_boxes, covis, closed_records, n_embedded = _track_and_embed_gpu(
            input_path,
            detector._key,
            embedder_session._key,
            blur_threshold,
            total_frames,
            fps,
        )
    else:
        all_track_keys, frame_keys, frame_boxes, covis, closed_records, n_embedded = _track_and_embed_core(
            input_path,
            detector,
            embedder_session,
            blur_threshold,
        )
    t1 = time.perf_counter()

    key_info, uid_info = _identify_tracks_cpu(
        db, covis, closed_records,
        lambda f, m: report(f, m, PASS1_SHARE, PASS2_SHARE),
    )
    t2 = time.perf_counter()

    encoder = _render(
        input_path, out_path, fps, frame_keys, frame_boxes, key_info,
        lambda f, m: report(f, m, PASS2_SHARE, 1.0),
    )
    t3 = time.perf_counter()

    frames = len(frame_keys)
    elapsed = t3 - t0
    stats = {
        "frames":         frames,
        "seconds":        elapsed,
        "fps":            frames / elapsed if elapsed > 0 else 0.0,
        "track_seconds":  t1 - t0,
        "db_seconds":     t2 - t1,
        "render_seconds": t3 - t2,
        "tracks":         len(all_track_keys),
        "tracks_labeled": len(key_info),
        "embedded":       n_embedded,
        "encoder":        encoder,
    }
    if progress_callback:
        progress_callback(1.0, "Done")
    return out_path, uid_info, stats