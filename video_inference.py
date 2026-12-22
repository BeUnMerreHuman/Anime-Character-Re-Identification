"""
Video pipeline (ZeroGPU-friendly two-stage split)
=================================================

    Stage 1  (inside @spaces.GPU — pure GPU, zero DB access, zero background worker threads)
    ┌────────────┐   frames   ┌───────────────────────────────┐  batched crops  ┌──────────────────┐
    │ reader     │──────────▶ │ YOLO + tracker (GPU, ordered) │───────────────▶ │ DINOv3 PyTorch   │
    │ (decode)   │            │ + per-TID crop scoring        │  on flush       │ (AMP + batched)  │
    └────────────┘            └───────────────────────────────┘                 └──────────────────┘
                                         │                                              │
                                         ▼ per-frame (TID, box) + covis                 ▼ embs + thumbs + ckpt thr

    Stage 2  (main Gradio process, CPU — keeps PersonDatabase RAM state in sync & saves GPU quota)
    consensus medoid filter → centroid matching (with covis exclusions) → DB writes →
    reader thread → parallel box drawing → ffmpeg (libx264 / nvenc) writer thread
"""
from __future__ import annotations

import math
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from database import PersonDatabase, _shrink, b64_to_img, img_to_b64
from model import (
    DET_CONF,
    DET_IOU,
    GPUProfile,
    YoloDetector,
    detect_gpu_profile,
    get_embedder_session,
    run_embedder_batch,
)

# ----------------------------- tunables ------------------------------------ #
# tracker
TRACKER_CFG               = "tracktrack.yaml"   # falls back to bytetrack.yaml if the file can't be found
SCENE_CUT_THRESHOLD       = 32.0                # mean abs diff of 64x64 gray frames -> tracker reset

# crop selection (per tracker ID)
TOP_CROPS_PER_TRACK       = 4       # crops sent to DINOv3 per TID (3-4 recommended)
MIN_FRAME_GAP             = 8       # selected crops of one TID must be >= this many frames apart
CAND_MIN_CONF             = 0.60    # detector confidence gate for a crop to be considered
BLUR_THRESHOLD            = 50.0    # Laplacian-variance gate (UI slider overrides)
BLUR_EVAL_SIZE            = 128
MIN_CROP_SIDE             = 40      # px, shorter side of the crop
SHARP_CAP                 = 400.0   # Laplacian variance at which the sharpness score saturates
SIZE_CAP                  = 384.0   # sqrt(w*h) at which size score saturates (= best_model_head.pt input size)
W_CONF, W_SHARP, W_SIZE   = 0.45, 0.30, 0.25

# when a TID is sent to DINOv3
ID_AFTER_FRAMES           = 60      # visible this long + full crop set -> close early
TRACK_IDLE_FRAMES         = 60      # unseen this long -> close

# identity matching & gallery admission (env-overridable; recalibrated from ckpt["threshold"] when unset)
_ENV_REID_SET    = "VIDEO_REID_THRESHOLD" in os.environ
_ENV_CROP_SET    = "VIDEO_MIN_CROP_SIM" in os.environ
_ENV_INTRA_SET   = "VIDEO_INTRA_TRACK_MIN_SIM" in os.environ
_ENV_ADD_MIN_SET = "VIDEO_ADD_EMB_MIN_SIM" in os.environ
_ENV_ADD_MAX_SET = "VIDEO_ADD_EMB_MAX_SIM" in os.environ

REID_SIMILARITY_THRESHOLD = float(os.environ.get("VIDEO_REID_THRESHOLD", "0.57"))
MIN_CROP_SIM              = float(os.environ.get("VIDEO_MIN_CROP_SIM", "0.47"))
INTRA_TRACK_MIN_SIM       = float(os.environ.get("VIDEO_INTRA_TRACK_MIN_SIM", "0.52"))
ADD_EMB_MIN_SIM           = float(os.environ.get("VIDEO_ADD_EMB_MIN_SIM", "0.61"))
ADD_EMB_MAX_SIM           = float(os.environ.get("VIDEO_ADD_EMB_MAX_SIM", "0.93"))
COVIS_MIN_FRAMES          = 5       # ignore transient <5-frame co-visibility glitches
MAX_EMBS_PER_UID          = 64
MAX_EMBED_BATCH           = 64      # fallback if no GPUProfile is supplied
MAX_JOBS_PER_PASS         = 16      # fallback if no GPUProfile is supplied
DEBUG_REID                = False   # set True to print per-track scores for threshold calibration

# rendering
RENDER_CHUNK              = 16      # frames drawn in parallel per chunk
PASS1_SHARE               = 0.70    # share of the progress bar reserved for Stage 1

_EPOCH_STRIDE = 1_000_000           # key = epoch * stride + tracker id  (epoch bumps on every scene cut)

_PALETTE = [
    (231,  76,  60), ( 46, 204, 113), ( 52, 152, 219), (241, 196,  15),
    (155,  89, 182), (230, 126,  34), (236,  64, 122), ( 39, 174,  96),
    (142,  68, 173), ( 22, 160, 133), (243, 156,  18), (192,  57,  43),
    (  0, 188, 212), (103,  58, 183), (255, 112,  67), ( 96, 125, 139),
]
_UNLABELED_COLOR = (170, 170, 170)

# Fork-safe thread pool for Pass 2 drawing
_VIDEO_POOL: ThreadPoolExecutor | None = None
_VIDEO_POOL_PID: int | None = None
_VIDEO_POOL_LOCK = threading.Lock()


def _reset_video_pool() -> None:
    global _VIDEO_POOL, _VIDEO_POOL_PID, _VIDEO_POOL_LOCK
    _VIDEO_POOL = None
    _VIDEO_POOL_PID = None
    _VIDEO_POOL_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_video_pool)


def _get_video_pool() -> ThreadPoolExecutor:
    global _VIDEO_POOL, _VIDEO_POOL_PID
    pid = os.getpid()
    if _VIDEO_POOL is None or _VIDEO_POOL_PID != pid:
        with _VIDEO_POOL_LOCK:
            if _VIDEO_POOL is None or _VIDEO_POOL_PID != pid:
                _VIDEO_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
                _VIDEO_POOL_PID = pid
    return _VIDEO_POOL


def resolve_video_thresholds(embedder_threshold: float | None = None) -> dict[str, float]:
    """Derive video Re-ID thresholds from checkpoint val threshold unless pinned by env vars."""
    reid_thr = REID_SIMILARITY_THRESHOLD
    min_crop = MIN_CROP_SIM
    intra_thr = INTRA_TRACK_MIN_SIM
    add_min = ADD_EMB_MIN_SIM
    add_max = ADD_EMB_MAX_SIM

    if embedder_threshold is not None and np.isfinite(embedder_threshold):
        t = float(embedder_threshold)
        if not _ENV_REID_SET:
            reid_thr = float(np.clip(t + 0.05, t, 0.92))
        if not _ENV_CROP_SET:
            min_crop = float(np.clip(t - 0.05, 0.0, reid_thr))
        if not _ENV_INTRA_SET:
            intra_thr = float(np.clip(t, 0.0, 0.95))
        if not _ENV_ADD_MIN_SET:
            add_min = float(np.clip(reid_thr + 0.04, reid_thr + 1e-3, 0.95))
        if not _ENV_ADD_MAX_SET:
            add_max = max(add_min + 0.01, ADD_EMB_MAX_SIM)

    return {
        "reid_thr":  round(reid_thr, 4),
        "min_crop":  round(min_crop, 4),
        "intra_thr": round(intra_thr, 4),
        "add_min":   round(add_min, 4),
        "add_max":   round(min(0.96, add_max), 4),
    }


def get_colour_for_id(uid: int) -> tuple[int, int, int]:
    return _PALETTE[(uid - 1) % len(_PALETTE)]


def _build_output_path(input_path: str) -> str:
    base, _ = os.path.splitext(input_path)
    return f"{base}_output.mp4"


def estimate_gpu_seconds(input_path: str) -> float:
    """Conservative Stage-1 GPU time estimate for @spaces.GPU(duration=...)."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return 60.0
    try:
        frames = max(0.0, float(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        cap.release()
    return 25.0 + (frames / 15.0)


# --------------------------------------------------------------------------- #
#  Crop quality
# --------------------------------------------------------------------------- #
def laplacian_variance(bgr_crop: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (BLUR_EVAL_SIZE, BLUR_EVAL_SIZE), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def quality_score(conf: float, sharp: float, w: int, h: int, size_cap: float = SIZE_CAP) -> float:
    """Detector confidence + ROI sharpness + capped sqrt(area), each normalised to [0, 1]."""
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
    """Everything tracked on GPU for one tracker ID."""
    __slots__ = ("key", "first", "last", "seen", "cands", "closed")

    def __init__(self, key: int, first: int) -> None:
        self.key, self.first, self.last, self.seen = key, first, first, 0
        self.cands: list[_Cand] = []
        self.closed = False


def _slot(cands: list[_Cand], score: float, frame: int) -> int | None:
    """Where a new candidate would go in the top-K list (None = reject)."""
    for i, o in enumerate(cands):
        if abs(o.frame - frame) < MIN_FRAME_GAP:
            return i if score > o.score else None
    if len(cands) < TOP_CROPS_PER_TRACK:
        return len(cands)
    worst = min(range(len(cands)), key=lambda i: cands[i].score)
    return worst if score > cands[worst].score else None


# --------------------------------------------------------------------------- #
#  Threaded frame reader + (NVENC / libx264) ffmpeg writer
# --------------------------------------------------------------------------- #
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
    if shutil.which("ffmpeg") is None:
        return None
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
             "-i", "color=c=black:s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, timeout=20,
        )
        if r.returncode == 0:
            return "h264_nvenc"
    except Exception:
        pass
    return "libx264"


class _FfmpegWriter:
    def __init__(self, src: str, dst: str, w: int, h: int, fps: float, encoder: str) -> None:
        self.name = encoder
        enc = (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-b:v", "0"]
               if encoder == "h264_nvenc"
               else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"])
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


# --------------------------------------------------------------------------- #
#  Tracker helpers
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
#  Stage 1 (ZeroGPU): YOLO + tracker -> batched DINOv3 embeddings + small thumbs
# --------------------------------------------------------------------------- #
def track_and_embed_video(
    input_path: str,
    detector: YoloDetector,
    embedder_session,
    blur_threshold: float = BLUR_THRESHOLD,
    profile: GPUProfile | None = None,
) -> dict:
    """
    Runs entirely on the GPU worker with NO database access and NO background identity thread.
    Returns a pickle-safe dict payload consumed by `identify_and_render_video()`.
    """
    t0 = time.perf_counter()

    if profile is None:
        profile = detect_gpu_profile()

    embed_batch = profile.embed_batch if profile else MAX_EMBED_BATCH
    jobs_per_pass = profile.jobs_per_pass if profile else MAX_JOBS_PER_PASS
    size_cap = float(getattr(embedder_session, "img_size", None) or SIZE_CAP)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    model = detector.new_tracking_model()
    track_kw = dict(
        persist=True,
        tracker=_resolve_tracker_cfg(TRACKER_CFG),
        conf=DET_CONF,
        iou=DET_IOU,
        verbose=False,
        imgsz=detector.imgsz,
        device=profile.device,
        half=profile.yolo_half,
    )

    tracks: dict[int, _Track] = {}
    active: dict[int, _Track] = {}
    covis: dict[int, dict[int, int]] = {}
    frame_keys: list[np.ndarray] = []
    frame_boxes: list[np.ndarray] = []
    track_results: list[dict] = []

    pending: list[tuple[_Track, list[np.ndarray]]] = []
    pending_crops = 0
    n_embedded = 0

    def _queue_track(st: _Track) -> None:
        nonlocal pending_crops
        if not st.cands:
            return
        st.closed = True
        crops = [c.crop for c in sorted(st.cands, key=lambda c: -c.score)]
        st.cands = []
        pending.append((st, crops))
        pending_crops += len(crops)

    def _flush_pending() -> None:
        nonlocal pending_crops, n_embedded
        if not pending:
            return
        all_crops: list[np.ndarray] = []
        spans: list[tuple[int, int]] = []
        for _, crops in pending:
            spans.append((len(all_crops), len(crops)))
            all_crops.extend(crops)

        embs = run_embedder_batch(embedder_session, all_crops, max_batch=embed_batch)
        n_embedded += len(all_crops)

        for (st, crops), (s, n) in zip(pending, spans):
            thumbs_b64 = [
                img_to_b64(_shrink(Image.fromarray(np.ascontiguousarray(c))))
                for c in crops
            ]
            track_results.append({
                "key":        int(st.key),
                "first":      int(st.first),
                "last":       int(st.last),
                "embs":       np.ascontiguousarray(embs[s:s + n], dtype=np.float32),
                "thumbs_b64": thumbs_b64,
            })
        pending.clear()
        pending_crops = 0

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
                    _queue_track(st)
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
                    _queue_track(st)
                    del active[k]

            if pending_crops >= embed_batch or len(pending) >= jobs_per_pass:
                _flush_pending()

            frame_idx += 1
            if frame_idx % 60 == 0 and total_frames > 0:
                print(f"[video] tracked {frame_idx}/{total_frames} frames")

        for st in active.values():
            _queue_track(st)
        active.clear()
        _flush_pending()
    finally:
        reader.stop()

    if frame_idx == 0:
        raise RuntimeError(f"Video contains no decodable frames: {input_path}")

    track_seconds = time.perf_counter() - t0
    return {
        "fps":                float(fps),
        "frames":             frame_idx,
        "frame_keys":         frame_keys,
        "frame_boxes":        frame_boxes,
        "covis":              covis,
        "track_results":      track_results,
        "all_track_count":    len(tracks),
        "n_embedded":         n_embedded,
        "track_seconds":      track_seconds,
        "gpu_info":           profile.summary(),
        "embedder_provider":  embedder_session.get_providers()[0],
        "embedder_threshold": getattr(embedder_session, "threshold", None),
        "embedder_dim":       getattr(embedder_session, "emb_dim", None),
        "embedder_img_size":  getattr(embedder_session, "img_size", None),
        "embedder_model_id":  getattr(embedder_session, "model_id", None),
        "embed_batch":        embed_batch,
    }


# --------------------------------------------------------------------------- #
#  Stage 2 (main process, CPU): identity matching + DB writes + rendering
# --------------------------------------------------------------------------- #
def _match_and_enroll_tracks(
    track_results: list[dict],
    covis: dict[int, dict[int, int]],
    db: PersonDatabase,
    thr: dict[str, float],
) -> tuple[dict[int, tuple[int, str | None]], dict[int, dict]]:
    reid_thr  = thr["reid_thr"]
    min_crop  = thr["min_crop"]
    intra_thr = thr["intra_thr"]
    add_min   = thr["add_min"]
    add_max   = thr["add_max"]

    key_info: dict[int, tuple[int, str | None]] = {}
    uid_info: dict[int, dict] = {}
    assigned_uid: dict[int, int] = {}

    with db.defer_writes():
        for rec in track_results:
            key = int(rec["key"])
            embs = np.atleast_2d(np.asarray(rec["embs"], dtype=np.float32))
            embs = embs / np.maximum(np.linalg.norm(embs, axis=-1, keepdims=True), 1e-12)
            thumbs_b64 = rec["thumbs_b64"]

            S = embs @ embs.T
            medoid = int(np.argmax((S >= intra_thr).sum(axis=1)))
            inliers = sorted(i for i in range(len(embs)) if float(S[medoid, i]) >= intra_thr)
            if not inliers:
                inliers = [medoid]
            is_pure = (len(inliers) == len(embs))
            in_embs = embs[inliers]
            pils = [b64_to_img(thumbs_b64[i]) for i in inliers]

            neighbours = [
                k for k, cnt in covis.get(key, {}).items() if cnt >= COVIS_MIN_FRAMES
            ]
            exclude = {assigned_uid[k] for k in neighbours if k in assigned_uid}

            matched_uid, label, score, per_crop = db.match_track(
                in_embs, reid_thr, exclude, min_crop_sim=min_crop
            )

            if matched_uid is None:
                uid, label = db.create_identity(in_embs[0], pils[0]), None
                kept = [in_embs[0]]
                extra = (
                    [
                        i for i in range(1, len(in_embs))
                        if float(in_embs[i] @ in_embs[0]) >= add_min
                    ]
                    if is_pure else []
                )
            else:
                uid = matched_uid
                kept = []
                if is_pure and score is not None and score >= add_min:
                    max_row_sims = db.get_max_sims(uid, in_embs)
                    extra = [
                        i for i in range(len(in_embs))
                        if float(per_crop[i]) >= add_min
                        and float(max_row_sims[i]) < add_max
                    ]
                else:
                    extra = []

            added = 0
            for i in extra:
                if db.get_embedding_count(uid) >= MAX_EMBS_PER_UID:
                    break
                if kept and max(float(in_embs[i] @ k) for k in kept) >= add_max:
                    continue
                db.add_embedding(uid, in_embs[i], pils[i])
                kept.append(in_embs[i])
                added += 1

            if DEBUG_REID:
                sc_s = f"{score:.3f}" if score is not None else "n/a"
                pc_s = f"[{per_crop.min():.3f}..{per_crop.max():.3f}]" if per_crop is not None else "n/a"
                print(
                    f"[reid] key={key} inliers={len(inliers)}/{len(embs)} pure={is_pure} "
                    f"matched={matched_uid} -> uid={uid} score={sc_s} per_crop={pc_s} "
                    f"thr={reid_thr:.3f}/{min_crop:.3f} excl={sorted(exclude)} added={added}"
                )

            assigned_uid[key] = uid
            key_info[key] = (uid, label)
            uid_info.setdefault(
                uid, {"label": label, "thumbnail": pils[0], "first_frame": rec["first"]}
            )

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
    pool = _get_video_pool()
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

            list(pool.map(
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


def identify_and_render_video(
    input_path: str,
    gpu_payload: dict,
    db: PersonDatabase,
    progress_callback=None,
) -> tuple[str, dict, dict]:
    """Runs safely in the main Gradio process: updates `db` RAM+disk and encodes the output video."""
    t_stage2 = time.perf_counter()
    out_path = _build_output_path(input_path)

    embedder_threshold = gpu_payload.get("embedder_threshold")
    if hasattr(db, "apply_model_threshold"):
        db.apply_model_threshold(embedder_threshold)
    thr = resolve_video_thresholds(embedder_threshold)

    def report(frac: float, msg: str, lo: float = PASS1_SHARE, hi: float = 1.0) -> None:
        if progress_callback:
            progress_callback(min(lo + (hi - lo) * frac, 0.99), msg)

    report(0.0, "Matching identities against database…")
    key_info, uid_info = _match_and_enroll_tracks(
        gpu_payload["track_results"], gpu_payload["covis"], db, thr
    )

    encoder = _render(
        input_path,
        out_path,
        gpu_payload["fps"],
        gpu_payload["frame_keys"],
        gpu_payload["frame_boxes"],
        key_info,
        lambda f, m: report(f, m, PASS1_SHARE, 1.0),
    )

    render_seconds = time.perf_counter() - t_stage2
    track_seconds = float(gpu_payload["track_seconds"])
    frames = int(gpu_payload["frames"])
    elapsed = track_seconds + render_seconds

    stats = {
        "frames":             frames,
        "seconds":            elapsed,
        "fps":                frames / elapsed if elapsed > 0 else 0.0,
        "track_seconds":      track_seconds,
        "render_seconds":     render_seconds,
        "tracks":             int(gpu_payload["all_track_count"]),
        "tracks_labeled":     len(key_info),
        "embedded":           int(gpu_payload["n_embedded"]),
        "encoder":            encoder,
        "gpu":                gpu_payload["gpu_info"],
        "embedder":           gpu_payload["embedder_provider"],
        "embedder_dim":       gpu_payload.get("embedder_dim"),
        "embedder_threshold": thr["reid_thr"],
        "embed_batch":        int(gpu_payload["embed_batch"]),
    }
    if progress_callback:
        progress_callback(1.0, "Done")
    return out_path, uid_info, stats


# --------------------------------------------------------------------------- #
#  Backwards-compatible single entry point (non-ZeroGPU / CLI usage)
# --------------------------------------------------------------------------- #
def process_video(
    input_path: str,
    detector: YoloDetector,
    embedder_session,
    db: PersonDatabase,
    blur_threshold: float = BLUR_THRESHOLD,
    progress_callback=None,
) -> tuple[str, dict, dict]:
    profile = detect_gpu_profile()
    if isinstance(embedder_session, str):
        embedder_session = get_embedder_session(embedder_session, profile)
    if progress_callback:
        progress_callback(0.02, "Tracking & embedding…")
    payload = track_and_embed_video(
        input_path, detector, embedder_session, blur_threshold=blur_threshold, profile=profile
    )
    return identify_and_render_video(input_path, payload, db, progress_callback=progress_callback)