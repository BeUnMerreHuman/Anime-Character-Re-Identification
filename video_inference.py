"""
Video pipeline (ZeroGPU-friendly two-stage split)
=================================================

    Stage 1  (inside @spaces.GPU — pure GPU, zero DB access, zero background worker threads)
    ┌────────────┐   frames   ┌───────────────────────────────┐  batched crops  ┌──────────────────┐
    │ reader     │──────────▶ │ YOLO + tracker (GPU, ordered) │───────────────▶ │ Embedder PyTorch │
    │ (decode)   │            │ + per-TID crop scoring        │  on flush       │ (AMP + batched)  │
    └────────────┘            └───────────────────────────────┘                 └──────────────────┘
                                         │                                              │
                                         ▼ per-frame (TID, box) + covis                 ▼ embs + thumbs

    Stage 2  (main Gradio process, CPU — keeps PersonDatabase RAM state in sync & saves GPU quota)
    consensus medoid filter → global best-first top-k matching vs frozen DB (with covis + margin)
    → complete-linkage clustering of unmatched tracks → deferred DB writes → parallel render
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
    run_embedder_batch,
)

# ----------------------------- tunables ------------------------------------ #
# tracker
TRACKER_CFG                  = "tracktrack.yaml"   # falls back to bytetrack.yaml if missing
SCENE_CUT_THRESHOLD          = 32.0                # mean abs diff of 64x64 gray frames -> reset

# crop selection (per tracker ID)
TOP_CROPS_PER_TRACK          = 4       # crops sent to the embedder per TID (3-4 recommended)
MIN_FRAME_GAP                = 8       # selected crops of one TID must be >= this many frames apart
CAND_MIN_CONF                = 0.60    # detector confidence gate for a crop to be considered
BLUR_THRESHOLD               = 50.0    # Laplacian-variance gate (UI slider overrides)
BLUR_EVAL_SIZE               = 128
MIN_CROP_SIDE                = 40      # px, shorter side of the crop
SHARP_CAP                    = 400.0   # Laplacian variance at which sharpness score saturates
SIZE_CAP                     = 384.0   # sqrt(w*h) at which size score saturates
W_CONF, W_SHARP, W_SIZE      = 0.45, 0.30, 0.25

# when a TID is sent to the embedder
ID_AFTER_FRAMES              = 60      # visible this long + full crop set -> close early
TRACK_IDLE_FRAMES            = 60      # unseen this long -> close

# Identity matching & gallery admission thresholds (conservative low-FAR starting
# points for Be-Un-Merre-Human/Anime-Character-Embedder ft head 512d EMA;
# tune with DEBUG_REID=True on a same-show clip):
REID_SIMILARITY_THRESHOLD    = 0.400   # median crop-to-top-k gallery match gate
CLUSTER_SIMILARITY_THRESHOLD = 0.420   # complete-linkage gate for merging unmatched tracks
MIN_CROP_SIM                 = 0.250   # per-crop floor vs top-k gallery / cross-track pairs
MATCH_MARGIN                 = 0.060   # required gap between best and runner-up DB UID
TOP_K_PER_UID                = 3       # top-k gallery crops averaged per query crop
INTRA_TRACK_MIN_SIM          = 0.340   # intra-track medoid consensus gate (rejects ID switches)
AUTO_ENROLL                  = False   # keep False while calibrating; never mutates existing UIDs
MIN_PURE_INLIERS             = 3       # minimum inlier crops required before auto-enrolling
ADD_EMB_MIN_SIM              = 0.500   # min sim for adding extra crops (new seed or auto-enroll)
ADD_EMB_MAX_SIM              = 0.900   # skip near-duplicate crops already in UID
COVIS_MIN_FRAMES             = 5       # ignore transient <5-frame co-visibility glitches
MAX_EMBS_PER_UID             = 64
MAX_EMBED_BATCH              = 64      # fallback if no GPUProfile is supplied
MAX_JOBS_PER_PASS            = 16      # fallback if no GPUProfile is supplied
DEBUG_REID                   = False   # set True to print per-track scores, margins & decisions

# rendering
RENDER_CHUNK                 = 16      # frames drawn in parallel per chunk
PASS1_SHARE                  = 0.70    # share of the progress bar reserved for Stage 1

_EPOCH_STRIDE = 1_000_000              # key = epoch * stride + tracker id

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
#  Stage 1 (ZeroGPU): YOLO + tracker -> batched embeddings + small thumbs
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
        "fps":               float(fps),
        "frames":            frame_idx,
        "frame_keys":        frame_keys,
        "frame_boxes":       frame_boxes,
        "covis":             covis,
        "track_results":     track_results,
        "all_track_count":   len(tracks),
        "n_embedded":        n_embedded,
        "track_seconds":     track_seconds,
        "gpu_info":          profile.summary(),
        "embedder_runtime":  embedder_session.runtime,
        "embedder_dim":      getattr(embedder_session, "emb_dim", None),
        "embedder_img_size": getattr(embedder_session, "img_size", None),
        "embedder_model_id": getattr(embedder_session, "model_id", None),
        "embed_batch":       embed_batch,
    }


# --------------------------------------------------------------------------- #
#  Stage 2 (main process, CPU): frozen global matching + complete-linkage
# --------------------------------------------------------------------------- #
def _build_symmetric_covis(covis: dict[int, dict[int, int]]) -> dict[int, set[int]]:
    neighbors: dict[int, set[int]] = {}
    for a, cnts in covis.items():
        ia = int(a)
        for b, cnt in cnts.items():
            if cnt >= COVIS_MIN_FRAMES:
                ib = int(b)
                neighbors.setdefault(ia, set()).add(ib)
                neighbors.setdefault(ib, set()).add(ia)
    return neighbors


def _prepare_track_items(track_results: list[dict]) -> list[dict]:
    items: list[dict] = []
    for rec in track_results:
        embs = np.atleast_2d(np.asarray(rec["embs"], dtype=np.float32))
        if len(embs) == 0:
            continue
        embs = embs / np.maximum(np.linalg.norm(embs, axis=-1, keepdims=True), 1e-12)
        thumbs_b64 = rec["thumbs_b64"]

        S = embs @ embs.T
        medoid = int(np.argmax((S >= INTRA_TRACK_MIN_SIM).sum(axis=1)))
        inliers = sorted(i for i in range(len(embs)) if float(S[medoid, i]) >= INTRA_TRACK_MIN_SIM)
        if not inliers:
            inliers = [medoid]

        items.append({
            "key":       int(rec["key"]),
            "first":     int(rec["first"]),
            "last":      int(rec["last"]),
            "n_raw":     len(embs),
            "n_inliers": len(inliers),
            "is_pure":   len(inliers) == len(embs),
            "in_embs":   embs[inliers],
            "pils":      [b64_to_img(thumbs_b64[i]) for i in inliers],
        })
    return items


def _match_and_enroll_tracks(
    track_results: list[dict],
    covis: dict[int, dict[int, int]],
    db: PersonDatabase,
) -> tuple[dict[int, tuple[int, str | None]], dict[int, dict]]:
    items = _prepare_track_items(track_results)
    if not items:
        return {}, {}

    n_tracks = len(items)
    key_to_idx = {it["key"]: i for i, it in enumerate(items)}
    covis_neighbors = _build_symmetric_covis(covis)

    # Snapshot all track-to-DB scores against the frozen existing gallery BEFORE any writes
    db_scores = [db.score_track(it["in_embs"], top_k_per_uid=TOP_K_PER_UID) for it in items]
    excluded_uids: list[set[int]] = [set() for _ in range(n_tracks)]

    def _evaluate_candidate(item_idx: int) -> dict | None:
        uid_vals, scores, per_crop = db_scores[item_idx]
        if len(uid_vals) == 0:
            return None
        excl = excluded_uids[item_idx]
        if excl:
            valid = np.flatnonzero(~np.isin(uid_vals, list(excl)))
            if valid.size == 0:
                return None
        else:
            valid = np.arange(len(uid_vals))

        order = np.argsort(-scores[valid])
        j_best = int(valid[order[0]])
        best_uid = int(uid_vals[j_best])
        best_score = float(scores[j_best])
        second_uid = int(uid_vals[valid[order[1]]]) if order.size > 1 else None
        second_score = float(scores[valid[order[1]]]) if order.size > 1 else None
        margin = (best_score - second_score) if second_score is not None else None
        crop_sims = per_crop[:, j_best]
        min_crop = float(crop_sims.min())

        if best_score < REID_SIMILARITY_THRESHOLD:
            reason = "below_thr"
        elif min_crop < MIN_CROP_SIM:
            reason = "low_crop_sim"
        elif margin is not None and margin < MATCH_MARGIN:
            reason = "low_margin"
        else:
            reason = "ok"

        return {
            "item_idx":     item_idx,
            "uid":          best_uid,
            "score":        best_score,
            "second_uid":   second_uid,
            "second_score": second_score,
            "margin":       margin,
            "crop_sims":    crop_sims,
            "min_crop":     min_crop,
            "reason":       reason,
        }

    # Phase 1: global best-first assignment against the frozen DB
    candidates: dict[int, dict | None] = {i: _evaluate_candidate(i) for i in range(n_tracks)}
    phase1_log: dict[int, dict | None] = dict(candidates)
    assigned_idx: dict[int, int] = {}
    phase1_match: dict[int, dict] = {}

    while True:
        eligible = [
            c for i, c in candidates.items()
            if i not in assigned_idx and c is not None and c["reason"] == "ok"
        ]
        if not eligible:
            break
        win = max(eligible, key=lambda c: (c["score"], -c["item_idx"]))
        i_win = win["item_idx"]
        u_win = win["uid"]
        assigned_idx[i_win] = u_win
        phase1_match[i_win] = win
        phase1_log[i_win] = win

        k_win = items[i_win]["key"]
        for nb_key in covis_neighbors.get(k_win, ()):
            nb_idx = key_to_idx.get(nb_key)
            if nb_idx is not None and nb_idx not in assigned_idx:
                excluded_uids[nb_idx].add(u_win)
                cand = _evaluate_candidate(nb_idx)
                candidates[nb_idx] = cand
                phase1_log[nb_idx] = cand

    # Phase 2: complete-linkage clustering over unmatched tracks only (prevents chaining)
    unmatched = [i for i in range(n_tracks) if i not in assigned_idx]
    m = len(unmatched)
    clusters: list[list[int]] = [[a] for a in range(m)]

    if m >= 2:
        link = np.full((m, m), -np.inf, dtype=np.float32)
        for a in range(m):
            ia = unmatched[a]
            ka = items[ia]["key"]
            ea = items[ia]["in_embs"]
            nb_a = covis_neighbors.get(ka, set())
            for b in range(a + 1, m):
                ib = unmatched[b]
                kb = items[ib]["key"]
                if kb in nb_a:
                    continue
                S_ab = ea @ items[ib]["in_embs"].T
                med_ab = float(np.median(S_ab))
                min_ab = float(S_ab.min())
                if med_ab >= CLUSTER_SIMILARITY_THRESHOLD and min_ab >= MIN_CROP_SIM:
                    link[a, b] = med_ab
                    link[b, a] = med_ab

        alive = [True] * m
        cluster_link = link.copy()
        np.fill_diagonal(cluster_link, -np.inf)

        while True:
            flat_idx = int(np.argmax(cluster_link))
            best_val = float(cluster_link.flat[flat_idx])
            if not np.isfinite(best_val):
                break
            ci, cj = divmod(flat_idx, m)
            if ci == cj or not alive[ci] or not alive[cj]:
                break
            if ci > cj:
                ci, cj = cj, ci
            clusters[ci].extend(clusters[cj])
            clusters[cj] = []
            alive[cj] = False
            for ck in range(m):
                if ck == ci or not alive[ck]:
                    continue
                new_val = min(float(cluster_link[ci, ck]), float(cluster_link[cj, ck]))
                cluster_link[ci, ck] = new_val
                cluster_link[ck, ci] = new_val
            cluster_link[cj, :] = -np.inf
            cluster_link[:, cj] = -np.inf

    key_info: dict[int, tuple[int, str | None]] = {}
    uid_info: dict[int, dict] = {}

    def _record_uid_info(uid: int, label: str | None, thumb: Image.Image, first_frame: int) -> None:
        info = uid_info.get(uid)
        if info is None:
            uid_info[uid] = {"label": label, "thumbnail": thumb, "first_frame": first_frame}
        elif first_frame < info["first_frame"]:
            info["first_frame"] = first_frame

    # Apply all DB writes strictly after matching and clustering finish
    with db.defer_writes():
        # Commit Phase 1 matches (existing UIDs are untouched unless AUTO_ENROLL is True)
        for i in sorted(assigned_idx.keys()):
            it = items[i]
            win = phase1_match[i]
            uid = assigned_idx[i]
            label = db.get_label(uid)
            added = 0

            if (
                AUTO_ENROLL
                and it["is_pure"]
                and it["n_inliers"] >= MIN_PURE_INLIERS
                and win["score"] >= ADD_EMB_MIN_SIM
            ):
                max_row_sims = db.get_max_sims(uid, it["in_embs"])
                kept: list[np.ndarray] = []
                for j in range(it["n_inliers"]):
                    if db.get_embedding_count(uid) >= MAX_EMBS_PER_UID:
                        break
                    if float(win["crop_sims"][j]) < ADD_EMB_MIN_SIM:
                        continue
                    if float(max_row_sims[j]) >= ADD_EMB_MAX_SIM:
                        continue
                    if kept and max(float(it["in_embs"][j] @ k) for k in kept) >= ADD_EMB_MAX_SIM:
                        continue
                    db.add_embedding(uid, it["in_embs"][j], it["pils"][j])
                    kept.append(it["in_embs"][j])
                    added += 1

            key_info[it["key"]] = (uid, label)
            _record_uid_info(uid, label, it["pils"][0], it["first"])

            if DEBUG_REID:
                pc = win["crop_sims"]
                m_s = f"{win['margin']:.3f}" if win["margin"] is not None else "n/a"
                print(
                    f"[reid:p1] key={it['key']} inliers={it['n_inliers']}/{it['n_raw']} "
                    f"pure={it['is_pure']} -> uid={uid} score={win['score']:.3f} margin={m_s} "
                    f"per_crop=[{pc.min():.3f}..{pc.max():.3f}] "
                    f"excl={sorted(excluded_uids[i])} added={added}"
                )

        # Create one new UID per unmatched complete-linkage cluster
        for grp in clusters:
            if not grp:
                continue
            members = [unmatched[a] for a in grp]
            seed_idx = max(
                members,
                key=lambda i: (int(items[i]["is_pure"]), items[i]["n_inliers"], -items[i]["first"]),
            )
            seed = items[seed_idx]
            seed_emb = seed["in_embs"][0]
            uid = db.create_identity(seed_emb, seed["pils"][0])
            kept = [seed_emb]
            added = 0

            # Optionally store additional high-agreement crops from the same pure seed track
            if seed["is_pure"]:
                for j in range(1, seed["n_inliers"]):
                    if db.get_embedding_count(uid) >= MAX_EMBS_PER_UID:
                        break
                    emb_j = seed["in_embs"][j]
                    if float(emb_j @ seed_emb) < ADD_EMB_MIN_SIM:
                        continue
                    if max(float(emb_j @ k) for k in kept) >= ADD_EMB_MAX_SIM:
                        continue
                    db.add_embedding(uid, emb_j, seed["pils"][j])
                    kept.append(emb_j)
                    added += 1

            # Enroll secondary cluster tracks only when AUTO_ENROLL is explicitly enabled
            if AUTO_ENROLL:
                for mi in members:
                    if mi == seed_idx:
                        continue
                    it = items[mi]
                    if not it["is_pure"] or it["n_inliers"] < MIN_PURE_INLIERS:
                        continue
                    for j in range(it["n_inliers"]):
                        if db.get_embedding_count(uid) >= MAX_EMBS_PER_UID:
                            break
                        emb_j = it["in_embs"][j]
                        if float(emb_j @ seed_emb) < ADD_EMB_MIN_SIM:
                            continue
                        if max(float(emb_j @ k) for k in kept) >= ADD_EMB_MAX_SIM:
                            continue
                        db.add_embedding(uid, emb_j, it["pils"][j])
                        kept.append(emb_j)
                        added += 1

            for mi in members:
                it = items[mi]
                key_info[it["key"]] = (uid, None)
                _record_uid_info(uid, None, seed["pils"][0], it["first"])

            if DEBUG_REID:
                member_keys = [items[mi]["key"] for mi in members]
                cand = phase1_log.get(seed_idx)
                if cand is None:
                    p1_s = "no_db_candidates"
                else:
                    m_s = f"{cand['margin']:.3f}" if cand["margin"] is not None else "n/a"
                    p1_s = (
                        f"best_uid={cand['uid']} score={cand['score']:.3f} "
                        f"margin={m_s} min_crop={cand['min_crop']:.3f} reason={cand['reason']}"
                    )
                print(
                    f"[reid:p2] cluster={member_keys} seed={seed['key']} "
                    f"pure={seed['is_pure']} -> new uid={uid} seed_extra={added} | p1=({p1_s})"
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

    def report(frac: float, msg: str, lo: float = PASS1_SHARE, hi: float = 1.0) -> None:
        if progress_callback:
            progress_callback(min(lo + (hi - lo) * frac, 0.99), msg)

    report(0.0, "Matching identities against database…")
    key_info, uid_info = _match_and_enroll_tracks(
        gpu_payload["track_results"], gpu_payload["covis"], db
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
        "frames":            frames,
        "seconds":           elapsed,
        "fps":               frames / elapsed if elapsed > 0 else 0.0,
        "track_seconds":     track_seconds,
        "render_seconds":    render_seconds,
        "tracks":            int(gpu_payload["all_track_count"]),
        "tracks_labeled":    len(key_info),
        "embedded":          int(gpu_payload["n_embedded"]),
        "encoder":           encoder,
        "gpu":               gpu_payload["gpu_info"],
        "embedder":          gpu_payload["embedder_runtime"],
        "embedder_dim":      gpu_payload.get("embedder_dim"),
        "reid_threshold":    REID_SIMILARITY_THRESHOLD,
        "cluster_threshold": CLUSTER_SIMILARITY_THRESHOLD,
        "min_crop_sim":      MIN_CROP_SIM,
        "match_margin":      MATCH_MARGIN,
        "top_k_per_uid":     TOP_K_PER_UID,
        "auto_enroll":       AUTO_ENROLL,
        "embed_batch":       int(gpu_payload["embed_batch"]),
    }
    if progress_callback:
        progress_callback(1.0, "Done")
    return out_path, uid_info, stats