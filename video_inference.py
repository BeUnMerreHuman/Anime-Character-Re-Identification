"""
Video pipeline
==============

    Pass 1  (tracking + identification, runs as three overlapping threads)
    ┌────────────┐   frames   ┌───────────────────────────────┐  best crops  ┌──────────────────────────┐
    │ reader     │──────────▶ │ YOLO + tracker (GPU, ordered) │────────────▶ │ identity worker          │
    │ (decode)   │            │ + per-TID crop scoring        │  per TID     │ DINOv3 batch → DB match  │
    └────────────┘            └───────────────────────────────┘              └──────────────────────────┘
                                         │ per-frame (TID, box)                      │ TID → UID
                                         ▼                                           ▼
    Pass 2  (render): reader thread → parallel box drawing (thread pool) → ffmpeg/NVENC writer thread

For every tracker ID (TID) the best few crops (detector confidence, ROI sharpness and a capped
sqrt(area) size score) are embedded together by DINOv3, consensus-filtered to remove ID-switched
outliers, and matched against identity centroids in the database as ONE query:

    TID1 → no match            → new UID1
    TID2 → no match            → new UID2
    TID3 → matches UID2 (≥ thr) → UID2

Because the TID → UID map is complete before pass 2, every frame of a track (including the frames
BEFORE it was identified) is drawn with the right ID / label.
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

from database import PersonDatabase
from model import DET_CONF, DET_IOU, YoloDetector, run_embedder_batch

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
SIZE_CAP                  = 448.0   # sqrt(w*h) at which the size score saturates (= DINOv3 input size)
W_CONF, W_SHARP, W_SIZE   = 0.45, 0.30, 0.25   # prioritize detector confidence over raw edge sharpness

# when a TID is sent to DINOv3
ID_AFTER_FRAMES           = 60      # a TID that has been visible this long (and has a full crop set) is identified early
TRACK_IDLE_FRAMES         = 60      # a TID unseen this long is considered finished and is identified

# identity matching & gallery admission
REID_SIMILARITY_THRESHOLD = 0.76    # centroid median threshold to assign an existing UID
MIN_CROP_SIM              = 0.65    # every inlier crop must clear this centroid similarity
INTRA_TRACK_MIN_SIM       = 0.72    # crops in one TID must agree with the track medoid
ADD_EMB_MIN_SIM           = 0.80    # write floor (strictly > match thr so borderline matches don't drift DB)
ADD_EMB_MAX_SIM           = 0.93    # write ceiling (skip near-duplicate viewpoints)
COVIS_MIN_FRAMES          = 5       # ignore transient <5-frame co-visibility glitches
MAX_EMBS_PER_UID          = 64
MAX_EMBED_BATCH           = 64      # crops sent to DINOv3 per GPU pass
MAX_JOBS_PER_PASS         = 16      # TIDs the identity worker groups into one DINOv3 call
DEBUG_REID                = False   # set True to print per-track scores for threshold calibration

# rendering
RENDER_CHUNK              = 16      # frames drawn in parallel per chunk
PASS1_SHARE               = 0.70    # share of the progress bar used by pass 1

_VIDEO_POOL   = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
_EPOCH_STRIDE = 1_000_000           # key = epoch * stride + tracker id  (epoch bumps on every scene cut)

_PALETTE = [
    (231,  76,  60), ( 46, 204, 113), ( 52, 152, 219), (241, 196,  15),
    (155,  89, 182), (230, 126,  34), (236,  64, 122), ( 39, 174,  96),
    (142,  68, 173), ( 22, 160, 133), (243, 156,  18), (192,  57,  43),
    (  0, 188, 212), (103,  58, 183), (255, 112,  67), ( 96, 125, 139),
]
_UNLABELED_COLOR = (170, 170, 170)


def get_colour_for_id(uid: int) -> tuple[int, int, int]:
    return _PALETTE[(uid - 1) % len(_PALETTE)]


def _build_output_path(input_path: str) -> str:
    base, _ = os.path.splitext(input_path)
    return f"{base}_output.mp4"


# --------------------------------------------------------------------------- #
#  Crop quality
# --------------------------------------------------------------------------- #
def laplacian_variance(bgr_crop: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (BLUR_EVAL_SIZE, BLUR_EVAL_SIZE), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def quality_score(conf: float, sharp: float, w: int, h: int) -> float:
    """Detector confidence + ROI sharpness + capped sqrt(area), each normalised to [0, 1]."""
    size = math.sqrt(max(w * h, 0))
    return (
        W_CONF  * min(max(conf, 0.0), 1.0)
        + W_SHARP * min(sharp / SHARP_CAP, 1.0)
        + W_SIZE  * min(size / SIZE_CAP, 1.0)
    )


class _Cand:
    __slots__ = ("score", "frame", "crop")

    def __init__(self, score: float, frame: int, crop: np.ndarray) -> None:
        self.score, self.frame, self.crop = score, frame, crop     # crop: RGB uint8 (owns its memory)


class _Track:
    """Everything we know about one tracker ID."""
    __slots__ = ("key", "first", "last", "seen", "cands", "closed", "uid", "label")

    def __init__(self, key: int, first: int) -> None:
        self.key, self.first, self.last, self.seen = key, first, first, 0
        self.cands: list[_Cand] = []
        self.closed = False                 # True once its crops were handed to the identity worker
        self.uid: int | None = None
        self.label: str | None = None


def _slot(cands: list[_Cand], score: float, frame: int) -> int | None:
    """
    Where a new candidate would go in the top-K list (None = reject).
    Candidates closer than MIN_FRAME_GAP frames compete for the same slot, so the K crops
    come from different moments of the track instead of K neighbouring frames.
    """
    for i, o in enumerate(cands):
        if abs(o.frame - frame) < MIN_FRAME_GAP:
            return i if score > o.score else None
    if len(cands) < TOP_CROPS_PER_TRACK:
        return len(cands)
    worst = min(range(len(cands)), key=lambda i: cands[i].score)
    return worst if score > cands[worst].score else None


# --------------------------------------------------------------------------- #
#  Identity worker: DINOv3 embedding + DB matching, runs beside the tracker
# --------------------------------------------------------------------------- #
class _IdentityWorker:
    """
    Receives (track, crops) jobs, embeds the crops of several tracks in one DINOv3 pass, filters
    each track to its self-consistent consensus cluster, then maps each TID to a UID:
    match_track() against identity centroids; no match -> create a new identity.
    A UID already given to a track that co-occurred for >= COVIS_MIN_FRAMES is excluded.
    """

    def __init__(self, embedder, db: PersonDatabase, tracks: dict[int, _Track],
                 covis: dict[int, dict[int, int]], lock: threading.Lock) -> None:
        self.embedder, self.db = embedder, db
        self.tracks, self.covis, self.lock = tracks, covis, lock
        self.q: queue.Queue = queue.Queue()
        self.uid_info: dict[int, dict] = {}
        self.n_embedded = 0
        self.error: Exception | None = None
        self._t = threading.Thread(target=self._run, name="video-identity", daemon=True)

    def start(self) -> None:
        self._t.start()

    def submit(self, st: _Track, crops: list[np.ndarray]) -> None:
        self.q.put((st, crops))

    def finish(self) -> None:
        self.q.put(None)
        self._t.join()

    def _run(self) -> None:
        done = False
        while not done:
            item = self.q.get()
            if item is None:
                break
            jobs = [item]
            while len(jobs) < MAX_JOBS_PER_PASS:
                try:
                    nxt = self.q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    done = True
                    break
                jobs.append(nxt)
            try:
                self._process(jobs)
            except Exception as exc:                       # keep draining; surfaced after pass 1
                self.error = self.error or exc

    def _process(self, jobs: list[tuple[_Track, list[np.ndarray]]]) -> None:
        all_crops, spans = [], []
        for _, crops in jobs:
            spans.append((len(all_crops), len(crops)))
            all_crops.extend(crops)

        embs = run_embedder_batch(self.embedder, all_crops, max_batch=MAX_EMBED_BATCH)
        self.n_embedded += len(all_crops)

        for (st, crops), (s, n) in zip(jobs, spans):
            self._identify(st, embs[s:s + n], crops)

    def _identify(self, st: _Track, embs: np.ndarray, crops: list[np.ndarray]) -> None:
        embs = np.asarray(embs, dtype=np.float32)
        embs = embs / np.maximum(np.linalg.norm(embs, axis=-1, keepdims=True), 1e-12)

        # Keep the largest mutually consistent cluster inside this track.
        # Ties break deterministically toward index 0 (highest-quality crop, since crops are sorted).
        S = embs @ embs.T
        medoid = int(np.argmax((S >= INTRA_TRACK_MIN_SIM).sum(axis=1)))
        inliers = sorted(i for i in range(len(embs)) if float(S[medoid, i]) >= INTRA_TRACK_MIN_SIM)
        if not inliers:
            inliers = [medoid]
        is_pure  = (len(inliers) == len(embs))
        in_embs  = embs[inliers]
        in_crops = [crops[i] for i in inliers]

        with self.lock:
            neighbours = [
                k for k, cnt in self.covis.get(st.key, {}).items() if cnt >= COVIS_MIN_FRAMES
            ]
            exclude = {
                u for u in (
                    self.tracks[k].uid for k in neighbours if k in self.tracks
                ) if u is not None
            }

        matched_uid, label, score, per_crop = self.db.match_track(
            in_embs, REID_SIMILARITY_THRESHOLD, exclude, min_crop_sim=MIN_CROP_SIM
        )
        pils = [Image.fromarray(np.ascontiguousarray(c)) for c in in_crops]

        if matched_uid is None:                                # new character
            uid, label = self.db.create_identity(in_embs[0], pils[0]), None
            kept = [in_embs[0]]
            # Never enroll secondary crops from a mixed (ID-switched) track
            extra = (
                [
                    i for i in range(1, len(in_embs))
                    if float(in_embs[i] @ in_embs[0]) >= ADD_EMB_MIN_SIM
                ]
                if is_pure else []
            )
        else:                                                  # known character
            uid = matched_uid
            kept = []
            # Only enroll new viewpoints from pure, confident matches (floor + dedup ceiling)
            if is_pure and score is not None and score >= ADD_EMB_MIN_SIM:
                max_row_sims = self.db.get_max_sims(uid, in_embs)
                extra = [
                    i for i in range(len(in_embs))
                    if float(per_crop[i]) >= ADD_EMB_MIN_SIM
                    and float(max_row_sims[i]) < ADD_EMB_MAX_SIM
                ]
            else:
                extra = []

        added = 0
        for i in extra:
            if self.db.get_embedding_count(uid) >= MAX_EMBS_PER_UID:
                break
            if kept and max(float(in_embs[i] @ k) for k in kept) >= ADD_EMB_MAX_SIM:
                continue                                       # near-duplicate of something just stored
            self.db.add_embedding(uid, in_embs[i], pils[i])
            kept.append(in_embs[i])
            added += 1

        if DEBUG_REID:
            sc_s = f"{score:.3f}" if score is not None else "n/a"
            pc_s = f"[{per_crop.min():.3f}..{per_crop.max():.3f}]" if per_crop is not None else "n/a"
            print(
                f"[reid] key={st.key} inliers={len(inliers)}/{len(embs)} pure={is_pure} "
                f"matched={matched_uid} -> uid={uid} score={sc_s} per_crop={pc_s} "
                f"excl={sorted(exclude)} added={added}"
            )

        st.uid, st.label = uid, label
        self.uid_info.setdefault(uid, {"label": label, "thumbnail": pils[0], "first_frame": st.first})


def _close_track(st: _Track, worker: _IdentityWorker) -> None:
    """Hand a track's best crops (best first) to the identity worker. Tracks without any usable crop stay unlabeled."""
    if not st.cands:
        return
    st.closed = True
    crops = [c.crop for c in sorted(st.cands, key=lambda c: -c.score)]
    st.cands = []
    worker.submit(st, crops)


# --------------------------------------------------------------------------- #
#  Threaded frame reader + (NVENC) ffmpeg writer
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
    """Use `cfg` if it is a file or bundled with Ultralytics, otherwise fall back to ByteTrack."""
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
    """Best-effort tracker reset on scene cuts (the epoch in the track key keeps old/new IDs apart anyway)."""
    for t in getattr(getattr(model, "predictor", None), "trackers", None) or []:
        try:
            t.reset()
        except Exception:
            pass


def _extract(res, epoch: int):
    """Ultralytics Results -> (keys int64 [N], boxes int32 [N,4], confs float32 [N]) for tracked boxes only."""
    b = res.boxes
    if b is None or b.id is None or len(b) == 0:
        return np.empty(0, np.int64), np.empty((0, 4), np.int32), np.empty(0, np.float32)
    keys  = b.id.int().cpu().numpy().astype(np.int64) + epoch * _EPOCH_STRIDE
    boxes = b.xyxy.cpu().numpy().round().astype(np.int32)
    confs = b.conf.cpu().numpy().astype(np.float32)
    return keys, boxes, confs


# --------------------------------------------------------------------------- #
#  Pass 1: YOLO + tracker  ->  best crops per TID  ->  DINOv3 / DB (in parallel)
# --------------------------------------------------------------------------- #
def _track_and_identify(input_path, detector, embedder_session, db, blur_threshold, report):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    model      = detector.new_tracking_model()
    track_kw   = dict(persist=True, tracker=_resolve_tracker_cfg(TRACKER_CFG),
                      conf=DET_CONF, iou=DET_IOU, verbose=False, **detector.infer_kwargs)

    tracks: dict[int, _Track]        = {}
    active: dict[int, _Track]        = {}          # tracks still collecting crops
    covis:  dict[int, dict[int, int]] = {}         # key -> {other_key: co-visible frame count}
    lock = threading.Lock()

    worker = _IdentityWorker(embedder_session, db, tracks, covis, lock)
    worker.start()

    frame_keys: list[np.ndarray] = []
    frame_boxes: list[np.ndarray] = []
    epoch, prev_small, frame_idx = 0, None, 0

    reader = _FrameReader(cap)
    reader.start()
    try:
        with db.defer_writes():
            try:
                while True:
                    frame = reader.get()
                    if frame is None:
                        break

                    # ---- scene cut: finish every open track, start a new tracking epoch ----
                    small = cv2.cvtColor(cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_BGR2GRAY)
                    if prev_small is not None and cv2.absdiff(small, prev_small).mean() > SCENE_CUT_THRESHOLD:
                        for st in active.values():
                            _close_track(st, worker)
                        active.clear()
                        epoch += 1
                        _reset_tracker(model)
                    prev_small = small

                    # ---- YOLO detection + tracker (ordered, GPU) ----
                    res = model.track(frame, **track_kw)[0]
                    keys, boxes, confs = _extract(res, epoch)
                    frame_keys.append(keys)
                    frame_boxes.append(boxes)

                    keys_l = keys.tolist()
                    unique_keys = list(dict.fromkeys(keys_l))
                    if len(unique_keys) > 1:
                        with lock:
                            for a in unique_keys:
                                cnts = covis.setdefault(a, {})
                                for b in unique_keys:
                                    if b != a:
                                        cnts[b] = cnts.get(b, 0) + 1

                    # ---- score this frame's crops of every track that still needs an identity ----
                    img_h, img_w = frame.shape[:2]
                    for k, (x1, y1, x2, y2), cf in zip(keys_l, boxes.tolist(), confs.tolist()):
                        st = tracks.get(k)
                        if st is None:
                            st = _Track(k, frame_idx)
                            with lock:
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
                        view  = frame[y1:y2, x1:x2]                         # BGR view, no copy
                        sharp = laplacian_variance(view)
                        if sharp < blur_threshold:
                            continue
                        score = quality_score(cf, sharp, cw, ch)
                        slot  = _slot(st.cands, score, frame_idx)
                        if slot is None:
                            continue
                        cand = _Cand(score, frame_idx, cv2.cvtColor(view, cv2.COLOR_BGR2RGB))   # copy only if kept
                        if slot == len(st.cands):
                            st.cands.append(cand)
                        else:
                            st.cands[slot] = cand

                    # ---- identify tracks that are mature (full crop set) or finished ----
                    for k, st in list(active.items()):
                        full = len(st.cands) >= TOP_CROPS_PER_TRACK and st.seen >= ID_AFTER_FRAMES
                        if full or frame_idx - st.last > TRACK_IDLE_FRAMES:
                            _close_track(st, worker)
                            del active[k]

                    frame_idx += 1
                    if frame_idx % 16 == 0 and total_frames > 0:
                        report(min(frame_idx / total_frames, 1.0), f"Tracking frame {frame_idx}/{total_frames}")

                for st in active.values():                                   # end of video
                    _close_track(st, worker)
                active.clear()
            finally:
                worker.finish()                  # drain the queue BEFORE leaving defer_writes()
    finally:
        reader.stop()

    if worker.error is not None:
        raise RuntimeError(f"Identity worker failed: {worker.error!r}") from worker.error
    if frame_idx == 0:
        raise RuntimeError(f"Video contains no decodable frames: {input_path}")

    return tracks, frame_keys, frame_boxes, worker.uid_info, worker.n_embedded


# --------------------------------------------------------------------------- #
#  Pass 2: parallel drawing + encoding
# --------------------------------------------------------------------------- #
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

            # cv2 drawing releases the GIL -> frames of a chunk are drawn in parallel
            list(_VIDEO_POOL.map(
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


# --------------------------------------------------------------------------- #
#  Main entry point (same signature / return value as before)
# --------------------------------------------------------------------------- #
def process_video(
    input_path: str,
    detector: YoloDetector,
    embedder_session,
    db: PersonDatabase,
    blur_threshold: float = BLUR_THRESHOLD,
    progress_callback=None,
) -> tuple[str, dict, dict]:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    out_path = _build_output_path(input_path)

    def report(frac: float, msg: str, lo: float = 0.0, hi: float = 1.0) -> None:
        if progress_callback:
            progress_callback(min(lo + (hi - lo) * frac, 0.99), msg)

    t0 = time.perf_counter()
    tracks, frame_keys, frame_boxes, uid_info, n_embedded = _track_and_identify(
        input_path, detector, embedder_session, db, blur_threshold,
        lambda f, m: report(f, m, 0.0, PASS1_SHARE),
    )
    t1 = time.perf_counter()

    key_info = {k: (st.uid, st.label) for k, st in tracks.items() if st.uid is not None}
    encoder = _render(
        input_path, out_path, fps, frame_keys, frame_boxes, key_info,
        lambda f, m: report(f, m, PASS1_SHARE, 1.0),
    )
    t2 = time.perf_counter()

    frames = len(frame_keys)
    elapsed = t2 - t0
    stats = {
        "frames":         frames,
        "seconds":        elapsed,
        "fps":            frames / elapsed if elapsed > 0 else 0.0,
        "track_seconds":  t1 - t0,
        "render_seconds": t2 - t1,
        "tracks":         len(tracks),
        "tracks_labeled": len(key_info),
        "embedded":       n_embedded,
        "encoder":        encoder,
    }
    if progress_callback:
        progress_callback(1.0, "Done")
    return out_path, uid_info, stats