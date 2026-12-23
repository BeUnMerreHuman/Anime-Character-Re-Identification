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
from model import Detector, run_embedder_batch

TRACKER_CFG               = "tracktrack.yaml"
SCENE_CUT_THRESHOLD       = 32.0
DUPLICATE_IOU_THRESHOLD   = 0.75    # suppress concentric duplicate tracker boxes in the same frame

# Optional YOLO overrides for video tracking (None = inherit Detector defaults from model.py)
TRACK_CONF: float | None         = 0.35   # e.g. 0.35 if higher conf fragments tracks on occlusions
TRACK_IOU: float | None          = 0.50   # e.g. 0.50
TRACK_IMGSZ: int | None          = None   # e.g. 960 or 1280 for small/distant characters
TRACK_MAX_DET: int | None        = None
TRACK_AGNOSTIC_NMS: bool | None  = True
TRACK_HALF: bool | None          = None
TRACK_AUGMENT: bool | None       = None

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
MAX_EMBED_BATCH           = 128     # crops sent to the embedder per GPU pass
MAX_JOBS_PER_PASS         = 32      # TIDs the identity worker groups into one embedder call
DEBUG_REID                = False   # set True to print per-track scores and suppressed duplicate boxes

RENDER_CHUNK              = 16      # frames drawn in parallel per chunk
PASS1_SHARE               = 0.70    # share of the progress bar used by pass 1

_VIDEO_POOL   = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
_EPOCH_STRIDE = 1_000_000           # key = epoch * stride + tracker id  (epoch bumps on every scene cut)

# BGR order for OpenCV drawing
_PALETTE = [
    ( 60,  76, 231), (113, 204,  46), (219, 152,  52), ( 15, 196, 241),
    (182,  89, 155), ( 34, 126, 230), (122,  64, 236), ( 96, 174,  39),
    (142,  68, 173), (133, 160,  22), ( 18, 156, 243), ( 43,  57, 192),
    (212, 188,   0), (183,  58, 103), ( 67, 112, 255), (139, 125,  96),
]
_UNLABELED_COLOR = (170, 170, 170)


def get_colour_for_id(uid: int) -> tuple[int, int, int]:
    return _PALETTE[(uid - 1) % len(_PALETTE)]

def _build_output_path(input_path: str) -> str:
    base, _ = os.path.splitext(input_path)
    return f"{base}_output.mp4"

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
    __slots__ = ("key", "first", "last", "seen", "cands", "closed", "uid", "label")

    def __init__(self, key: int, first: int) -> None:
        self.key, self.first, self.last, self.seen = key, first, first, 0
        self.cands: list[_Cand] = []
        self.closed = False
        self.uid: int | None = None
        self.label: str | None = None


def _slot(cands: list[_Cand], score: float, frame: int) -> int | None:

    for i, o in enumerate(cands):
        if abs(o.frame - frame) < MIN_FRAME_GAP:
            return i if score > o.score else None
    if len(cands) < TOP_CROPS_PER_TRACK:
        return len(cands)
    worst = min(range(len(cands)), key=lambda i: cands[i].score)
    return worst if score > cands[worst].score else None


class _IdentityWorker:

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
            except Exception as exc:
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

        if matched_uid is None:
            uid, label = self.db.create_identity(in_embs[0], pils[0]), None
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

        with self.lock:
            st.uid, st.label = uid, label
        self.uid_info.setdefault(uid, {"label": label, "thumbnail": pils[0], "first_frame": st.first})


def _close_track(st: _Track, worker: _IdentityWorker) -> None:
    if not st.cands:
        return
    st.closed = True
    crops = [c.crop for c in sorted(st.cands, key=lambda c: -c.score)]
    st.cands = []
    worker.submit(st, crops)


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


def _build_track_kwargs(detector: Detector) -> dict:
    track_kw = dict(
        persist=True,
        tracker=_resolve_tracker_cfg(TRACKER_CFG),
        verbose=False,
        **detector.infer_kwargs,
    )
    overrides = {
        "conf": TRACK_CONF,
        "iou": TRACK_IOU,
        "imgsz": TRACK_IMGSZ,
        "max_det": TRACK_MAX_DET,
        "agnostic_nms": TRACK_AGNOSTIC_NMS,
        "half": TRACK_HALF,
        "augment": TRACK_AUGMENT,
    }
    is_cuda = str(track_kw.get("device", "")).lower().startswith("cuda")
    for key, val in overrides.items():
        if val is not None:
            track_kw[key] = bool(val and is_cuda) if key == "half" else val
    return track_kw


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


def _box_iou_matrix(boxes: np.ndarray) -> np.ndarray:
    x1 = boxes[:, 0:1].astype(np.float32)
    y1 = boxes[:, 1:2].astype(np.float32)
    x2 = boxes[:, 2:3].astype(np.float32)
    y2 = boxes[:, 3:4].astype(np.float32)
    inter_x1 = np.maximum(x1, x1.T)
    inter_y1 = np.maximum(y1, y1.T)
    inter_x2 = np.minimum(x2, x2.T)
    inter_y2 = np.minimum(y2, y2.T)
    inter = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
    area = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    union = area + area.T - inter
    return inter / np.maximum(union, 1e-6)


def _dedup_frame_detections(
    keys: np.ndarray,
    boxes: np.ndarray,
    confs: np.ndarray,
    tracks: dict[int, _Track],
    frame_idx: int,
    iou_thr: float = DUPLICATE_IOU_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(keys) <= 1:
        return keys, boxes, confs

    iou = _box_iou_matrix(boxes)

    # Prefer already-identified tracks, then longer-lived tracks, then higher confidence
    def _rank(i: int) -> tuple[int, int, float]:
        st = tracks.get(int(keys[i]))
        if st is None:
            return (0, 0, float(confs[i]))
        return (1 if st.uid is not None else 0, st.seen, float(confs[i]))

    order = sorted(range(len(keys)), key=_rank, reverse=True)
    keep: list[int] = []
    for i in order:
        suppressed_by = next((j for j in keep if iou[i, j] >= iou_thr), None)
        if suppressed_by is None:
            keep.append(i)
        elif DEBUG_REID:
            print(
                f"[dedup] frame={frame_idx} dropped key={int(keys[i])} "
                f"(conf={float(confs[i]):.2f}) overlapping key={int(keys[suppressed_by])} "
                f"(iou={float(iou[i, suppressed_by]):.3f})"
            )
    keep.sort()
    return keys[keep], boxes[keep], confs[keep]


def _track_and_identify(input_path, detector, embedder_session, db, blur_threshold, report):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    size_cap   = float(getattr(getattr(embedder_session, "config", None), "img_size", SIZE_CAP))
    model      = detector.new_tracking_model()
    prev_predictor = getattr(model, "predictor", None)
    if prev_predictor is not None:
        print(
            f"[video] warning: tracking model (id={id(model)}) had existing predictor "
            f"{type(prev_predictor).__name__}; clearing before track()."
        )
        model.predictor = None
    track_kw   = _build_track_kwargs(detector)

    tracks: dict[int, _Track]         = {}
    active: dict[int, _Track]         = {}
    covis:  dict[int, dict[int, int]] = {}
    lock = threading.Lock()

    worker = _IdentityWorker(embedder_session, db, tracks, covis, lock)
    worker.start()

    frame_keys: list[np.ndarray] = []
    frame_boxes: list[np.ndarray] = []
    epoch, prev_small, frame_idx = 0, None, 0
    det_seconds = 0.0
    embed_wait_seconds = 0.0
    logged_device = False

    reader = _FrameReader(cap)
    reader.start()
    try:
        with db.defer_writes():
            try:
                while True:
                    frame = reader.get()
                    if frame is None:
                        break

                    small = cv2.cvtColor(cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_BGR2GRAY)
                    if prev_small is not None and cv2.absdiff(small, prev_small).mean() > SCENE_CUT_THRESHOLD:
                        for st in active.values():
                            _close_track(st, worker)
                        active.clear()
                        epoch += 1
                        _reset_tracker(model)
                    prev_small = small

                    t_det0 = time.perf_counter()
                    res = model.track(frame, **track_kw)[0]
                    det_seconds += time.perf_counter() - t_det0

                    if not logged_device:
                        predictor = getattr(model, "predictor", None)
                        resolved = getattr(predictor, "device", None) or track_kw.get("device")
                        kind = "GPU" if str(resolved).lower().startswith("cuda") else "CPU"
                        print(
                            f"[video] YOLO tracking on {resolved} ({kind}) "
                            f"(tracker={track_kw['tracker']}, conf={track_kw.get('conf')}, "
                            f"iou={track_kw.get('iou')}, imgsz={track_kw.get('imgsz')}, "
                            f"max_det={track_kw.get('max_det')}, half={track_kw.get('half')})"
                        )
                        logged_device = True

                    keys, boxes, confs = _extract(res, epoch)
                    keys, boxes, confs = _dedup_frame_detections(keys, boxes, confs, tracks, frame_idx)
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
                        view  = frame[y1:y2, x1:x2]
                        sharp = laplacian_variance(view)
                        if sharp < blur_threshold:
                            continue
                        score = quality_score(cf, sharp, cw, ch, size_cap=size_cap)
                        slot  = _slot(st.cands, score, frame_idx)
                        if slot is None:
                            continue
                        cand = _Cand(score, frame_idx, cv2.cvtColor(view, cv2.COLOR_BGR2RGB))   # copy only if kept
                        if slot == len(st.cands):
                            st.cands.append(cand)
                        else:
                            st.cands[slot] = cand

                    for k, st in list(active.items()):
                        full = len(st.cands) >= TOP_CROPS_PER_TRACK and st.seen >= ID_AFTER_FRAMES
                        if full or frame_idx - st.last > TRACK_IDLE_FRAMES:
                            _close_track(st, worker)
                            del active[k]

                    frame_idx += 1
                    if frame_idx % 16 == 0 and total_frames > 0:
                        report(min(frame_idx / total_frames, 1.0), f"Tracking frame {frame_idx}/{total_frames}")

                for st in active.values():
                    _close_track(st, worker)
                active.clear()
            finally:
                t_wait0 = time.perf_counter()
                worker.finish()
                embed_wait_seconds = time.perf_counter() - t_wait0
    finally:
        reader.stop()

    if worker.error is not None:
        raise RuntimeError(f"Identity worker failed: {worker.error!r}") from worker.error
    if frame_idx == 0:
        raise RuntimeError(f"Video contains no decodable frames: {input_path}")

    return tracks, frame_keys, frame_boxes, worker.uid_info, worker.n_embedded, det_seconds, embed_wait_seconds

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
    cap.release()
    out_path = _build_output_path(input_path)

    def report(frac: float, msg: str, lo: float = 0.0, hi: float = 1.0) -> None:
        if progress_callback:
            progress_callback(min(lo + (hi - lo) * frac, 0.99), msg)

    t0 = time.perf_counter()
    tracks, frame_keys, frame_boxes, uid_info, n_embedded, det_seconds, embed_wait_seconds = _track_and_identify(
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
    track_seconds = t1 - t0
    stats = {
        "frames":             frames,
        "seconds":            elapsed,
        "fps":                frames / elapsed if elapsed > 0 else 0.0,
        "track_seconds":      track_seconds,
        "detect_seconds":     det_seconds,
        "cpu_seconds":        max(track_seconds - det_seconds - embed_wait_seconds, 0.0),
        "embed_wait_seconds": embed_wait_seconds,
        "render_seconds":     t2 - t1,
        "tracks":             len(tracks),
        "tracks_labeled":     len(key_info),
        "embedded":           n_embedded,
        "encoder":            encoder,
    }
    if progress_callback:
        progress_callback(1.0, "Done")
    return out_path, uid_info, stats