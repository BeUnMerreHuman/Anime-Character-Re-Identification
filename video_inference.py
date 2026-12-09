from __future__ import annotations

import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from database import PersonDatabase
from model import run_detector, run_embedder_batch

# ----------------------------- tunables ------------------------------------ #
IOU_TRACKING_THRESHOLD    = 0.30
REID_SIMILARITY_THRESHOLD = 0.69
BLUR_THRESHOLD            = 50.0    # Variance of Laplacian; anime = flat colours, so start low and tune
BLUR_EVAL_SIZE            = 128     # crops are resized to this before measuring so scores are comparable
MIN_CROP_SIDE             = 40      # px; smaller boxes stay unlabeled (too little detail to embed)
MAX_MISSED_FRAMES         = 15      # keep a track alive through brief detector misses
MAX_EMBED_BATCH           = 8       # crops sent to DINOv3 per frame (sharpest first)
SCENE_CUT_THRESHOLD       = 45.0    # mean abs diff of 64x64 gray frames -> drop all tracks
ADD_EMB_MAX_SIM           = 0.93    # only store a new embedding if it adds information
MAX_EMBS_PER_UID          = 64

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
#  Blur metric + IoU tracking
# --------------------------------------------------------------------------- #
def laplacian_variance(rgb_crop: np.ndarray) -> float:
    """Variance of the Laplacian on a fixed-size gray version of the crop (higher = sharper)."""
    gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (BLUR_EVAL_SIZE, BLUR_EVAL_SIZE), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) xyxy -> (N,M) IoU, fully vectorised."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def greedy_iou(iou: np.ndarray, threshold: float) -> dict[int, int]:
    """det_index -> track_index, best IoU first, one-to-one."""
    pairs = np.argwhere(iou >= threshold)
    if len(pairs) == 0:
        return {}
    order = np.argsort(-iou[pairs[:, 0], pairs[:, 1]])
    out, used_t = {}, set()
    for i, j in pairs[order]:
        if int(i) not in out and int(j) not in used_t:
            out[int(i)] = int(j)
            used_t.add(int(j))
    return out


class Track:
    __slots__ = ("tid", "box", "uid", "label", "missed")

    def __init__(self, tid: int, box: np.ndarray) -> None:
        self.tid, self.box = tid, box
        self.uid: int | None = None
        self.label: str | None = None
        self.missed = 0


def _update_tracks(tracks: list[Track], boxes: np.ndarray, next_tid: int) -> tuple[list[Track], int]:
    matches: dict[int, int] = {}
    if tracks and len(boxes):
        matches = greedy_iou(iou_matrix(boxes, np.stack([t.box for t in tracks])), IOU_TRACKING_THRESHOLD)

    matched_trk = set(matches.values())
    for j, t in enumerate(tracks):
        if j not in matched_trk:
            t.missed += 1

    for i, box in enumerate(boxes):
        if i in matches:
            t = tracks[matches[i]]
            t.box, t.missed = box, 0
        else:
            tracks.append(Track(next_tid, box))
            next_tid += 1

    return [t for t in tracks if t.missed <= MAX_MISSED_FRAMES], next_tid


# --------------------------------------------------------------------------- #
#  Threaded frame reader + (NVENC) ffmpeg writer
# --------------------------------------------------------------------------- #
class _FrameReader:
    """Decodes ahead of the GPU loop so cv2 decoding never stalls inference."""

    def __init__(self, cap: cv2.VideoCapture, maxsize: int = 32) -> None:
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
    """'h264_nvenc' if the RTX card can really encode, else 'libx264', else None (no ffmpeg)."""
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
    """Pipes raw BGR frames straight into ffmpeg (H.264, audio muxed from the source)."""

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
        self.q: queue.Queue = queue.Queue(maxsize=32)
        self.failed = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                break
            if self.failed:
                continue                    # keep draining so the main loop never blocks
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
    """Fallback when ffmpeg is not installed (mp4v; may not play in every browser)."""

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
#  Main entry point
# --------------------------------------------------------------------------- #
def _draw(frame: np.ndarray, tracks: list[Track]) -> None:
    for t in tracks:
        x1, y1, x2, y2 = (int(v) for v in t.box)
        if t.uid is None:
            # No identity yet: plain gray box, no text, until DINOv3 has embedded a sharp crop.
            cv2.rectangle(frame, (x1, y1), (x2, y2), _UNLABELED_COLOR, 2)
            continue
        color = get_colour_for_id(t.uid)
        text = t.label if t.label else f"ID:{t.uid}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(y1, th + 6)
        cv2.rectangle(frame, (x1, top - th - 6), (x1 + tw + 4, top), color, -1)
        cv2.putText(frame, text, (x1 + 2, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)


def process_video(
    input_path: str,
    detector,
    embedder_session,
    db: PersonDatabase,
    blur_threshold: float = BLUR_THRESHOLD,
    progress_callback=None,
) -> tuple[str, dict, dict]:
    """
    Detector runs on every frame. Only tracks that have no identity yet AND whose crop passes the
    Variance-of-Laplacian test are sent to DINOv3; until then they are drawn as plain gray boxes.
    All identity lookups/updates hit RAM; DB writes are deferred until the video is finished.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out_path = _build_output_path(input_path)

    reader = _FrameReader(cap)
    reader.start()

    writer = None
    tracks: list[Track] = []
    next_tid = 1
    prev_small = None
    uid_info: dict[int, dict] = {}
    frame_idx = n_embedded = 0
    t0 = time.perf_counter()

    try:
        with db.defer_writes():
            while True:
                frame = reader.get()
                if frame is None:
                    break
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = _open_writer(input_path, out_path, w, h, fps)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Hard cut -> old IoU tracks are meaningless, don't let IDs leak across shots.
                small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 64),
                                   interpolation=cv2.INTER_AREA)
                if prev_small is not None and cv2.absdiff(small, prev_small).mean() > SCENE_CUT_THRESHOLD:
                    tracks.clear()
                prev_small = small

                # ---- 1. detect every frame, 2. IoU-track ----
                boxes, _, _ = run_detector(detector, rgb)
                tracks, next_tid = _update_tracks(tracks, boxes, next_tid)
                visible = [t for t in tracks if t.missed == 0]

                # ---- 3. blur-gate unlabeled tracks ----
                cands = []
                img_h, img_w = rgb.shape[:2]
                for t in visible:
                    if t.uid is not None:
                        continue
                    x1, y1 = max(int(t.box[0]), 0), max(int(t.box[1]), 0)
                    x2, y2 = min(int(t.box[2]), img_w), min(int(t.box[3]), img_h)
                    if min(x2 - x1, y2 - y1) < MIN_CROP_SIDE:
                        continue
                    crop = rgb[y1:y2, x1:x2]
                    sharp = laplacian_variance(crop)
                    if sharp >= blur_threshold:
                        cands.append((sharp, t, crop))

                # ---- 4. embed only the sharp ones, then assign IDs ----
                if cands:
                    cands.sort(key=lambda c: -c[0])
                    cands = cands[:MAX_EMBED_BATCH]
                    pil_crops = [Image.fromarray(np.ascontiguousarray(c[2])) for c in cands]
                    embs = run_embedder_batch(embedder_session, pil_crops)
                    n_embedded += len(cands)

                    taken = {t.uid for t in visible if t.uid is not None}
                    results = db.match_batch(embs, REID_SIMILARITY_THRESHOLD, exclude_uids=taken)

                    for (_, t, _), pil, emb, (uid, label, sim) in zip(cands, pil_crops, embs, results):
                        if uid is None:
                            uid, label = db.create_identity(emb, pil), None
                        elif sim < ADD_EMB_MAX_SIM and db.get_embedding_count(uid) < MAX_EMBS_PER_UID:
                            db.add_embedding(uid, emb, pil)
                        t.uid, t.label = uid, label
                        uid_info.setdefault(uid, {"label": label, "thumbnail": pil, "first_frame": frame_idx})

                # ---- 5. draw + encode ----
                _draw(frame, visible)
                writer.write(frame)

                if progress_callback and total_frames > 0 and frame_idx % 8 == 0:
                    progress_callback(min(frame_idx / total_frames, 0.99),
                                      f"Processing frame {frame_idx}/{total_frames}")
                frame_idx += 1
    finally:
        reader.stop()
        if writer is not None:
            writer.close()

    elapsed = time.perf_counter() - t0
    stats = {
        "frames": frame_idx,
        "seconds": elapsed,
        "fps": frame_idx / elapsed if elapsed > 0 else 0.0,
        "embedded": n_embedded,
        "encoder": writer.name if writer else "n/a",
    }
    if progress_callback:
        progress_callback(1.0, "Done")
    return out_path, uid_info, stats