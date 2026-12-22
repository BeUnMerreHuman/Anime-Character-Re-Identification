from __future__ import annotations

import atexit
import base64
import io
import json
import os
import queue
import threading
import uuid
from collections import Counter
from contextlib import contextmanager

import lancedb
import numpy as np
import pyarrow as pa
from PIL import Image

EMBED_DIM          = 512
DEFAULT_TABLE_NAME = "identities"
DEFAULT_MODEL_ID   = "Be-Un-Merre-Human/Anime-Character-Embedder"

# Conservative low-FAR starting points informed by ft head 512d (EMA) test metrics:
#   R@1 91.39 | mAP@R 60.74 | AUC 93.47 | TAR@FAR0.001 42.0
#   pos/neg mean cosine: 0.447 / 0.006 | bal-acc thr: 0.180 (too loose for open-set 1:N)
# Tune these against your validation FAR=0.001 cutoff or same-show DEBUG_REID logs.
THRESHOLD_CONFIDENT      = 0.420  # single-crop confident match
THRESHOLD_UNCERTAIN      = 0.340  # voting floor in uncertain zone
MIN_CROP_SIM             = 0.250  # per-crop floor vs top-k gallery similarity
MATCH_MARGIN             = 0.060  # required gap between best and runner-up UID
TOP_K_PER_UID            = 3      # top-k gallery crops averaged per query crop (no centroid inflation)
MIN_EMBEDDINGS_UNCERTAIN = 5
MIN_VOTES_UNCERTAIN      = 3      # minimum votes in top-K required for uncertain match
TOP_K_VOTE               = 5
THUMB_MAX_SIDE           = 192


def img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def b64_to_img(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str)))


def _shrink(img: Image.Image) -> Image.Image:
    """Small independent copy for storage (keeps the write queue light)."""
    t = img.convert("RGB")
    t.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE))
    return t


def _unit(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class PersonDatabase:
    """
    LanceDB-backed identity store with an in-memory working copy.

    Stores 512-d embeddings in the `identities` table and records embedder
    provenance in `<table_name>.meta.json` inside `db_uri`.
    """

    def __init__(
        self,
        db_uri: str = "database/lancedb",
        table_name: str = DEFAULT_TABLE_NAME,
        expected_dim: int = EMBED_DIM,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> None:
        self.db_uri       = db_uri
        self.table_name   = table_name
        self.expected_dim = int(expected_dim)
        self.model_id     = model_id

        self.threshold_confident = THRESHOLD_CONFIDENT
        self.threshold_uncertain = THRESHOLD_UNCERTAIN
        self.min_crop_sim        = MIN_CROP_SIM
        self.min_margin          = MATCH_MARGIN
        self.top_k_per_uid       = TOP_K_PER_UID

        # ---- in-memory working copy ----
        self._lock        = threading.RLock()
        self._embs        = np.empty((0, self.expected_dim), np.float32)
        self._ids         = np.empty(0, np.int32)
        self._thumbs: list[str]                = []
        self._row_uids: list[str]              = []
        self._n           = 0
        self._counts: Counter[int]             = Counter()
        self._uid_label: dict[int, str | None] = {}
        self._next_id_val = 1

        # ---- write-behind machinery ----
        self._ops: queue.Queue = queue.Queue()
        self._deferred: list   = []
        self._defer_depth      = 0

        os.makedirs(db_uri, exist_ok=True)
        self._meta_path = os.path.join(db_uri, f"{table_name}.meta.json")
        self.db = lancedb.connect(db_uri)
        self.table = None
        if self.table_name in self.db.table_names():
            self.table = self.db.open_table(self.table_name)
            self._load_cache()

        threading.Thread(target=self._writer_loop, name="lancedb-writer", daemon=True).start()
        atexit.register(self.flush)

    # ------------------------------------------------------------------ #
    #  Metadata sidecar
    # ------------------------------------------------------------------ #
    def _write_meta(self, dim: int, model_id: str | None = None) -> None:
        meta = {"embedding_dim": int(dim), "model_id": model_id or self.model_id}
        tmp = f"{self._meta_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp, self._meta_path)

    def _read_meta(self) -> dict | None:
        if not os.path.isfile(self._meta_path):
            return None
        try:
            with open(self._meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _reset_mem_unlocked(self) -> None:
        self._embs        = np.empty((0, self.expected_dim), np.float32)
        self._ids         = np.empty(0, np.int32)
        self._thumbs      = []
        self._row_uids    = []
        self._n           = 0
        self._counts      = Counter()
        self._uid_label   = {}
        self._next_id_val = 1

    # ------------------------------------------------------------------ #
    #  Startup load
    # ------------------------------------------------------------------ #
    def _load_cache(self) -> None:
        if self.table.count_rows() == 0:
            self._reset_mem_unlocked()
            return
        df = self.table.to_pandas()
        embs = _unit(np.stack(df["embedding"].to_numpy()))

        if embs.shape[1] != self.expected_dim:
            raise ValueError(
                f"LanceDB table '{self.table_name}' contains {embs.shape[1]}-d embeddings, "
                f"but the current embedder expects {self.expected_dim}-d."
            )

        meta = self._read_meta()
        if meta is None:
            print(
                f"[db] WARNING: '{self.table_name}' has no meta.json sidecar; verify its "
                f"{embs.shape[1]}-d embeddings were produced by {self.model_id}.",
                flush=True,
            )
        elif meta.get("model_id") and meta.get("model_id") != self.model_id:
            print(
                f"[db] WARNING: '{self.table_name}' was created with '{meta['model_id']}', "
                f"but current embedder is '{self.model_id}'.",
                flush=True,
            )

        ids      = df["id"].to_numpy(np.int32)
        thumbs   = [t if isinstance(t, str) else "" for t in df["thumbnail"].tolist()]
        row_uids = df["row_uid"].tolist()

        self._embs      = np.ascontiguousarray(embs)
        self._ids       = ids.copy()
        self._thumbs    = thumbs
        self._row_uids  = row_uids
        self._n         = len(df)
        self._counts    = Counter(ids.tolist())
        self._uid_label = {}

        for uid, label in zip(df["id"].tolist(), df["label"].tolist()):
            uid = int(uid)
            valid = label if isinstance(label, str) and label.strip() else None
            self._uid_label[uid] = self._uid_label.get(uid) or valid
        self._next_id_val = int(ids.max()) + 1

    # ------------------------------------------------------------------ #
    #  In-memory primitives (call with lock held)
    # ------------------------------------------------------------------ #
    def _validate_emb_dim(self, emb: np.ndarray) -> np.ndarray:
        emb = _unit(emb)
        if emb.shape[-1] != self.expected_dim:
            raise ValueError(
                f"Embedding dim mismatch: got {emb.shape[-1]}-d, expected {self.expected_dim}-d "
                f"for table '{self.table_name}'."
            )
        return emb

    def _append_mem(self, uid: int, emb: np.ndarray, thumb_b64: str, row_uid: str) -> np.ndarray:
        emb = self._validate_emb_dim(emb)
        if self._n == self._embs.shape[0]:
            cap  = max(1024, self._n * 2)
            embs = np.empty((cap, self.expected_dim), np.float32)
            ids  = np.empty(cap, np.int32)
            if self._n:
                embs[:self._n] = self._embs[:self._n]
                ids[:self._n]  = self._ids[:self._n]
            self._embs, self._ids = embs, ids
        self._embs[self._n] = emb
        self._ids[self._n]  = uid
        self._thumbs.append(thumb_b64)
        self._row_uids.append(row_uid)
        self._n += 1
        self._counts[uid] += 1
        self._next_id_val = max(self._next_id_val, uid + 1)
        return emb

    def _compact_mem(self, keep_mask: np.ndarray) -> None:
        """Compact parallel RAM arrays using boolean `keep_mask` of length `self._n`."""
        new_n = int(keep_mask.sum())
        if new_n > 0:
            self._embs[:new_n] = self._embs[:self._n][keep_mask]
            self._ids[:new_n]  = self._ids[:self._n][keep_mask]
        self._thumbs   = [t for t, k in zip(self._thumbs, keep_mask) if k]
        self._row_uids = [r for r, k in zip(self._row_uids, keep_mask) if k]
        self._n        = new_n
        self._counts   = Counter(self._ids[:self._n].tolist()) if new_n > 0 else Counter()
        empty_uids     = [u for u in self._uid_label if self._counts.get(u, 0) == 0]
        for u in empty_uids:
            self._uid_label.pop(u, None)

    def _score_track_unlocked(
        self,
        q_embs: np.ndarray,
        top_k_per_uid: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Scores query crops (Q, D) against every stored UID using the mean of the
        top-k closest stored crops per UID (no L2-normalised centroid inflation).

        Returns:
            uid_vals:      (U,) int32 sorted unique UIDs
            median_scores: (U,) float32 median across query crops per UID
            per_uid:       (Q, U) float32 top-k mean similarity per crop & UID
        """
        k_req = max(1, int(self.top_k_per_uid if top_k_per_uid is None else top_k_per_uid))
        sims = q_embs @ self._embs[:self._n].T
        ids = self._ids[:self._n]
        uid_vals = np.unique(ids)
        per_uid = np.empty((len(q_embs), len(uid_vals)), dtype=np.float32)

        for j, u in enumerate(uid_vals):
            cols = sims[:, ids == u]
            n_cols = cols.shape[1]
            k = min(k_req, n_cols)
            if n_cols == 1:
                per_uid[:, j] = cols[:, 0]
            elif k == 1:
                per_uid[:, j] = cols.max(axis=1)
            elif k == n_cols:
                per_uid[:, j] = cols.mean(axis=1)
            else:
                topk = np.partition(cols, -k, axis=1)[:, -k:]
                per_uid[:, j] = topk.mean(axis=1)

        median_scores = np.median(per_uid, axis=0).astype(np.float32)
        return uid_vals, median_scores, per_uid

    # ------------------------------------------------------------------ #
    #  Write-behind
    # ------------------------------------------------------------------ #
    def _enqueue(self, op: tuple) -> None:
        with self._lock:
            if self._defer_depth:
                self._deferred.append(op)
            else:
                self._ops.put(op)

    @contextmanager
    def defer_writes(self):
        """No DB I/O at all inside this block; everything is released as one batch on exit."""
        with self._lock:
            self._defer_depth += 1
        try:
            yield
        finally:
            with self._lock:
                self._defer_depth -= 1
                if self._defer_depth == 0:
                    for op in self._deferred:
                        self._ops.put(op)
                    self._deferred.clear()

    def flush(self) -> None:
        """Block until every queued write has hit disk (also runs at interpreter exit)."""
        with self._lock:
            for op in self._deferred:
                self._ops.put(op)
            self._deferred.clear()
        self._ops.join()

    def _writer_loop(self) -> None:
        while True:
            batch = [self._ops.get()]
            try:
                while True:
                    batch.append(self._ops.get_nowait())
            except queue.Empty:
                pass
            try:
                self._apply(batch)
            except Exception as exc:
                print(f"[db] background write failed: {exc!r}")
            finally:
                for _ in batch:
                    self._ops.task_done()

    def _apply(self, ops: list[tuple]) -> None:
        pending: list[dict] = []

        def flush_adds() -> None:
            if pending:
                self._write_rows(pending)
                pending.clear()

        for op in ops:
            kind = op[0]
            if kind == "add":
                pending.append(op[1])
                continue
            flush_adds()
            if self.table is None:
                continue
            if kind == "relabel":
                _, uid, label = op
                self.table.update(where=f"id = {int(uid)}", values={"label": label})
            elif kind == "merge":
                _, src, dst, label = op
                self.table.update(where=f"id = {int(dst)}", values={"label": label})
                self.table.update(where=f"id = {int(src)}", values={"id": int(dst), "label": label})
            elif kind == "delete_identity":
                _, uid = op
                self.table.delete(f"id = {int(uid)}")
            elif kind == "delete_row":
                _, row_uid = op
                self.table.delete(f"row_uid = '{row_uid}'")
        flush_adds()

    def _write_rows(self, recs: list[dict]) -> None:
        rows = [
            {
                "id":        int(r["id"]),
                "label":     r["label"],
                "thumbnail": r["thumb_b64"],
                "embedding": r["emb"].astype(np.float32).tolist(),
                "row_uid":   r["row_uid"],
            }
            for r in recs
        ]
        if self.table is None:
            dim = len(rows[0]["embedding"])
            schema = pa.schema([
                pa.field("id",        pa.int32()),
                pa.field("label",     pa.string()),
                pa.field("thumbnail", pa.string()),
                pa.field("embedding", pa.list_(pa.float32(), dim)),
                pa.field("row_uid",   pa.string()),
            ])
            self.table = self.db.create_table(self.table_name, data=rows, schema=schema)
            self._write_meta(dim)
        else:
            self.table.add(rows)

    # ------------------------------------------------------------------ #
    #  Reads (RAM only)
    # ------------------------------------------------------------------ #
    def get_embedding_count(self, uid: int) -> int:
        with self._lock:
            return int(self._counts.get(uid, 0))

    def get_label(self, uid: int) -> str | None:
        with self._lock:
            return self._uid_label.get(uid)

    def get_ui_options(self) -> list[str]:
        with self._lock:
            return sorted({l for l in self._uid_label.values() if l and l.strip()})

    def list_identities(self) -> list[dict]:
        """Returns sorted summary dicts for all identities in RAM."""
        with self._lock:
            return [
                {
                    "uid":   int(uid),
                    "label": self._uid_label.get(uid),
                    "count": int(self._counts.get(uid, 0)),
                }
                for uid in sorted(self._uid_label.keys())
            ]

    def get_identity_images(self, uid: int) -> list[tuple[str, Image.Image]]:
        """Returns [(row_uid, PIL.Image), ...] for all stored crops of `uid`."""
        with self._lock:
            if self._n == 0 or uid not in self._uid_label:
                return []
            indices = np.flatnonzero(self._ids[:self._n] == int(uid)).tolist()
            pairs = [(self._row_uids[i], self._thumbs[i]) for i in indices if self._thumbs[i]]
        return [(ruid, b64_to_img(b64)) for ruid, b64 in pairs]

    def get_max_sims(self, uid: int, embs: np.ndarray) -> np.ndarray:
        """Per-crop max cosine similarity against all stored embeddings of `uid`."""
        embs = self._validate_emb_dim(np.atleast_2d(np.asarray(embs, dtype=np.float32)))
        with self._lock:
            if self._n == 0 or len(embs) == 0:
                return np.full(len(embs), -1.0, dtype=np.float32)
            mask = self._ids[:self._n] == int(uid)
            if not np.any(mask):
                return np.full(len(embs), -1.0, dtype=np.float32)
            return (embs @ self._embs[:self._n][mask].T).max(axis=1)

    def search(
        self,
        emb: np.ndarray,
        exclude_uids: set[int] | list[int] | None = None,
    ) -> tuple[int | None, str | None, float | None]:
        """Single-query search with strict confident / majority-vote uncertain + margin checks."""
        q_emb = self._validate_emb_dim(emb)
        with self._lock:
            if self._n == 0:
                return None, None, None

            thr_conf = self.threshold_confident
            thr_unc  = self.threshold_uncertain
            margin   = self.min_margin

            sims = self._embs[:self._n] @ q_emb
            ids  = self._ids[:self._n]
            if exclude_uids:
                sims = np.where(np.isin(ids, list(exclude_uids)), -np.inf, sims)

            valid_idx = np.flatnonzero(np.isfinite(sims))
            if valid_idx.size == 0:
                return None, None, None

            valid_ids = ids[valid_idx]
            valid_sims = sims[valid_idx]
            uid_vals, inv = np.unique(valid_ids, return_inverse=True)
            uid_best = np.full(len(uid_vals), -np.inf, dtype=np.float32)
            np.maximum.at(uid_best, inv, valid_sims)

            order = np.argsort(-uid_best)
            best_uid = int(uid_vals[order[0]])
            best_sim = float(uid_best[order[0]])
            second_sim = float(uid_best[order[1]]) if len(order) > 1 else None

            if best_sim >= thr_conf:
                if second_sim is not None and (best_sim - second_sim) < margin:
                    return None, None, best_sim
                return best_uid, self._uid_label.get(best_uid), best_sim
            if best_sim < thr_unc:
                return None, None, best_sim

            k   = min(TOP_K_VOTE, sims.size)
            top = np.argpartition(-sims, k - 1)[:k]
            top = top[np.argsort(-sims[top])]
            cand = [i for i in top if np.isfinite(sims[i]) and sims[i] >= thr_unc]
            if not cand:
                return None, None, best_sim

            votes = Counter(int(ids[i]) for i in cand)
            top_votes = votes.most_common(2)
            winner, win_votes = top_votes[0]
            runner_votes = top_votes[1][1] if len(top_votes) > 1 else 0

            if win_votes < MIN_VOTES_UNCERTAIN or win_votes <= runner_votes:
                return None, None, best_sim
            if self._counts[winner] < MIN_EMBEDDINGS_UNCERTAIN:
                return None, None, best_sim

            winner_pos = int(np.searchsorted(uid_vals, winner))
            winner_sim = float(uid_best[winner_pos])
            other_best = float(np.delete(uid_best, winner_pos).max()) if len(uid_vals) > 1 else None
            if other_best is not None and (winner_sim - other_best) < margin:
                return None, None, best_sim

            return winner, self._uid_label.get(winner), winner_sim

    def match_batch(
        self,
        embs: np.ndarray,
        threshold: float | None = None,
        exclude_uids: set[int] | None = None,
        min_margin: float | None = None,
    ) -> list[tuple[int | None, str | None, float | None]]:
        """
        Batched matching with a one-to-one constraint and runner-up margin gating
        (a UID can be given to at most one query, and never to a UID in `exclude_uids`).
        """
        q = len(embs)
        if q == 0:
            return []
        q_embs = self._validate_emb_dim(np.atleast_2d(embs))
        with self._lock:
            if self._n == 0:
                return [(None, None, None)] * q

            thr = self.threshold_confident if threshold is None else float(threshold)
            margin = self.min_margin if min_margin is None else float(min_margin)

            sims = q_embs @ self._embs[:self._n].T
            ids  = self._ids[:self._n]
            if exclude_uids:
                sims[:, np.isin(ids, list(exclude_uids))] = -np.inf

            uid_vals = np.unique(ids)
            per_uid = np.full((q, len(uid_vals)), -np.inf, dtype=np.float32)
            for j, u in enumerate(uid_vals):
                per_uid[:, j] = sims[:, ids == u].max(axis=1)

            best = per_uid.max(axis=1)
            ambiguous = np.zeros(q, dtype=bool)
            if margin > 0.0 and len(uid_vals) > 1:
                top2 = np.partition(per_uid, -2, axis=1)[:, -2:]
                ambiguous = np.isfinite(top2[:, 0]) & ((top2[:, 1] - top2[:, 0]) < margin)

            valid = per_uid >= thr
            if np.any(ambiguous):
                valid[ambiguous, :] = False

            qi, uj = np.nonzero(valid)
            pairs = sorted(
                zip(per_uid[qi, uj].tolist(), qi.tolist(), uid_vals[uj].tolist()),
                reverse=True,
            )

            out: list = [None] * q
            used_u: set[int] = set()
            for sim, i, uid in pairs:
                uid = int(uid)
                if out[i] is None and uid not in used_u:
                    out[i] = (uid, self._uid_label.get(uid), float(sim))
                    used_u.add(uid)
            return [
                o if o is not None else (None, None, float(best[i]) if np.isfinite(best[i]) else None)
                for i, o in enumerate(out)
            ]

    def score_track(
        self,
        embs: np.ndarray,
        exclude_uids: set[int] | None = None,
        top_k_per_uid: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Scores ONE track (several crops of the same character) against the current frozen
        gallery using top-k crop-to-gallery similarity (no L2-normalised centroid inflation).
        """
        if len(embs) == 0:
            return (
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float32),
                np.empty((0, 0), dtype=np.float32),
            )
        q_embs = self._validate_emb_dim(np.atleast_2d(np.asarray(embs, dtype=np.float32)))
        with self._lock:
            if self._n == 0:
                return (
                    np.empty(0, dtype=np.int32),
                    np.empty(0, dtype=np.float32),
                    np.empty((len(q_embs), 0), dtype=np.float32),
                )
            uid_vals, median_scores, per_uid = self._score_track_unlocked(q_embs, top_k_per_uid)
            if exclude_uids:
                keep = ~np.isin(uid_vals, list(exclude_uids))
                uid_vals = uid_vals[keep]
                median_scores = median_scores[keep]
                per_uid = per_uid[:, keep]
            return uid_vals.copy(), median_scores.copy(), per_uid.copy()

    def match_track(
        self,
        embs: np.ndarray,
        threshold: float | None = None,
        exclude_uids: set[int] | None = None,
        min_crop_sim: float | None = None,
        min_margin: float | None = None,
        top_k_per_uid: int | None = None,
    ) -> tuple[int | None, str | None, float | None, np.ndarray | None]:
        """
        Matches ONE tracker ID (several crops of the same character) against the gallery
        using top-k crop-to-gallery cosine similarity, median aggregation across query crops,
        per-crop floor, and runner-up margin gating.
        """
        if len(embs) == 0:
            return None, None, None, None
        q_embs = self._validate_emb_dim(np.atleast_2d(np.asarray(embs, dtype=np.float32)))
        with self._lock:
            if self._n == 0:
                return None, None, None, None

            thr = self.threshold_confident if threshold is None else float(threshold)
            crop_floor = self.min_crop_sim if min_crop_sim is None else float(min_crop_sim)
            margin = self.min_margin if min_margin is None else float(min_margin)

            uid_vals, scores, per_uid = self._score_track_unlocked(q_embs, top_k_per_uid)
            if exclude_uids:
                valid = np.flatnonzero(~np.isin(uid_vals, list(exclude_uids)))
                if valid.size == 0:
                    return None, None, None, None
            else:
                valid = np.arange(len(uid_vals))

            order = np.argsort(-scores[valid])
            j_best = int(valid[order[0]])
            best = float(scores[j_best])
            if best < thr:
                return None, None, best, None

            if order.size > 1:
                second = float(scores[valid[order[1]]])
                if (best - second) < margin:
                    return None, None, best, None

            crop_sims = per_uid[:, j_best]
            if float(crop_sims.min()) < crop_floor:
                return None, None, best, None

            uid = int(uid_vals[j_best])
            return uid, self._uid_label.get(uid), best, crop_sims.copy()

    # ------------------------------------------------------------------ #
    #  Writes & Management (RAM now, disk later)
    # ------------------------------------------------------------------ #
    def create_identity(self, emb: np.ndarray, thumbnail: Image.Image) -> int:
        thumb_b64 = img_to_b64(_shrink(thumbnail))
        row_uid   = uuid.uuid4().hex
        with self._lock:
            uid = self._next_id_val
            self._uid_label[uid] = None
            e = self._append_mem(uid, emb, thumb_b64, row_uid)
            self._enqueue(("add", {
                "id": uid, "label": None, "emb": e,
                "thumb_b64": thumb_b64, "row_uid": row_uid,
            }))
            return uid

    def add_embedding(self, uid: int, emb: np.ndarray, thumbnail: Image.Image) -> None:
        thumb_b64 = img_to_b64(_shrink(thumbnail))
        row_uid   = uuid.uuid4().hex
        with self._lock:
            if uid not in self._uid_label:
                return
            e = self._append_mem(uid, emb, thumb_b64, row_uid)
            self._enqueue(("add", {
                "id": uid, "label": self._uid_label[uid], "emb": e,
                "thumb_b64": thumb_b64, "row_uid": row_uid,
            }))

    def assign_label_and_merge(self, source_uid: int, new_label: str) -> tuple[int, int | None]:
        """Sets the label of `source_uid`; merges into smaller id on label collision."""
        label = (new_label or "").strip()
        with self._lock:
            if not label or source_uid not in self._uid_label:
                return source_uid, None

            other = next((u for u, l in self._uid_label.items() if l == label and u != source_uid), None)
            if other is None:
                self._uid_label[source_uid] = label
                self._enqueue(("relabel", source_uid, label))
                return source_uid, None

            keep, drop = min(source_uid, other), max(source_uid, other)
            self._ids[:self._n][self._ids[:self._n] == drop] = keep
            self._counts[keep] += self._counts.pop(drop, 0)
            self._uid_label.pop(drop, None)
            self._uid_label[keep] = label
            self._enqueue(("merge", drop, keep, label))
            return keep, drop

    def rename_identity(self, uid: int, new_label: str | None) -> tuple[bool, str]:
        """Updates or clears the label of `uid` without silently merging another identity."""
        clean = (new_label or "").strip() or None
        with self._lock:
            if uid not in self._uid_label:
                return False, f"ID {uid} does not exist."
            if clean is not None:
                conflict = next((u for u, l in self._uid_label.items() if l == clean and u != uid), None)
                if conflict is not None:
                    return (
                        False,
                        f"Label **'{clean}'** is already assigned to **ID {conflict}**. "
                        "Use **Merge Identities** below to combine them.",
                    )
            self._uid_label[uid] = clean
            self._enqueue(("relabel", uid, clean))
            if clean:
                return True, f"✓ Updated label for **ID {uid}** to **'{clean}'**."
            return True, f"✓ Cleared label for **ID {uid}** (now unlabeled)."

    def merge_identities(self, source_uid: int, target_uid: int) -> tuple[bool, str]:
        """Merges all embeddings of `source_uid` into `target_uid`."""
        with self._lock:
            if source_uid not in self._uid_label or target_uid not in self._uid_label:
                return False, "Select valid source and target identities to merge."
            if source_uid == target_uid:
                return False, "Cannot merge an identity into itself."

            moved = int(self._counts.get(source_uid, 0))
            final_label = self._uid_label.get(target_uid) or self._uid_label.get(source_uid)

            if self._n > 0:
                self._ids[:self._n][self._ids[:self._n] == source_uid] = target_uid
            self._counts[target_uid] += self._counts.pop(source_uid, 0)
            self._uid_label.pop(source_uid, None)
            self._uid_label[target_uid] = final_label
            self._enqueue(("merge", source_uid, target_uid, final_label))

            lbl_txt = f" ('{final_label}')" if final_label else ""
            return (
                True,
                f"✓ Merged **ID {source_uid}** ({moved} image(s)) into **ID {target_uid}{lbl_txt}** "
                f"(now {self._counts[target_uid]} total).",
            )

    def delete_identity(self, uid: int) -> int:
        """Deletes `uid` and all of its stored embeddings/thumbnails."""
        with self._lock:
            if uid not in self._uid_label:
                return 0
            removed = int(self._counts.get(uid, 0))
            if self._n > 0:
                keep_mask = self._ids[:self._n] != int(uid)
                self._compact_mem(keep_mask)
            self._uid_label.pop(uid, None)
            self._enqueue(("delete_identity", int(uid)))
            return removed

    def delete_image(self, row_uid: str) -> tuple[bool, int | None, bool]:
        """
        Deletes a single stored embedding/thumbnail by `row_uid`.
        Returns (deleted, affected_uid, identity_was_also_removed).
        """
        with self._lock:
            try:
                idx = self._row_uids.index(row_uid)
            except ValueError:
                return False, None, False

            uid = int(self._ids[idx])
            keep_mask = np.ones(self._n, dtype=bool)
            keep_mask[idx] = False
            self._compact_mem(keep_mask)
            self._enqueue(("delete_row", row_uid))

            id_removed = uid not in self._uid_label
            return True, uid, id_removed