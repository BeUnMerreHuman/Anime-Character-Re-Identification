from __future__ import annotations

import spaces
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from model import _DETECTORS, _EMBEDDERS, _get_pool
from database import THRESHOLD_CONFIDENT, THRESHOLD_UNCERTAIN, MIN_EMBEDDINGS_UNCERTAIN

_DETECT_EMBED_GPU_DURATION = 30 


def _get_font(size: int = 16):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _display_name(det: dict, key: str) -> str:
    if det.get("name"):
        return det["name"]
    if det.get("uid") is not None:
        return f"ID: {det['uid']}"
    return f"ID: New_{key.rsplit('_', 1)[-1]}"


def _render(original_image: Image.Image, session_det: dict) -> tuple[Image.Image, list]:
    draw_image = original_image.copy()
    draw = ImageDraw.Draw(draw_image, "RGBA")
    font = _get_font(14)
    options = []

    for key, det in session_det.items():
        x1, y1, x2, y2 = det["bbox"]
        name = _display_name(det, key)
        options.append((f"{name} ({key})", key))

        color = (0, 220, 80) if det["is_known"] else (220, 50, 50)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1 + 4, max(y1 - 18, 0)), f"{name}  {det['score']:.2f}", fill=color, font=font)

    return draw_image, options


def _detect_and_embed_core(
    rgb_np: np.ndarray,
    detector,
    embedder,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run detection + batched embedding synchronously with no DB access."""
    rgb_pil = Image.fromarray(rgb_np)
    boxes, scores, _ = detector._predict_on_device(rgb_pil)
    if len(boxes) == 0:
        return boxes, scores, np.empty((0, 0), np.float32)

    crops = [rgb_pil.crop(tuple(float(v) for v in b)) for b in boxes]
    prepped = list(_get_pool().map(embedder._prep_crop, crops))
    stacked_np = torch.stack(prepped).numpy()
    del prepped, crops

    embeddings = embedder._forward_on_device(stacked_np)
    return boxes, scores, embeddings


@spaces.GPU(duration=_DETECT_EMBED_GPU_DURATION)
def _detect_and_embed_gpu(
    rgb_np: np.ndarray,
    detector_key: str,
    embedder_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    return _detect_and_embed_core(
        rgb_np,
        _DETECTORS[detector_key],
        _EMBEDDERS[embedder_key],
    )


def perform_detection(
    original_image: Image.Image,
    detector,
    embedder_session,
    db,
    session_det: dict,
) -> tuple[Image.Image | None, list, str, dict]:
    if original_image is None:
        return None, [], "Upload an image first.", session_det

    # Convert to RGB NumPy on CPU before entering ZeroGPU
    rgb_pil = original_image.convert("RGB")
    rgb_np = np.ascontiguousarray(np.asarray(rgb_pil, dtype=np.uint8))

    use_gpu = str(detector.device) != "cpu" or str(embedder_session.device) != "cpu"
    if use_gpu:
        boxes, scores, embeddings = _detect_and_embed_gpu(
            rgb_np,
            detector._key,
            embedder_session._key,
        )
    else:
        boxes, scores, embeddings = _detect_and_embed_core(
            rgb_np,
            detector,
            embedder_session,
        )

    if len(boxes) == 0:
        return original_image.copy(), [], "No characters detected.", {}

    # Cropping thumbnails, LanceDB search, and annotation stay strictly on CPU
    crops = [rgb_pil.crop(tuple(float(v) for v in b)) for b in boxes]
    new_session: dict = {}
    for idx, (box, score, crop, emb) in enumerate(zip(boxes, scores, crops, embeddings)):
        uid, name, sim = db.search(emb)
        new_session[f"Detection_{idx}"] = {
            "emb":        emb,
            "thumbnail":  crop,
            "bbox":       [float(v) for v in box],
            "uid":        uid,
            "name":       name,
            "similarity": sim,
            "score":      float(score),
            "is_known":   uid is not None,
            "saved":      False,
        }

    draw_image, options = _render(original_image, new_session)
    return draw_image, options, f"{len(options)} character(s) detected.", new_session


def redraw_image_from_state(original_image: Image.Image, session_det: dict) -> tuple[Image.Image, list]:
    if original_image is None or not session_det:
        return original_image, []
    return _render(original_image, session_det)


def get_detection_metrics(choice_key: str, session_det: dict) -> tuple[str | None, Image.Image | None]:
    if not choice_key:
        return None, None
    det = session_det.get(choice_key)
    if not det:
        return None, None

    score_pct = int(det["score"] * 100)
    sim_val = f"{det['similarity']:.3f}" if det["similarity"] is not None else "N/A"

    if det["is_known"]:
        zone = (
            "confident"
            if det["similarity"] is not None and det["similarity"] >= THRESHOLD_CONFIDENT
            else "uncertain (voted)"
        )
        metrics = (
            f"**Matched ID {det['uid']}** *(zone: {zone})* — "
            f"Confidence: {score_pct}% | Similarity: {sim_val} | "
            f"Threshold: ≥{THRESHOLD_CONFIDENT} confident / "
            f"≥{THRESHOLD_UNCERTAIN}+{MIN_EMBEDDINGS_UNCERTAIN} embs uncertain"
        )
    else:
        metrics = f"**No Match (New Character)** — Confidence: {score_pct}% | Best Similarity: {sim_val}"
    return metrics, det.get("thumbnail")


def assign_identity(choice_key: str, session_det: dict, db) -> tuple[str, dict, bool]:
    if not choice_key:
        return "Select a detection first.", session_det, False
    det = session_det.get(choice_key)
    if not det:
        return "Invalid selection.", session_det, False

    uid = db.create_identity(det["emb"], det["thumbnail"])
    det.update({"uid": uid, "is_known": True, "name": None, "saved": True})
    return f"✓ Assigned new ID {uid} to this detection.", session_det, True


def save_and_update_label(choice_key: str, session_det: dict, db, new_label: str) -> tuple[str, dict, bool]:
    if not choice_key:
        return "Select a detection first.", session_det, False
    det = session_det.get(choice_key)
    if not det:
        return "Invalid selection.", session_det, False

    if not det["is_known"]:
        uid = db.create_identity(det["emb"], det["thumbnail"])
        det.update({"uid": uid, "is_known": True, "saved": True})
        msg = f"✓ Created new ID {uid}."
    else:
        uid = det["uid"]
        if not det.get("saved"):
            db.add_embedding(uid, det["emb"], det["thumbnail"])
            det["saved"] = True
        msg = f"✓ Updated embeddings for ID {uid} ({db.get_embedding_count(uid)} total)."

    label = (new_label or "").strip()
    if label:
        final_uid, merged_away = db.assign_label_and_merge(uid, label)
        affected = {u for u in (uid, merged_away) if u is not None}
        for d in session_det.values():
            if d.get("uid") in affected:
                d["uid"], d["name"] = final_uid, label
        msg += f" Label set to '{label}'."
        if merged_away is not None:
            msg += f" Merged into ID {final_uid}."

    return msg, session_det, True