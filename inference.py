from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import database as db_cfg
from model import run_detector, run_embedder_batch


def _get_font(size: int = 16):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _display_name(det: dict, key: str) -> str:
    if det.get("name"):
        return det["name"]
    if det.get("uid"):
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


def finalize_detection(
    original_image: Image.Image,
    boxes: np.ndarray,
    scores: np.ndarray,
    embeddings: np.ndarray,
    db,
    session_det: dict,
    embedder_threshold: float | None = None,
) -> tuple[Image.Image | None, list, str, dict]:
    """CPU-side DB matching and annotation (runs in main Gradio process outside @spaces.GPU)."""
    if original_image is None:
        return None, [], "Upload an image first.", session_det

    if embedder_threshold is not None and hasattr(db, "apply_model_threshold"):
        db.apply_model_threshold(embedder_threshold)

    if len(boxes) == 0:
        return original_image.copy(), [], "No characters detected.", {}

    thr_conf = float(getattr(db, "threshold_confident", db_cfg.THRESHOLD_CONFIDENT))
    thr_unc = float(getattr(db, "threshold_uncertain", db_cfg.THRESHOLD_UNCERTAIN))

    crops = [original_image.crop(tuple(float(v) for v in b)) for b in boxes]
    new_session: dict = {}
    for idx, (box, score, crop, emb) in enumerate(zip(boxes, scores, crops, embeddings)):
        uid, name, sim = db.search(emb)
        new_session[f"Detection_{idx}"] = {
            "emb":           emb,
            "thumbnail":     crop,
            "bbox":          [float(v) for v in box],
            "uid":           uid,
            "name":          name,
            "similarity":    sim,
            "score":         float(score),
            "is_known":      uid is not None,
            "saved":         False,
            "thr_confident": thr_conf,
            "thr_uncertain": thr_unc,
        }

    draw_image, options = _render(original_image, new_session)
    return draw_image, options, f"{len(options)} character(s) detected.", new_session


def perform_detection(
    original_image: Image.Image,
    detector,
    embedder_session,
    db,
    session_det: dict,
) -> tuple[Image.Image | None, list, str, dict]:
    if original_image is None:
        return None, [], "Upload an image first.", session_det

    boxes, scores, _ = run_detector(detector, original_image)
    if len(boxes) == 0:
        return original_image.copy(), [], "No characters detected.", {}

    crops = [original_image.crop(tuple(float(v) for v in b)) for b in boxes]
    embeddings = run_embedder_batch(embedder_session, crops)
    embedder_threshold = getattr(embedder_session, "threshold", None)
    return finalize_detection(
        original_image, boxes, scores, embeddings, db, session_det,
        embedder_threshold=embedder_threshold,
    )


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
    thr_conf = float(det.get("thr_confident", db_cfg.THRESHOLD_CONFIDENT))
    thr_unc = float(det.get("thr_uncertain", db_cfg.THRESHOLD_UNCERTAIN))

    if det["is_known"]:
        zone = (
            "confident"
            if det["similarity"] is not None and det["similarity"] >= thr_conf
            else "uncertain (voted)"
        )
        metrics = (
            f"**Matched ID {det['uid']}** *(zone: {zone})* — "
            f"Confidence: {score_pct}% | Similarity: {sim_val} | "
            f"Threshold: ≥{thr_conf:.3f} confident / "
            f"≥{thr_unc:.3f}+{db_cfg.MIN_EMBEDDINGS_UNCERTAIN} embs uncertain"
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