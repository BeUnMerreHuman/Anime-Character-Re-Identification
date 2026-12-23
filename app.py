import spaces

import os
import time

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageOps

import inference
import video_inference
from database import PersonDatabase
from model import _DETECTORS, _EMBEDDERS, load_pipeline


print("Initialising pipeline (CPU) …")
detector, embedder_session = load_pipeline()
DETECTOR_KEY = detector._key
EMBEDDER_KEY = embedder_session._key
db = PersonDatabase()
print("Ready.")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
VIDEO_HINT = "Upload a video and click **Run Detection** to process it frame-by-frame."
NO_METRICS = "Select a detection to see metrics."


def _count_label(n: int) -> str:
    return f"**Total Detections:** {n}"


def _media_kind(path):
    if not path:
        return None
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXTS:
        return "image"
    if ext in VIDEO_EXTS:
        return "video"
    return None


def _load_image(path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


# --------------------------------------------------------------------------- #
#  Single upload: decide image vs video, show matching preview / panels
# --------------------------------------------------------------------------- #
def on_file_change(path):
    """-> img_out, vid_out, review_col, vid_col, dd, count, metrics, thumb, status, session, orig, vid_status"""
    kind = _media_kind(path)
    blank_dd = gr.update(choices=[], value=None)

    if kind == "video":
        return (
            gr.update(value=None, visible=False), gr.update(value=path, visible=True),
            gr.update(visible=False), gr.update(visible=True),
            blank_dd, _count_label(0), NO_METRICS, None, "", {}, None, VIDEO_HINT,
        )

    if kind == "image":
        img = _load_image(path)
        return (
            gr.update(value=img, visible=True), gr.update(value=None, visible=False),
            gr.update(visible=True), gr.update(visible=False),
            blank_dd, _count_label(0), NO_METRICS, None, "", {}, img, VIDEO_HINT,
        )

    if path:
        gr.Warning("Unsupported file type. Upload an image or a video.")
    return (
        gr.update(value=None, visible=True), gr.update(value=None, visible=False),
        gr.update(visible=True), gr.update(visible=False),
        blank_dd, _count_label(0), NO_METRICS, None, "", {}, None, VIDEO_HINT,
    )


# --------------------------------------------------------------------------- #
#  Run pipeline: CPU prepare -> ZeroGPU inference -> CPU DB & rendering
# --------------------------------------------------------------------------- #
def on_run_prepare(path, orig_image, blur_thr):
    """CPU pre-flight: validate input and build a picklable payload before acquiring ZeroGPU."""
    kind = _media_kind(path)
    if kind is None:
        raise gr.Error("Upload an image or a video first.")

    if kind == "image":
        if orig_image is None:
            orig_image = _load_image(path)
        rgb_np = np.ascontiguousarray(np.asarray(orig_image.convert("RGB"), dtype=np.uint8))
        job = {"kind": "image", "rgb_np": rgb_np}
        return orig_image, job, gr.update(interactive=False), "Running detection on GPU…", gr.update()

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise gr.Error(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    job = {
        "kind": "video",
        "path": path,
        "blur_thr": float(blur_thr),
        "fps": float(fps),
        "total_frames": int(total_frames),
    }
    return (
        orig_image,
        job,
        gr.update(interactive=False),
        gr.update(),
        "Tracking and embedding on GPU…",
    )


def _estimate_run_duration(gpu_job) -> int:
    if not gpu_job:
        return 15
    if gpu_job.get("kind") == "image":
        return inference._DETECT_EMBED_GPU_DURATION
    return video_inference._estimate_gpu_duration(
        gpu_job["path"],
        DETECTOR_KEY,
        EMBEDDER_KEY,
        gpu_job["blur_thr"],
        gpu_job["total_frames"],
        gpu_job["fps"],
    )


@spaces.GPU(duration=_estimate_run_duration)
def on_run_gpu(gpu_job):
    """Bound directly to demo so ZeroGPU's startup scan registers it."""
    if DETECTOR_KEY not in _DETECTORS:
        raise KeyError(
            f"Detector '{DETECTOR_KEY}' not found in ZeroGPU worker. "
            "Ensure load_pipeline() runs at module level before demo.launch()."
        )
    if EMBEDDER_KEY not in _EMBEDDERS:
        raise KeyError(
            f"Embedder '{EMBEDDER_KEY}' not found in ZeroGPU worker. "
            "Ensure load_pipeline() runs at module level before demo.launch()."
        )

    det = _DETECTORS[DETECTOR_KEY]
    emb = _EMBEDDERS[EMBEDDER_KEY]
    t0 = time.perf_counter()

    if gpu_job["kind"] == "image":
        boxes, scores, embeddings = inference._detect_and_embed_core(
            gpu_job["rgb_np"], det, emb
        )
        return {
            "kind": "image",
            "boxes": boxes,
            "scores": scores,
            "embeddings": embeddings,
            "gpu_seconds": time.perf_counter() - t0,
        }

    all_track_keys, frame_keys, frame_boxes, covis, closed_records, n_embedded = (
        video_inference._track_and_embed_core(
            gpu_job["path"], det, emb, gpu_job["blur_thr"]
        )
    )
    return {
        "kind": "video",
        "path": gpu_job["path"],
        "fps": gpu_job["fps"],
        "all_track_keys": all_track_keys,
        "frame_keys": frame_keys,
        "frame_boxes": frame_boxes,
        "covis": covis,
        "closed_records": closed_records,
        "n_embedded": n_embedded,
        "gpu_seconds": time.perf_counter() - t0,
    }


def on_run_gpu_failure(gpu_job):
    kind = (gpu_job or {}).get("kind")
    img_status = "GPU step failed. See error message above and try again." if kind == "image" else gr.update()
    vid_status = "GPU step failed. See error message above and try again." if kind == "video" else gr.update()
    return None, None, gr.update(interactive=True), img_status, vid_status


def on_run_postprocess(gpu_result, orig_image, progress=gr.Progress()):
    """CPU post-step: LanceDB matching/writes, thumbnail crops, drawing, and FFmpeg encoding."""
    keep = gr.update()
    if not gpu_result:
        return keep, keep, keep, keep, keep, keep, keep, None, None

    if gpu_result["kind"] == "image":
        boxes = gpu_result["boxes"]
        scores = gpu_result["scores"]
        embeddings = gpu_result["embeddings"]
        if len(boxes) == 0:
            return (
                orig_image.copy(), keep,
                gr.update(choices=[], value=None), _count_label(0),
                "No characters detected.", {}, keep,
                None, None,
            )

        rgb_pil = orig_image.convert("RGB")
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

        draw_image, options = inference._render(orig_image, new_session)
        first = options[0][1] if options else None
        status = f"{len(options)} character(s) detected. (GPU: {gpu_result['gpu_seconds']:.2f}s)"
        return (
            draw_image, keep,
            gr.update(choices=options, value=first), _count_label(len(options)),
            status, new_session, keep,
            None, None,
        )

    # ---- video ----
    path = gpu_result["path"]
    fps = gpu_result["fps"]
    frame_keys = gpu_result["frame_keys"]
    frame_boxes = gpu_result["frame_boxes"]
    covis = gpu_result["covis"]
    closed_records = gpu_result["closed_records"]
    all_track_keys = gpu_result["all_track_keys"]
    n_embedded = gpu_result["n_embedded"]
    gpu_s = gpu_result["gpu_seconds"]

    def report(frac: float, msg: str, lo: float = 0.0, hi: float = 1.0) -> None:
        progress(min(lo + (hi - lo) * frac, 0.99), desc=msg)

    t1 = time.perf_counter()
    key_info, uid_info = video_inference._identify_tracks_cpu(
        db, covis, closed_records,
        lambda f, m: report(f, m, 0.0, 0.25),
    )
    t2 = time.perf_counter()

    out_path = video_inference._build_output_path(path)
    encoder = video_inference._render(
        path, out_path, fps, frame_keys, frame_boxes, key_info,
        lambda f, m: report(f, m, 0.25, 1.0),
    )
    t3 = time.perf_counter()
    progress(1.0, desc="Done")

    frames = len(frame_keys)
    db_s = t2 - t1
    render_s = t3 - t2
    total_s = gpu_s + db_s + render_s
    status = (
        "✓ **Video processing complete.**\n\n"
        f"- Identities in this video: **{len(uid_info)}**\n"
        f"- Frames: {frames} in {total_s:.1f}s (**{frames / total_s if total_s > 0 else 0.0:.1f} FPS**)\n"
        f"- Tracks: {len(all_track_keys)} ({len(key_info)} identified) · "
        f"crops embedded: {n_embedded} (best crops per tracker ID)\n"
        f"- Tracking (GPU): {gpu_s:.1f}s · DB matching: {db_s:.1f}s · rendering (CPU): {render_s:.1f}s\n"
        f"- Encoder: `{encoder}`\n\n"
        "New identities are being saved to the database in the background."
    )
    return keep, out_path, keep, keep, keep, keep, status, None, None


# --------------------------------------------------------------------------- #
#  Image-mode review callbacks
# --------------------------------------------------------------------------- #
def on_select_detection(choice_key, session_det):
    metrics, thumbnail = inference.get_detection_metrics(choice_key, session_det)
    if metrics is None:
        return "", None, gr.update()
    det = session_det.get(choice_key, {})
    label = det.get("label") or det.get("name")
    return metrics, thumbnail, (gr.update(value=label) if label else gr.update())


def _after_edit(success, choice_key, updated_session, original_image):
    if not success:
        return gr.update(), gr.update(), gr.update()
    draw_image, options = inference.redraw_image_from_state(original_image, updated_session)
    return (
        gr.update(choices=db.get_ui_options()),
        draw_image,
        gr.update(choices=options, value=choice_key),
    )


def on_assign_new_id(choice_key, session_det, original_image):
    msg, updated, ok = inference.assign_identity(choice_key, session_det, db)
    ui_options, draw_image, dd_update = _after_edit(ok, choice_key, updated, original_image)
    return msg, ui_options, updated, draw_image, dd_update


def on_save_and_label(choice_key, session_det, new_label, original_image):
    msg, updated, ok = inference.save_and_update_label(choice_key, session_det, db, new_label)
    ui_options, draw_image, dd_update = _after_edit(ok, choice_key, updated, original_image)
    return msg, ui_options, updated, draw_image, dd_update


# --------------------------------------------------------------------------- #
#  Identity Management Dashboard helpers & callbacks
# --------------------------------------------------------------------------- #
def _id_choice_label(item: dict) -> str:
    lbl = item["label"] if item["label"] else "Unlabeled"
    return f"ID {item['uid']} — {lbl} ({item['count']} img{'s' if item['count'] != 1 else ''})"


def _build_manager_state(
    search_text: str = "",
    label_filter: str = "All",
    preferred_uid: int | None = None,
    preferred_row_idx: int | None = None,
    status_msg: str | None = None,
):
    all_ids = db.list_identities()
    total_ids = len(all_ids)
    labeled_ids = sum(1 for x in all_ids if x["label"])
    unlabeled_ids = total_ids - labeled_ids
    total_imgs = sum(x["count"] for x in all_ids)

    summary = (
        f"**Total Identities:** {total_ids} "
        f"({labeled_ids} labeled, {unlabeled_ids} unlabeled) &nbsp;|&nbsp; "
        f"**Total Stored Images:** {total_imgs}"
    )

    q = (search_text or "").strip().lower()
    filtered = []
    for item in all_ids:
        if label_filter == "Labeled" and not item["label"]:
            continue
        if label_filter == "Unlabeled" and item["label"]:
            continue
        if q:
            uid_str = str(item["uid"])
            lbl_str = (item["label"] or "unlabeled").lower()
            if q not in uid_str and f"id {uid_str}" not in q and q not in lbl_str:
                continue
        filtered.append(item)

    table_rows = [
        [item["uid"], item["label"] or "— Unlabeled —", item["count"]]
        for item in filtered
    ]
    visible_uids = [item["uid"] for item in filtered]

    all_choices = [(_id_choice_label(item), item["uid"]) for item in all_ids]
    all_uid_set = {item["uid"] for item in all_ids}

    if preferred_uid in all_uid_set:
        selected_uid = preferred_uid
    elif visible_uids:
        selected_uid = visible_uids[0]
    elif all_ids:
        selected_uid = all_ids[0]["uid"]
    else:
        selected_uid = None

    if selected_uid is not None:
        current_label = db.get_label(selected_uid) or ""
        merge_choices = [
            (_id_choice_label(item), item["uid"])
            for item in all_ids
            if item["uid"] != selected_uid
        ]
        img_pairs = db.get_identity_images(selected_uid)
        row_uids = [ruid for ruid, _ in img_pairs]
        gallery_items = [
            (pil_img, f"#{idx + 1} · {ruid[:6]}")
            for idx, (ruid, pil_img) in enumerate(img_pairs)
        ]
        gallery_hdr = f"#### Stored Images for ID {selected_uid} ({len(gallery_items)})"
    else:
        current_label = ""
        merge_choices = []
        row_uids = []
        gallery_items = []
        gallery_hdr = "#### Stored Images (0)"

    if preferred_row_idx is not None and row_uids:
        idx = min(max(0, preferred_row_idx), len(row_uids) - 1)
        sel_row_uid = row_uids[idx]
        img_info = f"**Selected:** Image #{idx + 1} of {len(row_uids)} (`{sel_row_uid[:8]}`)"
        del_img_btn = gr.update(interactive=True)
    else:
        sel_row_uid = None
        img_info = (
            "Click an image above to select it for deletion."
            if row_uids else "No stored images for this identity."
        )
        del_img_btn = gr.update(interactive=False)

    return (
        summary,
        table_rows,
        visible_uids,
        gr.update(choices=all_choices, value=selected_uid),
        current_label,
        gr.update(choices=merge_choices, value=None),
        False,
        gallery_hdr,
        gallery_items,
        row_uids,
        sel_row_uid,
        img_info,
        del_img_btn,
        status_msg if status_msg is not None else gr.update(),
        gr.update(choices=db.get_ui_options()),
    )


def on_mgr_refresh(search_text, label_filter, current_uid):
    return _build_manager_state(search_text, label_filter, preferred_uid=current_uid)


def on_mgr_table_select(evt: gr.SelectData, visible_uids, search_text, label_filter):
    row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else int(evt.index)
    uid = visible_uids[row_idx] if 0 <= row_idx < len(visible_uids) else None
    return _build_manager_state(search_text, label_filter, preferred_uid=uid, status_msg="")


def on_mgr_dropdown_select(selected_uid, search_text, label_filter):
    return _build_manager_state(search_text, label_filter, preferred_uid=selected_uid, status_msg="")


def on_mgr_rename(selected_uid, new_label, search_text, label_filter):
    if selected_uid is None:
        return _build_manager_state(search_text, label_filter, status_msg="Select an identity first.")
    _, msg = db.rename_identity(int(selected_uid), new_label)
    return _build_manager_state(search_text, label_filter, preferred_uid=int(selected_uid), status_msg=msg)


def on_mgr_merge(source_uid, target_uid, search_text, label_filter):
    if source_uid is None or target_uid is None:
        return _build_manager_state(
            search_text, label_filter, preferred_uid=source_uid,
            status_msg="Choose a target identity to merge into.",
        )
    ok, msg = db.merge_identities(int(source_uid), int(target_uid))
    next_uid = int(target_uid) if ok else int(source_uid)
    return _build_manager_state(search_text, label_filter, preferred_uid=next_uid, status_msg=msg)


def on_mgr_delete_id(selected_uid, confirmed, search_text, label_filter):
    if selected_uid is None:
        return _build_manager_state(search_text, label_filter, status_msg="Select an identity first.")
    if not confirmed:
        return _build_manager_state(
            search_text, label_filter, preferred_uid=int(selected_uid),
            status_msg="Check **Confirm delete entire ID** before deleting.",
        )
    uid = int(selected_uid)
    removed = db.delete_identity(uid)
    return _build_manager_state(
        search_text, label_filter, preferred_uid=None,
        status_msg=f"✓ Deleted **ID {uid}** and {removed} stored image(s).",
    )


def on_mgr_gallery_select(evt: gr.SelectData, row_uids):
    idx = int(evt.index)
    if 0 <= idx < len(row_uids):
        ruid = row_uids[idx]
        return (
            ruid,
            f"**Selected:** Image #{idx + 1} of {len(row_uids)} (`{ruid[:8]}`)",
            gr.update(interactive=True),
        )
    return None, "Click an image above to select it for deletion.", gr.update(interactive=False)


def on_mgr_delete_image(selected_row_uid, row_uids, selected_uid, search_text, label_filter):
    if not selected_row_uid:
        return _build_manager_state(
            search_text, label_filter, preferred_uid=selected_uid,
            status_msg="Select an image in the gallery first.",
        )
    prev_idx = row_uids.index(selected_row_uid) if selected_row_uid in row_uids else 0
    ok, uid, id_removed = db.delete_image(selected_row_uid)
    if not ok:
        return _build_manager_state(
            search_text, label_filter, preferred_uid=selected_uid,
            status_msg="Image was already removed.",
        )
    if id_removed:
        msg = f"✓ Deleted last image of **ID {uid}**; empty identity removed."
        return _build_manager_state(search_text, label_filter, preferred_uid=None, status_msg=msg)
    msg = f"✓ Removed image from **ID {uid}**."
    return _build_manager_state(
        search_text, label_filter,
        preferred_uid=uid, preferred_row_idx=prev_idx, status_msg=msg,
    )


# --------------------------------------------------------------------------- #
#  UI
# --------------------------------------------------------------------------- #
with gr.Blocks(title="Anime Character Detector") as demo:
    session_detections = gr.State({})
    orig_image = gr.State(None)
    gpu_job_state = gr.State(None)
    gpu_result_state = gr.State(None)

    mgr_visible_uids = gr.State([])
    mgr_row_uids = gr.State([])
    mgr_selected_row_uid = gr.State(None)

    gr