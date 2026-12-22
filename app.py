import os

try:
    import spaces
except ImportError:
    class _FallbackSpaces:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            if fn is not None:
                return fn
            return lambda f: f
    spaces = _FallbackSpaces()

import gradio as gr
import numpy as np
from PIL import Image, ImageOps

import database as db_cfg
import inference
import video_inference
from database import PersonDatabase
from model import (
    DETECTOR_HF_MODEL_REPO,
    EMBEDDER_HF_MODEL_REPO,
    detect_gpu_profile,
    get_embedder_session,
    load_models_cpu,
    run_detector,
    run_embedder_batch,
)

SPACE_URL    = "https://huggingface.co/spaces/Be-Un-Merre-Human/Anime-Character-Detector"
DETECTOR_URL = f"https://huggingface.co/{DETECTOR_HF_MODEL_REPO}"
EMBEDDER_URL = f"https://huggingface.co/{EMBEDDER_HF_MODEL_REPO}"

print("Initialising pipeline (CPU startup for ZeroGPU) …")
detector, embedder_path = load_models_cpu()
db = PersonDatabase()
print("Ready. GPU resources are acquired on demand inside @spaces.GPU.")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
VIDEO_HINT = "Upload a video and click **Run Detection** to process it frame-by-frame."
NO_METRICS = "Select a detection to see metrics."

VIDEO_MIN_GPU_DURATION = 60
VIDEO_MAX_GPU_DURATION = 180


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
#  ZeroGPU entry points (pure pickle-safe inputs/outputs; no DB access inside)
# --------------------------------------------------------------------------- #
def _estimate_video_duration(path, blur_thr=video_inference.BLUR_THRESHOLD) -> int:
    if not path:
        return VIDEO_MIN_GPU_DURATION
    try:
        est = video_inference.estimate_gpu_seconds(path)
        return int(min(max(est, VIDEO_MIN_GPU_DURATION), VIDEO_MAX_GPU_DURATION))
    except Exception:
        return VIDEO_MIN_GPU_DURATION


@spaces.GPU(duration=30)
def _gpu_detect_image(orig_image: Image.Image):
    profile = detect_gpu_profile()
    print(f"[image] {profile.summary()}")

    boxes, scores, labels = run_detector(
        detector, orig_image, device=profile.device, half=profile.yolo_half
    )
    if len(boxes) == 0:
        return (
            boxes,
            scores,
            labels,
            np.empty((0, 0), dtype=np.float32),
            f"{profile.summary()} | embedder: skipped",
        )

    crops = [orig_image.crop(tuple(float(v) for v in b)) for b in boxes]
    embedder = get_embedder_session(embedder_path, profile)
    embeddings = run_embedder_batch(embedder, crops, max_batch=profile.embed_batch)
    info = (
        f"{profile.summary()} | embedder: {embedder.runtime} ({embedder.emb_dim}d | "
        f"thr={db_cfg.THRESHOLD_CONFIDENT:.3f}/{db_cfg.THRESHOLD_UNCERTAIN:.3f})"
    )
    return boxes, scores, labels, embeddings, info


@spaces.GPU(duration=_estimate_video_duration)
def _gpu_track_video(path: str, blur_thr: float):
    profile = detect_gpu_profile()
    print(f"[video] {profile.summary()}")
    embedder = get_embedder_session(embedder_path, profile)
    return video_inference.track_and_embed_video(
        path, detector, embedder, blur_threshold=float(blur_thr), profile=profile
    )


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


def on_run(path, orig_image, session_det, blur_thr, progress=gr.Progress()):
    """-> img_out, vid_out, dd, count, status, session, vid_status"""
    kind = _media_kind(path)
    keep = gr.update()

    if kind is None:
        gr.Warning("Upload an image or a video first.")
        return keep, keep, keep, keep, keep, keep, keep

    if kind == "image":
        if orig_image is None:
            orig_image = _load_image(path)
        boxes, scores, _labels, embeddings, gpu_info = _gpu_detect_image(orig_image)
        draw_image, options, status, session = inference.finalize_detection(
            orig_image, boxes, scores, embeddings, db, session_det,
        )
        status = f"{status}  \n*({gpu_info})*"
        first = options[0][1] if options else None
        return (
            draw_image, keep,
            gr.update(choices=options, value=first), _count_label(len(options)),
            status, session, keep,
        )

    # ---- video (Pass 1 on ZeroGPU, Pass 2 matching & encoding on CPU) ----
    progress(0.02, desc="Tracking & embedding on ZeroGPU…")
    gpu_payload = _gpu_track_video(path, float(blur_thr))

    def progress_cb(frac, msg):
        progress(frac, desc=msg)

    final_path, uid_info, stats = video_inference.identify_and_render_video(
        path, gpu_payload, db, progress_callback=progress_cb,
    )
    dim_txt = f"{stats['embedder_dim']}d" if stats.get("embedder_dim") else "?d"
    status = (
        "✓ **Video processing complete.**\n\n"
        f"- Identities in this video: **{len(uid_info)}**\n"
        f"- Frames: {stats['frames']} in {stats['seconds']:.1f}s (**{stats['fps']:.1f} FPS**)\n"
        f"- Tracks: {stats['tracks']} ({stats['tracks_labeled']} identified) · "
        f"crops embedded: {stats['embedded']} (best crops per tracker ID)\n"
        f"- Tracking & embedding (GPU): {stats['track_seconds']:.1f}s · "
        f"matching & rendering (CPU): {stats['render_seconds']:.1f}s\n"
        f"- GPU: `{stats['gpu']}` · embedder: `{stats['embedder']}` "
        f"({dim_txt}, reid_thr={stats['reid_threshold']:.3f}, "
        f"min_crop={stats['min_crop_sim']:.3f}, batch={stats['embed_batch']}) · "
        f"encoder: `{stats['encoder']}`\n\n"
        "New identities are being saved to the database in the background."
    )
    return keep, final_path, keep, keep, keep, keep, status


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

    mgr_visible_uids = gr.State([])
    mgr_row_uids = gr.State([])
    mgr_selected_row_uid = gr.State(None)

    gr.Markdown("# Anime Character Detector")
    gr.Markdown(
        f"[Space]({SPACE_URL}) · "
        f"Detector: [`{DETECTOR_HF_MODEL_REPO}`]({DETECTOR_URL}) · "
        f"Embedder: [`{EMBEDDER_HF_MODEL_REPO}`]({EMBEDDER_URL})"
    )

    with gr.Tabs():
        # =================================================================== #
        #  TAB 1: Detection & Tracking
        # =================================================================== #
        with gr.Tab("Detection & Tracking") as tab_detect:
            with gr.Row():
                with gr.Column(scale=2, min_width=0):
                    with gr.Group():
                        gr.Markdown("### Input (image or video)")
                        file_in = gr.File(
                            label="Upload image or video",
                            file_types=["image", "video"],
                            type="filepath",
                            show_label=False,
                        )
                        with gr.Accordion("Video settings", open=False):
                            blur_thr = gr.Slider(
                                0, 500, value=video_inference.BLUR_THRESHOLD, step=5,
                                label="Blur threshold (Variance of Laplacian)",
                                info="Crops below this are never sent to the embedder. Raise it if IDs are wrong; "
                                     "lower it if too many boxes stay gray.",
                            )
                        btn_run = gr.Button("Run Detection", variant="primary")

                    with gr.Group():
                        gr.Markdown("### Output")
                        img_out = gr.Image(type="pil", interactive=False, show_label=False, visible=True)
                        vid_out = gr.Video(interactive=False, show_label=False, visible=False)

                with gr.Column(scale=1, min_width=360):
                    # ---- image review panel ----
                    with gr.Column(visible=True) as review_col:
                        with gr.Group():
                            gr.Markdown("### Review & Assign")
                            det_count = gr.Markdown(_count_label(0))

                            gr.Markdown("#### Select Detection")
                            dd_detections = gr.Dropdown(
                                label="Detections", choices=[], interactive=True, show_label=False
                            )
                            with gr.Row():
                                with gr.Column(scale=3):
                                    lbl_metrics = gr.Markdown(NO_METRICS)
                                with gr.Column(scale=2):
                                    img_thumb = gr.Image(
                                        type="pil", interactive=False, show_label=False, height=100
                                    )

                            gr.Markdown("---")
                            btn_new_id = gr.Button("Assign New ID")
                            btn_save = gr.Button("Save Identity", variant="primary")
                            gr.Markdown("---")

                            gr.Markdown("#### Add / Update Label")
                            combo_identity = gr.Dropdown(
                                label="Identities", choices=db.get_ui_options(),
                                allow_custom_value=True, interactive=True, show_label=False, filterable=True,
                            )
                            status_out = gr.Markdown("")

                    # ---- video summary panel ----
                    with gr.Column(visible=False) as vid_col:
                        with gr.Group():
                            gr.Markdown("### Status & Summary")
                            vid_status_out = gr.Markdown(VIDEO_HINT)

        # =================================================================== #
        #  TAB 2: Identity Manager
        # =================================================================== #
        with gr.Tab("Identity Manager") as tab_manage:
            mgr_summary = gr.Markdown("")

            with gr.Row():
                mgr_search = gr.Textbox(
                    label="Search",
                    placeholder="Filter by ID number or label…",
                    show_label=False,
                    scale=3,
                )
                mgr_filter = gr.Dropdown(
                    choices=["All", "Labeled", "Unlabeled"],
                    value="All",
                    show_label=False,
                    interactive=True,
                    scale=1,
                )
                btn_mgr_refresh = gr.Button("Refresh", scale=0)

            with gr.Row():
                # ---- Left: Identity Directory Table ----
                with gr.Column(scale=5, min_width=320):
                    with gr.Group():
                        gr.Markdown("### Stored Identities")
                        tbl_identities = gr.Dataframe(
                            headers=["ID", "Label", "Images"],
                            datatype=["number", "str", "number"],
                            interactive=False,
                            wrap=True,
                        )

                # ---- Right: Inspector, Merge, Delete & Crop Gallery ----
                with gr.Column(scale=7, min_width=420):
                    with gr.Group():
                        gr.Markdown("### Manage Selected Identity")
                        dd_mgr_uid = gr.Dropdown(
                            label="Selected Identity",
                            choices=[],
                            interactive=True,
                            filterable=True,
                        )

                        with gr.Row():
                            txt_mgr_label = gr.Textbox(
                                label="Label",
                                placeholder="Character name (leave empty & save to clear label)",
                                scale=3,
                            )
                            btn_mgr_rename = gr.Button("Save Label", variant="primary", scale=1)

                        with gr.Row():
                            dd_mgr_merge_target = gr.Dropdown(
                                label="Merge selected identity into…",
                                choices=[],
                                interactive=True,
                                filterable=True,
                                scale=3,
                            )
                            btn_mgr_merge = gr.Button("Merge IDs", scale=1)

                        with gr.Row():
                            chk_mgr_del_id = gr.Checkbox(
                                label="Confirm delete entire ID",
                                value=False,
                                scale=3,
                            )
                            btn_mgr_del_id = gr.Button("Delete Identity", variant="stop", scale=1)

                        mgr_status = gr.Markdown("")

                    with gr.Group():
                        mgr_gallery_hdr = gr.Markdown("#### Stored Images (0)")
                        mgr_gallery = gr.Gallery(
                            label="Stored Crops",
                            columns=5,
                            height=340,
                            object_fit="contain",
                            allow_preview=True,
                            show_label=False,
                        )
                        with gr.Row():
                            mgr_img_info = gr.Markdown("Click an image above to select it for deletion.")
                            btn_mgr_del_img = gr.Button(
                                "Delete Selected Image", variant="stop", interactive=False, scale=0
                            )

    # ----------------------------------------------------------------------- #
    #  Tab 1 Events
    # ----------------------------------------------------------------------- #
    file_in.change(
        fn=on_file_change,
        inputs=[file_in],
        outputs=[img_out, vid_out, review_col, vid_col, dd_detections, det_count,
                 lbl_metrics, img_thumb, status_out, session_detections, orig_image, vid_status_out],
    )

    btn_run.click(
        fn=on_run,
        inputs=[file_in, orig_image, session_detections, blur_thr],
        outputs=[img_out, vid_out, dd_detections, det_count, status_out, session_detections, vid_status_out],
        concurrency_limit=1,
    )

    dd_detections.change(
        fn=on_select_detection,
        inputs=[dd_detections, session_detections],
        outputs=[lbl_metrics, img_thumb, combo_identity],
    )

    btn_new_id.click(
        fn=on_assign_new_id,
        inputs=[dd_detections, session_detections, orig_image],
        outputs=[status_out, combo_identity, session_detections, img_out, dd_detections],
    )

    btn_save.click(
        fn=on_save_and_label,
        inputs=[dd_detections, session_detections, combo_identity, orig_image],
        outputs=[status_out, combo_identity, session_detections, img_out, dd_detections],
    )

    # ----------------------------------------------------------------------- #
    #  Tab 2 (Identity Manager) Events
    # ----------------------------------------------------------------------- #
    _MGR_OUTPUTS = [
        mgr_summary,
        tbl_identities,
        mgr_visible_uids,
        dd_mgr_uid,
        txt_mgr_label,
        dd_mgr_merge_target,
        chk_mgr_del_id,
        mgr_gallery_hdr,
        mgr_gallery,
        mgr_row_uids,
        mgr_selected_row_uid,
        mgr_img_info,
        btn_mgr_del_img,
        mgr_status,
        combo_identity,
    ]

    tab_manage.select(
        fn=on_mgr_refresh,
        inputs=[mgr_search, mgr_filter, dd_mgr_uid],
        outputs=_MGR_OUTPUTS,
    )

    btn_mgr_refresh.click(
        fn=on_mgr_refresh,
        inputs=[mgr_search, mgr_filter, dd_mgr_uid],
        outputs=_MGR_OUTPUTS,
    )

    mgr_search.change(
        fn=on_mgr_refresh,
        inputs=[mgr_search, mgr_filter, dd_mgr_uid],
        outputs=_MGR_OUTPUTS,
    )

    mgr_filter.change(
        fn=on_mgr_refresh,
        inputs=[mgr_search, mgr_filter, dd_mgr_uid],
        outputs=_MGR_OUTPUTS,
    )

    tbl_identities.select(
        fn=on_mgr_table_select,
        inputs=[mgr_visible_uids, mgr_search, mgr_filter],
        outputs=_MGR_OUTPUTS,
    )

    dd_mgr_uid.input(
        fn=on_mgr_dropdown_select,
        inputs=[dd_mgr_uid, mgr_search, mgr_filter],
        outputs=_MGR_OUTPUTS,
    )

    btn_mgr_rename.click(
        fn=on_mgr_rename,
        inputs=[dd_mgr_uid, txt_mgr_label, mgr_search, mgr_filter],
        outputs=_MGR_OUTPUTS,
    )

    btn_mgr_merge.click(
        fn=on_mgr_merge,
        inputs=[dd_mgr_uid, dd_mgr_merge_target, mgr_search, mgr_filter],
        outputs=_MGR_OUTPUTS,
    )

    btn_mgr_del_id.click(
        fn=on_mgr_delete_id,
        inputs=[dd_mgr_uid, chk_mgr_del_id, mgr_search, mgr_filter],
        outputs=_MGR_OUTPUTS,
    )

    mgr_gallery.select(
        fn=on_mgr_gallery_select,
        inputs=[mgr_row_uids],
        outputs=[mgr_selected_row_uid, mgr_img_info, btn_mgr_del_img],
    )

    btn_mgr_del_img.click(
        fn=on_mgr_delete_image,
        inputs=[mgr_selected_row_uid, mgr_row_uids, dd_mgr_uid, mgr_search, mgr_filter],
        outputs=_MGR_OUTPUTS,
    )

    demo.load(
        fn=on_mgr_refresh,
        inputs=[mgr_search, mgr_filter, dd_mgr_uid],
        outputs=_MGR_OUTPUTS,
    )

if __name__ == "__main__":
    demo.queue().launch()