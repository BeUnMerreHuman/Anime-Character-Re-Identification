import os

import gradio as gr
from PIL import Image, ImageOps

import onnxruntime as ort
ort.preload_dlls()

import inference
import video_inference
from database import PersonDatabase
from model import load_pipeline


print("Initialising pipeline …")
detector, embedder_session = load_pipeline()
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
    return (   # cleared / unsupported -> default layout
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
        draw_image, options, status, session = inference.perform_detection(
            orig_image, detector, embedder_session, db, session_det
        )
        first = options[0][1] if options else None
        return (
            draw_image, keep,
            gr.update(choices=options, value=first), _count_label(len(options)),
            status, session, keep,
        )

    # ---- video ----
    def progress_cb(frac, msg):
        progress(frac, desc=msg)

    final_path, uid_info, stats = video_inference.process_video(
        path, detector, embedder_session, db,
        blur_threshold=float(blur_thr), progress_callback=progress_cb,
    )
    status = (
        "✓ **Video processing complete.**\n\n"
        f"- Identities in this video: **{len(uid_info)}**\n"
        f"- Frames: {stats['frames']} in {stats['seconds']:.1f}s (**{stats['fps']:.1f} FPS**)\n"
        f"- Crops embedded: {stats['embedded']} (sharp, unlabeled tracks only)\n"
        f"- Encoder: `{stats['encoder']}`\n\n"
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
#  UI
# --------------------------------------------------------------------------- #
with gr.Blocks(title="Identity Management Dashboard") as demo:
    session_detections = gr.State({})
    orig_image = gr.State(None)

    gr.Markdown("# Identity Management Dashboard")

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
                        info="Crops below this are never embedded. Raise it if IDs are wrong; "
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
                    dd_detections = gr.Dropdown(label="Detections", choices=[], interactive=True,
                                                show_label=False)
                    with gr.Row():
                        with gr.Column(scale=3):
                            lbl_metrics = gr.Markdown(NO_METRICS)
                        with gr.Column(scale=2):
                            img_thumb = gr.Image(type="pil", interactive=False, show_label=False, height=100)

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

    # ---- events ----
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
        concurrency_limit=1,          # one job at a time on the GPU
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

if __name__ == "__main__":
    demo.queue().launch()