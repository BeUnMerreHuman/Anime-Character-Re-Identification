---
title: Anime Character Re-Identification
emoji: 🎯
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
short_description: Anime character detection, tracking, and Re-ID
---

# 🚀 Anime Character Re-Identification

An end-to-end, zero-shot anime character detection, tracking, and re-identification system for images and videos—identifying characters across scenes and clips without retraining for new identities.

By combining a fine-tuned detector and tracker with LoRA-adapted embedding similarity search in LanceDB, the system scales dynamically to growing character rosters.

---

## ✨ Key Features

- **Zero-Shot Recognition:** Identifies characters via high-dimensional cosine similarity search instead of fixed class labels.
- **Two-Stage Video Tracking & Re-ID:** Tracks characters across frames, selects up to 4 sharp/high-confidence crops per track ID, removes ID-switch outliers via medoid consensus, and matches against identity centroids with co-visibility exclusions.
- **Dynamic Identity Management:** Built-in Gradio dashboard to inspect stored crops, rename, merge, or delete identities and individual embeddings.
- **Vector Database Backend:** LanceDB-backed storage with an in-memory working copy and write-behind batching.
- **ZeroGPU-Aware Runtime:** Loads models on CPU at startup and dynamically scales FP16/TF32 precision, embedder batch size, and ONNX Runtime VRAM limits to whichever GPU is assigned.

---

## 🛠️ System Architecture & Methodology

1. **Character Detection & Tracking (YOLO26l):** A fine-tuned YOLO26l detector (`best.pt`, `imgsz=640`, validation mAP50: `0.97`, mAP50-95: `0.794`) handles single-image detection and frame-by-frame video tracking (`tracktrack.yaml`, falling back to `bytetrack.yaml`) with scene-cut resets.
2. **Feature Extraction (DINOv3 ONNX):** Detected crops (`448×448` letterboxed) are embedded by a LoRA-adapted DINOv3 ViT-B model (86M parameters) exported to ONNX (`dino_v3.onnx`).
3. **Vector Matching (LanceDB):** Embeddings are compared against stored identities in RAM using L2-normalized dot product / cosine similarity:
   - **Image mode:** Confident match (`≥ 0.80`), uncertain top-k vote (`0.69–0.79` with `≥ 5` stored embeddings), or new identity (`< 0.69`).
   - **Video mode:** Median centroid similarity (`≥ 0.76`) with a per-crop floor (`≥ 0.65`), intra-track consistency check (`≥ 0.72`), and selective viewpoint enrollment (`0.80–0.93`, up to 64 embeddings per ID).
4. **Video Rendering:** Pass 2 draws resolved labels across every frame of each track and encodes H.264 output via `ffmpeg` (`h264_nvenc` or `libx264`).