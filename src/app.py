"""
app.py
------
Tampilan Web untuk Sistem Deteksi & Sortir Sampah Organik-Anorganik (YOLO).
Dibuat menggunakan Streamlit — user bisa upload gambar/video langsung
lewat browser dan melihat hasil deteksi secara visual.

Cara menjalankan:
    streamlit run src/app.py
"""

import os
import sys
import tempfile
import time

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# Supaya bisa import utils.py yang ada di folder yang sama (src/)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import get_color, WasteLogger

# ---------- Konfigurasi Halaman ----------
st.set_page_config(
    page_title="Deteksi Sampah Organik & Anorganik",
    page_icon="",
    layout="wide",
)

WEIGHTS_PATH = "runs/detect/waste_sorting/weights/best.pt"
OUT_DIR = "outputs"
LOG_PATH = os.path.join(OUT_DIR, "waste_log.csv")


@st.cache_resource
def load_model(weights_path: str):
    """Model dimuat sekali saja dan disimpan di cache Streamlit."""
    return YOLO(weights_path)


def bgr_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def run_on_image(model, logger, image_bytes, conf):
    """Menjalankan deteksi pada satu gambar (dari file yang diupload user)."""
    import numpy as np

    file_bytes = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    results = model.predict(image, conf=conf, verbose=False)[0]
    names = results.names
    detections = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = float(box.conf[0])
        class_name = names[int(box.cls[0])]

        color = get_color(class_name)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{class_name} {confidence:.2f}", (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        logger.log(class_name, confidence)
        detections.append({"Kategori": class_name, "Confidence": round(confidence, 2)})

    return image, detections


def run_on_video(model, logger, video_path, conf, progress_bar):
    """Menjalankan deteksi pada video, menghasilkan video output beranotasi."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, "web_result_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    detections = []
    logged_tracks = set()
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(frame, conf=conf, persist=True, verbose=False)[0]
        names = results.names

        if results.boxes is not None:
            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                class_name = names[int(box.cls[0])]
                track_id = int(box.id[0]) if box.id is not None else -1

                color = get_color(class_name)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID{track_id}:{class_name}", (x1, max(y1 - 10, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if track_id not in logged_tracks:
                    logger.log(class_name, confidence)
                    logged_tracks.add(track_id)
                    detections.append({"Kategori": class_name, "Confidence": round(confidence, 2)})

        writer.write(frame)
        frame_idx += 1
        progress_bar.progress(min(frame_idx / total_frames, 1.0))

    cap.release()
    writer.release()
    return out_path, detections


# ---------- Sidebar ----------
with st.sidebar:
    st.title("Pengaturan")
    st.markdown("**Sistem Deteksi & Sortir Sampah**\nOrganik vs Anorganik (YOLO)")
    st.divider()

    conf_threshold = st.slider("Confidence Threshold", 0.1, 0.9, 0.4, 0.05)

    st.divider()
    st.caption("Model: YOLOv8n — dilatih pada dataset Sampah Organik & Anorganik (Roboflow)")
    st.caption("mAP50: 0.995 | Precision: 0.998 | Recall: 1.0")

# ---------- Header ----------
st.title("Sistem Deteksi & Sortir Sampah Organik-Anorganik")
st.markdown(
    "Upload gambar atau video untuk mendeteksi dan mengklasifikasikan sampah "
    "ke dalam kategori **Organik**  dan **Anorganik**  secara otomatis."
)

if not os.path.exists(WEIGHTS_PATH):
    st.error(
        f"Model tidak ditemukan di `{WEIGHTS_PATH}`. "
        "Pastikan file `best.pt` hasil training sudah ditaruh di folder tersebut."
    )
    st.stop()

model = load_model(WEIGHTS_PATH)

tab_image, tab_video, tab_log = st.tabs(["Deteksi Gambar", "Deteksi Video", "Log Riwayat"])

# ---------- Tab Gambar ----------
with tab_image:
    uploaded_images = st.file_uploader(
        "Upload satu atau beberapa gambar",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="image_uploader",
    )

    if uploaded_images:
        logger = WasteLogger(LOG_PATH)

        for uploaded_file in uploaded_images:
            st.subheader(f"{uploaded_file.name}")
            col1, col2 = st.columns(2)

            image_bytes = uploaded_file.read()
            result_image, detections = run_on_image(model, logger, image_bytes, conf_threshold)

            with col1:
                st.markdown("**Gambar Asli**")
                import numpy as np
                orig = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                st.image(bgr_to_rgb(orig), use_container_width=True)

            with col2:
                st.markdown("**Hasil Deteksi**")
                st.image(bgr_to_rgb(result_image), use_container_width=True)

            if detections:
                st.dataframe(pd.DataFrame(detections), use_container_width=True, hide_index=True)
                n_organik = sum(1 for d in detections if d["Kategori"].lower() == "organik")
                n_anorganik = sum(1 for d in detections if d["Kategori"].lower() == "anorganik")
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Terdeteksi", len(detections))
                m2.metric("Organik", n_organik)
                m3.metric("Anorganik", n_anorganik)
            else:
                st.info("Tidak ada objek sampah yang terdeteksi pada gambar ini.")

            st.divider()

# ---------- Tab Video ----------
with tab_video:
    uploaded_video = st.file_uploader(
        "Upload satu video", type=["mp4", "avi", "mov", "mkv"], key="video_uploader"
    )

    if uploaded_video:
        logger = WasteLogger(LOG_PATH)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_video.read())
            tmp_path = tmp.name

        st.markdown("**Video Asli**")
        st.video(tmp_path)

        if st.button("▶Jalankan Deteksi pada Video", type="primary"):
            progress_bar = st.progress(0)
            with st.spinner("Memproses video, mohon tunggu..."):
                out_path, detections = run_on_video(model, logger, tmp_path, conf_threshold, progress_bar)

            st.success("Deteksi selesai!")
            st.markdown("**Video Hasil Deteksi**")
            st.video(out_path)

            if detections:
                st.dataframe(pd.DataFrame(detections), use_container_width=True, hide_index=True)
                n_organik = sum(1 for d in detections if d["Kategori"].lower() == "organik")
                n_anorganik = sum(1 for d in detections if d["Kategori"].lower() == "anorganik")
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Objek Unik Terdeteksi", len(detections))
                m2.metric("Organik", n_organik)
                m3.metric("Anorganik", n_anorganik)

# ---------- Tab Log ----------
with tab_log:
    st.markdown("Riwayat seluruh deteksi yang pernah dilakukan (tersimpan otomatis ke CSV).")
    if os.path.exists(LOG_PATH):
        df_log = pd.read_csv(LOG_PATH)
        st.dataframe(df_log.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "⬇Download Log (CSV)",
                data=df_log.to_csv(index=False),
                file_name="waste_log.csv",
                mime="text/csv",
            )
        with col2:
            if st.button("Hapus Semua Log"):
                os.remove(LOG_PATH)
                st.rerun()

        st.divider()
        st.markdown("**Ringkasan Jumlah per Kategori**")
        summary = df_log["kategori_sampah"].value_counts()
        st.bar_chart(summary)
    else:
        st.info("Belum ada riwayat deteksi. Upload gambar/video di tab sebelumnya untuk memulai.")
