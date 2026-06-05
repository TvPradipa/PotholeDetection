import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
from PIL import Image
import numpy as np
import os
import time


MODEL_PATH = "runs/detect/train3/weights/best.pt" 
model = YOLO(MODEL_PATH)


st.set_page_config(page_title="Pothole Detection App", layout="centered")
st.title("Deteksi Kondisi Jalan")
st.write("Deteksi kondisi jalan seperti **layak, berlubang, retak, perbaikan, atau bergelombang** menggunakan YOLOv11.")

option = st.radio("Pilih jenis input:", ["Gambar", "Video"])


if option == "Gambar":
    uploaded_file = st.file_uploader("Unggah gambar jalan", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        img_pil = Image.open(uploaded_file).convert("RGB")
        st.image(img_pil, caption="Gambar Asli", use_container_width=True)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            img_pil.save(tmp_file.name)
            temp_path = tmp_file.name

        results = model.predict(source=temp_path, conf=0.5, imgsz=640)
        result_img = results[0].plot()
        result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        output_image_path = os.path.join(tempfile.gettempdir(), f"detected_{int(time.time())}.jpg")
        Image.fromarray(result_img).save(output_image_path)

        st.image(result_img, caption="Hasil Deteksi", use_container_width=True)

        with open(output_image_path, "rb") as f:
            st.download_button(
                label="Download Gambar Hasil Deteksi",
                data=f,
                file_name="hasil_deteksi.jpg",
                mime="image/jpeg"
            )

        detected_classes = [model.names[int(box.cls)] for box in results[0].boxes]
        if detected_classes:
            st.success("Objek terdeteksi:")
            st.write(", ".join(sorted(set(detected_classes))))
        else:
            st.warning("Tidak ada objek yang terdeteksi pada gambar ini.")

elif option == "Video":
    uploaded_video = st.file_uploader("Unggah video jalan", type=["mp4", "avi", "mov", "mkv"])

    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_video.read())
        video_path = tfile.name

        st.video(video_path)
        st.info("Sedang memproses video... harap tunggu beberapa saat")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            st.error("Gagal membuka video.")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0 or np.isnan(fps):
                fps = 20.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

            out_file = os.path.join(tempfile.gettempdir(), f"detected_{int(time.time())}.mp4")

            fourcc = cv2.VideoWriter_fourcc(*"avc1")
            out = cv2.VideoWriter(out_file, fourcc, fps, (width, height))

            progress_bar = st.progress(0)
            status_text = st.empty()

            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = model.predict(frame, conf=0.5, imgsz=640, verbose=False)
                annotated_frame = results[0].plot()

                annotated_frame = cv2.resize(annotated_frame, (width, height))
                out.write(annotated_frame)

                frame_idx += 1
                if total_frames > 0:
                    progress_bar.progress(min(frame_idx / total_frames, 1.0))
                    status_text.text(f"Memproses frame {frame_idx}/{total_frames}")

            cap.release()
            out.release()
            progress_bar.empty()
            status_text.empty()

            time.sleep(1)

            st.success("Deteksi selesai!")
            st.video(out_file)

            with open(out_file, "rb") as f:
                st.download_button(
                    label="Download Video Hasil Deteksi",
                    data=f,
                    file_name="hasil_deteksi.mp4",
                    mime="video/mp4"
                )

