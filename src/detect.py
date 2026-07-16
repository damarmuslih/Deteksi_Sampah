"""
detect.py
---------
Script deteksi TERPADU untuk sampah organik/anorganik. Mendukung:
  - Satu gambar
  - Banyak gambar sekaligus (dipisah spasi atau folder)
  - Satu/banyak video
  - CAMPURAN gambar dan video dalam satu perintah

Contoh penggunaan:

  # Satu gambar
  python src/detect.py --weights runs/detect/waste_sorting/weights/best.pt --source test1.jpeg

  # Banyak gambar sekaligus (pisahkan dengan spasi)
  python src/detect.py --weights runs/detect/waste_sorting/weights/best.pt --source test1.jpeg test2.jpeg test3.jpeg

  # Semua gambar/video dalam satu folder
  python src/detect.py --weights runs/detect/waste_sorting/weights/best.pt --source foto_sampah/

  # Campur gambar dan video sekaligus
  python src/detect.py --weights runs/detect/waste_sorting/weights/best.pt --source test1.jpeg rekaman.mp4 test2.jpeg
"""

import argparse
import os

import cv2
from ultralytics import YOLO

from utils import get_color, WasteLogger

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def collect_sources(sources):
    """Mengubah daftar path (file atau folder) menjadi daftar file gambar/video individual."""
    files = []
    for src in sources:
        if os.path.isdir(src):
            for fname in sorted(os.listdir(src)):
                ext = os.path.splitext(fname)[1].lower()
                if ext in IMAGE_EXTS or ext in VIDEO_EXTS:
                    files.append(os.path.join(src, fname))
        elif os.path.isfile(src):
            files.append(src)
        else:
            print(f"[PERINGATAN] Tidak ditemukan, dilewati: {src}")
    return files


def process_image(model, logger, path, conf, out_dir):
    image = cv2.imread(path)
    if image is None:
        print(f"[GAGAL] Tidak bisa membaca gambar: {path}")
        return

    results = model.predict(image, conf=conf, verbose=False)[0]
    names = results.names

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = float(box.conf[0])
        class_name = names[int(box.cls[0])]

        color = get_color(class_name)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"{class_name} {confidence:.2f}", (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        logger.log(class_name, confidence)

    out_path = os.path.join(out_dir, "result_" + os.path.basename(path))
    cv2.imwrite(out_path, image)
    print(f"[GAMBAR] {path} -> {out_path}")


def process_video(model, logger, path, conf, out_dir):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[GAGAL] Tidak bisa membuka video: {path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = os.path.join(out_dir, "result_" + os.path.basename(path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    logged_tracks = set()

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

        writer.write(frame)

    cap.release()
    writer.release()
    print(f"[VIDEO]  {path} -> {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Deteksi sampah organik/anorganik pada satu/banyak gambar dan/atau video sekaligus"
    )
    parser.add_argument("--weights", required=True, help="Path model .pt hasil training")
    parser.add_argument("--source", required=True, nargs="+",
                         help="Satu atau lebih path gambar/video/folder, dipisah spasi")
    parser.add_argument("--conf", type=float, default=0.4, help="Threshold confidence")
    parser.add_argument("--out-dir", default="outputs", help="Folder output hasil")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    model = YOLO(args.weights)
    logger = WasteLogger(os.path.join(args.out_dir, "waste_log.csv"))

    files = collect_sources(args.source)
    if not files:
        print("Tidak ada file gambar/video valid yang ditemukan.")
        return

    print(f"Memproses {len(files)} file...")

    for path in files:
        ext = os.path.splitext(path)[1].lower()
        if ext in IMAGE_EXTS:
            process_image(model, logger, path, args.conf, args.out_dir)
        elif ext in VIDEO_EXTS:
            process_video(model, logger, path, args.conf, args.out_dir)
        else:
            print(f"[DILEWATI] Format tidak didukung: {path}")

    print()
    print(logger.summary())
    print(f"Semua hasil tersimpan di folder: {args.out_dir}/")


if __name__ == "__main__":
    main()
