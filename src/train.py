"""
train.py
--------
Melatih model YOLO untuk deteksi & sortir sampah organik/anorganik.

Karena dataset ini kecil (~497 gambar), training jauh lebih cepat
dibanding dataset besar (bisa selesai dalam 10-20 menit di GPU Colab).

Contoh penggunaan:
    python src/train.py --data data/Sampah-Organik-dan-Anorganik-4/data.yaml --epochs 30
"""

import argparse
from ultralytics import YOLO


def train(data_yaml: str, epochs: int, model_name: str, img_size: int, batch: int):
    model = YOLO(model_name)  # load pretrained model (transfer learning)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch,
        patience=10,          # early stopping - dataset kecil, cepat konvergen
        project="runs/detect",
        name="waste_sorting",
        plots=True,
    )

    print("Training selesai.")
    print("Best weights tersimpan di: runs/detect/waste_sorting/weights/best.pt")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training model YOLO deteksi sampah organik/anorganik")
    parser.add_argument("--data", required=True, help="Path ke file data.yaml dataset")
    parser.add_argument("--epochs", type=int, default=30, help="Jumlah epoch training")
    parser.add_argument("--model", default="yolov8n.pt", help="Model dasar (yolov8n/s/m/l/x.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran gambar input")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    args = parser.parse_args()

    train(args.data, args.epochs, args.model, args.imgsz, args.batch)
