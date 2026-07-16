"""
utils.py
--------
Fungsi bantu: pencatatan log hasil deteksi & sortir sampah ke CSV,
dan pewarnaan kotak deteksi berdasarkan kategori sampah.
"""

import csv
import os
from datetime import datetime

# Warna kotak deteksi per kelas (BGR, format OpenCV)
CLASS_COLORS = {
    "organik": (0, 200, 0),      # hijau
    "anorganik": (0, 140, 255),  # oranye
}


def get_color(class_name: str):
    return CLASS_COLORS.get(class_name.lower(), (255, 255, 255))


class WasteLogger:
    """Mencatat setiap objek sampah yang terdeteksi ke file CSV."""

    def __init__(self, log_path: str = "outputs/waste_log.csv"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.counts = {"organik": 0, "anorganik": 0}

        if not os.path.exists(log_path):
            with open(log_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "kategori_sampah", "confidence"])

    def log(self, class_name: str, confidence: float):
        class_name = class_name.lower()
        self.counts[class_name] = self.counts.get(class_name, 0) + 1

        with open(self.log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now().isoformat(timespec="seconds"), class_name, f"{confidence:.2f}"])

    def summary(self) -> str:
        total = sum(self.counts.values())
        parts = [f"{k}: {v}" for k, v in self.counts.items()]
        return f"Total terdeteksi: {total} ({', '.join(parts)})"
