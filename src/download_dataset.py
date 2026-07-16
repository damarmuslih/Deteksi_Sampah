"""
download_dataset.py
--------------------
Mengunduh dataset "Sampah Organik dan Anorganik" dari Roboflow Universe
dalam format YOLO, lalu menyimpannya ke folder data/.

Sebelum menjalankan:
1. Buat akun gratis di https://roboflow.com
2. Ambil API key dari: Settings -> API Keys
3. Jalankan:  python src/download_dataset.py --api-key YOUR_API_KEY

Dataset sumber (publik, CC BY 4.0), hanya ~497 gambar (ringan & cepat dilatih):
https://universe.roboflow.com/siscer-project/sampah-organik-dan-anorganik/dataset/4
"""

import argparse
from roboflow import Roboflow


def download(api_key: str, out_dir: str = "data"):
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("siscer-project").project("sampah-organik-dan-anorganik")
    version = project.version(4)
    dataset = version.download("yolov8", location=out_dir)
    print(f"Dataset berhasil diunduh ke: {dataset.location}")
    print("Gunakan file data.yaml di dalam folder tersebut saat training.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unduh dataset sampah organik/anorganik dari Roboflow")
    parser.add_argument("--api-key", required=True, help="Roboflow API key kamu")
    parser.add_argument("--out-dir", default="data", help="Folder tujuan penyimpanan dataset")
    args = parser.parse_args()

    download(args.api_key, args.out_dir)
