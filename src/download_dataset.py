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
