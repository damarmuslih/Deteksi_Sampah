# ♻️ Sistem Deteksi & Sortir Sampah Organik-Anorganik (YOLO)

Sistem Computer Vision untuk mendeteksi dan mengklasifikasikan sampah ke
dalam kategori **organik** dan **anorganik** dari gambar/video yang
diupload, menggunakan model **YOLO (Ultralytics)**. Hasil deteksi dicatat
otomatis sebagai log untuk mendukung proses pemilahan sampah.

> Tugas UAS — Mata Kuliah Computer Vision (MC26)
> Pendekatan: Data Gathering → Data Labelling (Roboflow) → Modelling (YOLO) → Inference

---

## 📌 Latar Belakang / Masalah

Pemilahan sampah organik dan anorganik di banyak tempat masih dilakukan
secara manual, sehingga sering tercampur dan menghambat proses daur ulang
maupun pengolahan sampah organik. Proyek ini membangun sistem otomatis
berbasis Computer Vision yang dapat **mendeteksi jenis sampah** dari
gambar/video (misalnya dari kamera di atas conveyor atau tempat sampah
pintar), sehingga proses pemilahan dapat dibantu secara otomatis dan
tercatat datanya.

---

## ✨ Fungsi / Fitur

- 🔍 **Deteksi & klasifikasi sampah** ke dalam 2 kategori: **organik** dan **anorganik** menggunakan model YOLO.
- 🖼️ **Mendukung input gambar maupun video** yang diupload user.
- 🆔 **Object tracking** pada video (setiap objek sampah diberi ID unik agar tidak tercatat berulang antar-frame).
- 📝 **Logging otomatis** ke file `outputs/waste_log.csv` (timestamp, kategori sampah, confidence).
- 📊 **Ringkasan jumlah** sampah organik vs anorganik yang terdeteksi.
- 🖼️ **Output visual**: gambar/video hasil anotasi dengan kotak berwarna berbeda per kategori (hijau = organik, oranye = anorganik).

---

## 🗂️ Struktur Proyek

```
waste-sorting-yolo/
├── data/
│   └── data.yaml.example        # contoh konfigurasi dataset
├── notebooks/
│   └── train_colab.ipynb        # training model di Google Colab (GPU gratis)
├── src/
│   ├── download_dataset.py      # unduh dataset dari Roboflow
│   ├── train.py                 # training model YOLO
│   ├── detect_image.py          # inference pada gambar
│   ├── detect_video.py          # inference pada video (+ tracking)
│   └── utils.py                 # logging & pewarnaan kotak deteksi
├── outputs/                      # hasil deteksi & log (dibuat otomatis)
├── requirements.txt
└── README.md
```

---

## ⚙️ Instalasi

1. **Clone repository**
   ```bash
   git clone https://github.com/USERNAME/waste-sorting-yolo.git
   cd waste-sorting-yolo
   ```

2. **Buat virtual environment (disarankan)**
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Buat akun Roboflow (gratis)** di https://roboflow.com untuk mendapatkan API key
   (dipakai untuk mengunduh dataset).

---

## 🚀 Cara Kerja

### 1. Data Gathering
Dataset yang digunakan: **Sampah Organik dan Anorganik** (497 gambar, publik, lisensi CC BY 4.0) dari Roboflow Universe:
https://universe.roboflow.com/siscer-project/sampah-organik-dan-anorganik/dataset/4

```bash
python src/download_dataset.py --api-key YOUR_API_KEY
```

Dataset ini sengaja dipilih berukuran kecil agar proses training cepat (± 10-20 menit di GPU Colab gratis), cocok untuk kebutuhan deadline tugas.

### 2. Data Labelling & Preparation
Dataset sudah dilabeli (bounding box + kategori organik/anorganik) menggunakan Roboflow.
Format anotasi otomatis diunduh dalam format YOLO (`.txt` + `data.yaml`).

### 3. Modelling (Training)
Melatih model YOLOv8 (transfer learning dari `yolov8n.pt`):

```bash
python src/train.py --data data/Sampah-Organik-dan-Anorganik-4/data.yaml --epochs 30
```

Atau jalankan `notebooks/train_colab.ipynb` di Google Colab untuk training dengan GPU gratis (direkomendasikan, lebih cepat).

Model terbaik akan tersimpan otomatis di:
`runs/detect/waste_sorting/weights/best.pt`

### 4. Inference

**Pada gambar:**
```bash
python src/detect_image.py --weights runs/detect/waste_sorting/weights/best.pt --source contoh_sampah.jpg
```

**Pada video:**
```bash
python src/detect_video.py --weights runs/detect/waste_sorting/weights/best.pt --source rekaman_sampah.mp4
```

**Alur proses inference:**
```
Input (gambar/video)
      │
      ▼
Model YOLO mendeteksi objek sampah & mengklasifikasikan kategorinya
      │
      ▼
Gambar/video dianotasi (kotak berwarna sesuai kategori + label)
      │
      ▼
Hasil dicatat ke waste_log.csv (timestamp, kategori, confidence)
      │
      ▼
Output & ringkasan jumlah tersimpan di folder outputs/
```

---

## 🖼️ Tampilan Hasil

> Tempel screenshot/GIF hasil deteksi di sini setelah model selesai dilatih, contoh:
>
> | Input | Output |
> |---|---|
> | ![input](outputs/contoh_input.jpg) | ![output](outputs/contoh_output.jpg) |

Contoh isi `outputs/waste_log.csv` setelah proses deteksi:

| timestamp | kategori_sampah | confidence |
|---|---|---|
| 2026-07-15T09:12:03 | organik | 0.92 |
| 2026-07-15T09:12:05 | anorganik | 0.88 |

Contoh ringkasan yang ditampilkan di terminal:
```
Total terdeteksi: 12 (organik: 7, anorganik: 5)
```

---

## 🛠️ Teknologi yang Digunakan

- [Ultralytics YOLO](https://docs.ultralytics.com/models) — model deteksi objek
- [Roboflow](https://roboflow.com/) — data labelling & dataset management
- OpenCV — pemrosesan gambar/video
- Python 3.10+

---

## 📄 Lisensi Dataset

Dataset berlisensi **CC BY 4.0** dari SISCER Project di Roboflow Universe. Wajib mencantumkan
atribusi sesuai ketentuan lisensi jika digunakan kembali.

---

## 👤 Penulis

Nama: ______________________
NIM: ______________________
Mata Kuliah: MC26 — UAS Project Computer Vision
