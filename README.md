## Sistem Deteksi & Sortir Sampah Organik-Anorganik (YOLO)

Sistem Computer Vision untuk mendeteksi dan mengklasifikasikan sampah ke
dalam kategori **organik** dan **anorganik** dari gambar/video, menggunakan
model **YOLO (Ultralytics)**, lengkap dengan **tampilan web interaktif**
(Streamlit) dan pencatatan log otomatis.

> Tugas UAS — Mata Kuliah Computer Vision (MC26)
> Pendekatan: Data Gathering → Data Labelling (Roboflow) → Modelling (YOLO) → Inference → Web App

---

## atar Belakang / Masalah

Pemilahan sampah organik dan anorganik di banyak tempat masih dilakukan
secara manual, sehingga sering tercampur dan menghambat proses daur ulang
maupun pengolahan sampah organik. Proyek ini membangun sistem otomatis
berbasis Computer Vision yang dapat **mendeteksi jenis sampah** dari
gambar/video, sehingga proses pemilahan dapat dibantu secara otomatis,
tercatat datanya, dan dapat diakses lewat antarmuka web yang mudah dipakai.

---

## Fungsi / Fitur

- **Deteksi & klasifikasi sampah** ke dalam 2 kategori: **Organik** dan **Anorganik** menggunakan model YOLOv8n.
- **Tampilan Web interaktif** (Streamlit) — upload gambar/video langsung lewat browser, tanpa perlu command line.
- **Mendukung input gambar tunggal, banyak gambar sekaligus, folder, video, bahkan campuran gambar+video** dalam satu perintah (lewat `detect.py`) maupun lewat web.
- **Object tracking** pada video (setiap objek sampah diberi ID unik agar tidak tercatat berulang antar-frame).
- **Logging otomatis** ke file CSV (timestamp, kategori sampah, confidence), bisa dilihat dan didownload langsung dari web.
- **Ringkasan jumlah** sampah organik vs anorganik yang terdeteksi, ditampilkan sebagai metrik dan grafik.
- **Output visual**: gambar/video hasil anotasi dengan kotak berwarna berbeda per kategori (hijau = organik, oranye = anorganik).

---

## Struktur Proyek

```
DETEKSI_SAMPAH/
├── data/
│   └── data.yaml.example        # contoh konfigurasi dataset
├── dokumentasi/                  # screenshot tampilan & hasil uji coba
├── notebooks/
│   └── Training_Model.ipynb     # training model di Google Colab (GPU gratis)
├── src/
│   ├── app.py                   # tampilan Web (Streamlit) — rekomendasi utama
│   ├── download_dataset.py      # unduh dataset dari Roboflow
│   ├── train.py                 # training model YOLO
│   ├── detect.py                # inference lewat CLI: gambar/video/folder/campuran
│   ├── detect_image.py          # inference khusus satu gambar (CLI)
│   ├── detect_video.py          # inference khusus satu video (CLI)
│   └── utils.py                 # logging & pewarnaan kotak deteksi
├── runs/
│   └── detect/waste_sorting/weights/
│       └── best.pt              # model hasil training (~6MB)
├── outputs/                      # hasil deteksi & log CSV (dibuat otomatis)
├── test1.jpg, test2.jpg, test_vidio1.mp4   # contoh file uji coba
├── requirements.txt
└── README.md
```

---

## Instalasi

1. **Clone repository**
   ```bash
   git clone https://github.com/damarmuslih/DETEKSI_SAMPAH.git
   cd DETEKSI_SAMPAH
   ```

2. **Buat virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\Activate.ps1     # Windows (PowerShell)
   # source venv/bin/activate    # Mac/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **(Opsional) Buat akun Roboflow** di https://roboflow.com kalau ingin mengunduh ulang dataset atau melatih ulang model.

---

## Cara Kerja

### 1. Data Gathering
Dataset yang digunakan: **Sampah Organik dan Anorganik** (publik, lisensi CC BY 4.0) dari Roboflow Universe, versi 4:
https://universe.roboflow.com/siscer-project/sampah-organik-dan-anorganik/dataset/4

```bash
python src/download_dataset.py --api-key YOUR_API_KEY
```

**Rincian dataset (versi 4, sudah termasuk augmentasi otomatis dari Roboflow):**

| Split | Jumlah Gambar |
|---|---|
| Train      | 1.025 |
| Validation | 98 |
| Test       | 56 |
| **Total**  | **±1.179** |

**Kelas (2 kategori):** `Organik`, `Anorganik`

> **Catatan tentang definisi kategori:** dataset ini mengelompokkan sampah berdasarkan sifat mudah terurai, bukan semata bahan pembungkusnya. Sub-kategori **kertas, kardus, kayu, tissue, dan daun** masuk **Organik**; sedangkan **botol plastik, kaleng, kaca, dan besi/baja** masuk **Anorganik**. Konsekuensinya, produk yang secara fisik dibungkus plastik (misal kemasan tissue) tetap terklasifikasi sebagai *Organik* karena mengikuti kategori objeknya, bukan bahan pembungkusnya.

### 2. Data Labelling & Preparation
Dataset sudah dilabeli (bounding box + kategori) menggunakan Roboflow. Format anotasi otomatis diunduh dalam format YOLO (`.txt` + `data.yaml`).

### 3. Modelling (Training)
Melatih model **YOLOv8n** (transfer learning dari `yolov8n.pt`) di Google Colab menggunakan `notebooks/Training_Model.ipynb` (GPU Tesla T4 gratis), 30 epoch, image size 640×640, batch size 16.

Model terbaik tersimpan di:
`runs/detect/waste_sorting/weights/best.pt`

**Hasil evaluasi model (data validasi):**

| Metrik | Skor |
|---|---|
| Precision | 0.998 |
| Recall    | 1.0 |
| mAP50     | 0.995 |
| mAP50-95  | 0.783 |

### 4. Inference

**A. Lewat Web App**

```bash
streamlit run src/app.py
```
Browser akan otomatis terbuka di `http://localhost:8501`. Tinggal upload gambar/video lewat tab **Deteksi Gambar** atau **Deteksi Video**, hasil dan riwayat deteksi bisa dilihat di tab **Log Riwayat**.

**B. Lewat Command Line**

```bash
# Satu gambar
python src/detect.py --weights runs/detect/waste_sorting/weights/best.pt --source test1.jpg

# Banyak gambar / campur gambar & video
python src/detect.py --weights runs/detect/waste_sorting/weights/best.pt --source test1.jpg test2.jpg test_vidio1.mp4
```

**Alur proses inference:**
```
Input (gambar/video, lewat Web atau CLI)
      │
      ▼
Model YOLO mendeteksi objek sampah & mengklasifikasikan kategorinya
      │
      ▼
Hasil dianotasi (kotak berwarna sesuai kategori + label)
      │
      ▼
Dicatat ke waste_log.csv (timestamp, kategori, confidence)
      │
      ▼
Ditampilkan di Web / disimpan di folder outputs/
```

---

## Tampilan Hasil

### Tampilan Awal Web App

| Deteksi Gambar | Deteksi Video |
|---|---|
| ![tampilan awal deteksi gambar](dokumentasi/tampilan%20awal%20deteksi%20gambar.png) | ![tampilan awal deteksi video](dokumentasi/tampilan%20awal%20deteksi%20vidio.png) |

### Hasil Deteksi Gambar

**Contoh 1 — Daun kering (terdeteksi benar: Organik, confidence 0.86)**
![hasil deteksi daun](dokumentasi/test_gambar1.png)

**Contoh 2 — Tumpukan kaleng (terdeteksi benar: Anorganik, confidence 0.89)**
![hasil deteksi kaleng](dokumentasi/test_gambar2.png)

### Hasil Deteksi Video

![hasil deteksi video](dokumentasi/test_vidio1.png)

### Log Riwayat Deteksi

![tampilan log riwayat](dokumentasi/tampilan_riwayat.png)

Contoh isi `waste_log.csv`:

| timestamp | kategori_sampah | confidence |
|---|---|---|
| 2026-07-16T21:27:10 | organik | 0.86 |
| 2026-07-16T21:26:01 | anorganik | 0.89 |
| 2026-07-16T21:23:01 | anorganik | 0.71 |

---

## Keterbatasan Model (Catatan Evaluasi)

Selama pengujian dengan foto yang diambil sendiri (bukan dari dataset asli), ditemukan bahwa:

- **Model sangat akurat (Precision 0.998, Recall 1.0) pada data validasi/test dari dataset training**, dan **tetap akurat pada foto baru yang gaya pengambilannya mirip dataset** (misalnya: banyak objek sejenis dalam satu bidang pandang, pencahayaan natural/outdoor) — terbukti dari `test_gambar1.jpg` dan `test_gambar2.jpg` di atas yang keduanya terdeteksi benar.
- **Akurasi dapat menurun pada foto dengan kondisi berbeda dari dataset training** — misalnya objek tunggal yang dipegang tangan, dengan background lantai keramik dan pencahayaan indoor — karena keterbatasan jumlah dan variasi data training (±1.179 gambar untuk 2 kelas).
- Ini adalah keterbatasan umum pada model deep learning dengan dataset berukuran kecil-menengah: model belajar pola visual spesifik dari data training, dan generalisasinya ke kondisi baru bergantung pada seberapa mirip kondisi tersebut dengan data yang dipelajari.

**Rencana pengembangan lebih lanjut:** menambahkan foto sampah dari kondisi nyata (background bervariasi, pencahayaan berbeda) ke dataset training melalui Roboflow, lalu melatih ulang model untuk meningkatkan generalisasi.

---

## Teknologi yang Digunakan

- [Ultralytics YOLO](https://docs.ultralytics.com/models) — model deteksi objek (YOLOv8n)
- [Roboflow](https://roboflow.com/) — data labelling & dataset management
- [Streamlit](https://streamlit.io/) — tampilan web interaktif
- OpenCV — pemrosesan gambar/video
- Python 3.10+
- Google Colab — training dengan GPU gratis

---

## Lisensi Dataset

Dataset berlisensi **CC BY 4.0** dari SISCER Project di Roboflow Universe. Wajib mencantumkan
atribusi sesuai ketentuan lisensi jika digunakan kembali.

---

## Penulis

Nama:IBNU DAMAR MUSLIH
NIM:2305101085
Mata Kuliah: MC26 — UAS Project Computer Vision
