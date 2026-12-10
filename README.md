# RedactLens: Privacy-First Visual Auto-Redaction Engine

[![CI](https://github.com/SulthanAndyno/RedactLens/actions/workflows/ci.yml/badge.svg)](https://github.com/SulthanAndyno/RedactLens/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

> **100% Local Computer Vision & OCR PII Redaction** untuk foto dan video pendek — mendeteksi serta menyensor wajah, plat nomor, dan teks sensitif (NIK, nomor HP, email) sebelum media dipublikasikan atau disimpan.

*(Catatan: Nama `RedactLens` adalah nama awal repo; dapat dengan mudah diubah ke alternatif lain seperti `VisiShield-PDP` jika ingin dipasangkan dengan proyek privasi data lainnya.)*

---

## Mengapa Project Ini Dibuat?

Foto dokumentasi, tangkapan layar, dan rekaman video pendek sering kali tidak sengaja membocorkan **Personally Identifiable Information (PII)** seperti wajah orang sekitar, plat nomor kendaraan, kartu identitas, maupun teks NIK/nomor telepon. Mengunggah media mentah ke API cloud untuk disensor justru menciptakan risiko kebocoran privasi baru.

**RedactLens** menyelesaikan masalah ini dengan pemrosesan **sepenuhnya lokal/offline** (selaras dengan semangat pelindungan data pada **UU PDP No. 27 Tahun 2022**), dilengkapi pelacakan temporal anti-flicker untuk video, kontrol *manual override*, penghapusan metadata EXIF/GPS, serta **Zero-PII Audit Log**.

---

## Fitur Utama (Target MVP — 3 Minggu)

- **Multi-Modal PII Detection:** Menggabungkan detektor objek visual (`face`, `license_plate`) dan `OCR + PII Analyzer` (`nik`, `phone`, `email`, pola kartu).
- **Video Temporal Tracking & Anti-Flicker:** Menjaga kotak sensor tetap stabil pada video menggunakan IoU/ByteTrack + persistence buffer + smoothing, serta mempertahankan track audio asli lewat `ffmpeg`.
- **Flexible Redaction Styles:** Mendukung *Gaussian Blur*, *Mosaic (Pixelation)*, dan *Solid Black Box* dengan margin *padding* aman.
- **Interactive Review & Manual Override:** Pratinjau *before/after* dengan opsi *un-redact* item tertentu atau tambah kotak manual tanpa perlu mengulang deteksi dari awal.
- **Metadata & EXIF Stripping:** Menghapus GPS, info perangkat, dan metadata container dari file output.
- **Zero-PII Audit Log:** Laporan JSON yang mencatat koordinat, kategori, dan statistik tanpa pernah menyimpan teks PII mentah.

---

## Profil Hardware & Lingkungan Target

Blueprint ini dioptimalkan khusus untuk mesin pengembangan berikut:
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM)
- **Strategi 4 GB VRAM:** Menjalankan model deteksi objek ringan (`YOLO` nano/small FP16) di `CUDA`, sementara modul `OCR` diisolasi ke `CPU` (atau *keyframe interval*) untuk mencegah benturan alokasi VRAM antar-framework (`PyTorch` + `PaddlePaddle`).
- **Python Environment:** Disarankan menggunakan **Python 3.11 / 3.12** via `uv` (`uv venv --python 3.12`) untuk kompatibilitas wheel CUDA/OCR terbaik (dibanding Python 3.14 bawaan sistem).
- **System Dependency:** `ffmpeg` & `ffprobe` (terpasang untuk pemrosesan audio/video).

---

## Indeks Dokumentasi

Seluruh dokumen perencanaan dan arsitektur berada di direktori [`docs/`](docs/):

1. **[01_PRD.md](docs/01_PRD.md)** — Product Requirements Document (Problem, Goals, User Stories, FR/NFR, Edge Cases).
2. **[02_ARCHITECTURE_AND_FLOWCHARTS.md](docs/02_ARCHITECTURE_AND_FLOWCHARTS.md)** — User Flow, Layered Architecture, Image/Video Pipeline, OCR PII Decision Flow, Sequence Diagram, dan Strategi Budget VRAM 4 GB.
3. **[03_ERD_AND_SCHEMAS.md](docs/03_ERD_AND_SCHEMAS.md)** — Entity Relationship Diagram (ERD), DDL SQLite, serta kontrak skema JSON/Pydantic.
4. **[04_COMPONENTS_AND_TECH_STACK.md](docs/04_COMPONENTS_AND_TECH_STACK.md)** — Struktur folder target, spesifikasi tiap modul inti, rekomendasi tech stack, dan kontrak CLI/REST API.
5. **[05_TESTING_AND_BENCHMARK.md](docs/05_TESTING_AND_BENCHMARK.md)** — Rencana unit test, integration test, serta protokol benchmark Recall, FPS, dan VRAM.
6. **[06_ROADMAP_3_WEEKS.md](docs/06_ROADMAP_3_WEEKS.md)** — Checklist pengerjaan manual 21 hari (Minggu 1–3) + Definition of Done.
7. **[schema.sql](docs/schema.sql)** — File SQLite DDL siap pakai.

---

## Quickstart & Menjalankan Aplikasi

```bash
# 1. Buat environment Python 3.12 dengan uv & install dependencies
uv venv --python 3.12
source .venv/bin/activate   # atau activate.fish di Fish shell
uv sync

# 2. Salin konfigurasi contoh
cp .env.example .env

# 3. Verifikasi GPU & FFmpeg
nvidia-smi
ffmpeg -version

# 4. (Opsional) Download bobot wajah ringan YuNet (~227 KB) ke models/
mkdir -p models
curl -fL -o models/face_detection_yunet_2023mar.onnx \
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```

### 1) Interactive Web UI (Streamlit)
```bash
.venv/bin/streamlit run src/ui/app.py
```

### 2) Headless REST API (FastAPI)
```bash
.venv/bin/uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

### 3) CLI Runner (Foto & Video)
```bash
.venv/bin/python -m scripts.cli presets
.venv/bin/python -m scripts.cli redact \
  --input data/samples/dummy_dokumen.png \
  --output data/outputs/dummy_safe.png \
  --preset preset_dokumen
```

### 4) Sampel Uji Dummy (`data/samples/`)
Repo ini menyertakan dua sampel dummy non-sensitif yang aman langsung dicoba lewat UI atau CLI:
- `data/samples/dummy_dokumen.png` — Dokumen uji berisi data fiktif (`NIK`, `No. HP`, `Email`, `No. Rekening BCA`) beserta kontrol negatif (`No. Resi` & `Total Belanja` tetap dibiarkan aman).
- `data/samples/dummy_video.mp4` — Klip video 3 detik (`1280x720`, 24 fps, dengan track audio) untuk menguji pelacakan temporal & `preserve_audio`.

### 5) Menjalankan Test, Linter & Benchmark
```bash
.venv/bin/pytest -v        # 86 tests passing
.venv/bin/ruff check .     # All checks passed
.venv/bin/python -m scripts.benchmark --images 4 --frames 12
```

---

## Hasil Benchmark Sintetis (`scripts/benchmark.py`)

Diukur langsung pada mesin target (**NVIDIA GeForce RTX 3050 Laptop GPU 4096 MiB**, `RapidOCR ONNX` di CPU):

- **Image Mean Latency (1080p):** `471.27 ms` (4 gambar)
- **Video Effective Throughput (720p):** `15.3 FPS` (12 frame)
- **Peak PyTorch CUDA VRAM:** `0.0 MiB` *(mode OCR CPU; bobot `face`/`license_plate` di `models/` bersifat opsional dan memakai CUDA FP16 saat diisi)*

| Kategori (Sintetis) | TP | FP | FN | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `email` | 4 | 0 | 0 | 100.0% | 100.0% |
| `nik` | 4 | 0 | 0 | 100.0% | 100.0% |
| `phone` | 4 | 0 | 0 | 100.0% | 100.0% |

---

## Bobot Model Opsional & Keterbatasan v1.0

- **Bobot Deteksi Wajah & Plat:** Untuk mengaktifkan deteksi wajah dan plat nomor di foto/video nyata, taruh bobot lokal di folder `models/` (mis. `models/yolov8n-face.pt` atau `models/face_detection_yunet_2023mar.onnx`, serta `models/license_plate_yolo.pt`).
- **Keterbatasan v1.0:** Belum mendukung sensor suara pada audio video, pengenalan identitas untuk *auto-whitelist*, maupun pembacaan tulisan tangan tipis yang sangat miring.
