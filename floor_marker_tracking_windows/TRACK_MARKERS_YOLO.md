# track_markers_yolo.py — Dokumentasi

Tracking marker **depan** dan **belakang** AGV menggunakan model **YOLOv26** (Ultralytics)
dengan konversi pixel → koordinat dunia (meter) via **homography** yang sudah dikalibrasi.

---

## Daftar Isi
1. [Prasyarat & Instalasi](#1-prasyarat--instalasi)
2. [Struktur File](#2-struktur-file)
3. [Mode Penggunaan](#3-mode-penggunaan)
4. [Semua Argumen Command Line](#4-semua-argumen-command-line)
5. [Cara Record Video Tracking](#5-cara-record-video-tracking)
6. [Trajectory / Path Robot](#6-trajectory--path-robot)
7. [Format Output CSV](#7-format-output-csv)
8. [Tips & Troubleshooting](#8-tips--troubleshooting)

---

## 1. Prasyarat & Instalasi

```bash
pip install ultralytics opencv-python numpy PyYAML
```

> **Catatan Intel Arc / tanpa GPU NVIDIA:**
> PyTorch CPU-only cukup. Gunakan model OpenVINO untuk performa lebih baik.

### Export model ke OpenVINO (opsional, lebih cepat di Intel Arc)

```bash
# Jalankan dari folder floor_marker_tracking_windows/
yolo export model="Yolo_model/best.pt" format=openvino
```

Hasil ekspor tersimpan di: `Yolo_model/best_openvino_model/`

---

## 2. Struktur File

```
floor_marker_tracking_windows/
├── track_markers_yolo.py        ← script utama
├── common.py                    ← utilitas undistort, homography, dll
├── Yolo_model/
│   ├── best.pt                  ← model PyTorch
│   └── best_openvino_model/     ← model OpenVINO (default, lebih cepat)
├── calibration/
│   └── homography.yaml          ← matriks homography pixel→meter
└── outputs/
    ├── trajectory_yolo.csv      ← output trajectory robot
    ├── debug_tracking_yolo.mp4  ← video debug (semua frame)
    └── recordings/
        └── tracking_yolo_YYYYMMDD_HHmmss.mp4  ← rekaman per sesi
```

---

## 3. Mode Penggunaan

### ▶ Mode Kamera (default — auto-detect kamera eksternal)

```bash
python track_markers_yolo.py
```

- Otomatis mencari kamera eksternal (index 1, 2, ...) lalu fallback ke index 0
- **Show** dan **Record** aktif otomatis di mode kamera

### ▶ Kamera dengan index spesifik

```bash
python track_markers_yolo.py --camera 1
```

### ▶ Dari file video

```bash
python track_markers_yolo.py --video outputs/recordings/tracking_yolo_20260505_120000.mp4
```

### ▶ Dari folder gambar

```bash
python track_markers_yolo.py --image-dir path/to/images/ --pattern "*.png"
```

### ▶ Dengan model PyTorch (bukan OpenVINO)

```bash
python track_markers_yolo.py --model Yolo_model/best.pt
```

---

## 4. Semua Argumen Command Line

### 🤖 Model YOLO

| Argumen | Default | Keterangan |
|---------|---------|------------|
| `--model` | `Yolo_model/best_openvino_model` | Path model `.pt` atau folder OpenVINO |
| `--conf` | `0.25` | Confidence threshold deteksi YOLO |
| `--iou` | `0.45` | IoU threshold untuk NMS |
| `--imgsz` | `640` | Ukuran input gambar YOLO (pixel) |
| `--device` | `cpu` | Device: `cpu` (default), `0` = GPU NVIDIA pertama |
| `--cls-depan` | `1` | Index class "depan" di model |
| `--cls-belakang` | `0` | Index class "belakang" di model |

### 📷 Sumber Input *(pilih salah satu)*

| Argumen | Keterangan |
|---------|------------|
| *(tanpa argumen)* | Mode kamera — auto-detect eksternal |
| `--camera N` | Kamera dengan index N |
| `--video PATH` | File video `.mp4` / `.avi` |
| `--image-dir PATH` | Folder berisi gambar |
| `--pattern "*.png"` | Pola nama file gambar (default: `*.png`) |

### 📐 Kalibrasi

| Argumen | Default | Keterangan |
|---------|---------|------------|
| `--homography` | `calibration/homography.yaml` | File homography pixel→meter |
| `--intrinsic` | `../../calibration_output/fisheye_charuco_calibration.npz` | Parameter intrinsik kamera |
| `--no-undistort` | off | Nonaktifkan undistort fisheye |
| `--focal-scale` | `0.85` | Skala focal length undistort |

### 🔗 Parameter Pairing Marker

| Argumen | Default | Keterangan |
|---------|---------|------------|
| `--front-rear-distance` | `0.28` | Jarak fisik marker depan-belakang (meter) |
| `--distance-tolerance` | `0.08` | Toleransi jarak (meter) — range: `0.20–0.36 m` |
| `--disable-world-bounds` | off | Nonaktifkan filter batas area kalibrasi |

> **Penting:** Jika "NO VALID PAIR" terus muncul, periksa pesan diagnostik baris ke-2 di layar.
> - `dist=X.XXm` → sesuaikan `--front-rear-distance`
> - `OOB(x, y)` → tambahkan `--disable-world-bounds`

### 💾 Output

| Argumen | Default | Keterangan |
|---------|---------|------------|
| `--output-csv` | `outputs/trajectory_yolo.csv` | File CSV trajectory robot |
| `--debug-video` | `outputs/debug_tracking_yolo.mp4` | Video debug semua frame |
| `--debug-frames` | `outputs/debug_frames_yolo/` | Folder frame debug |
| `--save-every` | `15` | Simpan frame debug tiap N frame |

### 🎥 Tampilan & Rekaman

| Argumen | Default | Keterangan |
|---------|---------|------------|
| `--show` | off | Tampilkan preview window |
| `--record` | off | Rekam video tracking ke folder recordings |
| `--record-dir` | `outputs/recordings/` | Folder output rekaman |
| `--focus` | `5` | Manual focus kamera (CAP_PROP_FOCUS) |
| `--max-frames` | `0` | Batas frame (0 = tanpa batas) |

---

## 5. Cara Record Video Tracking

Video tracking **direkam otomatis** saat mode kamera aktif (tanpa `--video` / `--image-dir`).

### Rekaman otomatis (mode kamera)

```bash
python track_markers_yolo.py
```

File tersimpan di: `outputs/recordings/tracking_yolo_YYYYMMDD_HHmmss.mp4`

### Rekam saat proses video (mode replay)

```bash
python track_markers_yolo.py --video input.mp4 --record --show
```

### Rekam ke folder custom

```bash
python track_markers_yolo.py --record --record-dir D:/hasil_tracking/
```

### Tekan `Q` untuk berhenti dan simpan rekaman

Saat window preview aktif, tekan **Q** untuk berhenti.
Rekaman tersimpan otomatis saat script berhenti.

---

## 6. Trajectory / Path Robot

### File CSV Trajectory

Semua pose robot tersimpan di `outputs/trajectory_yolo.csv`. Isi file:

```
frame_index, timestamp_s, source_name,
x_m, y_m, yaw_rad, yaw_deg,
depan_x_m, depan_y_m, belakang_x_m, belakang_y_m,
depan_conf, belakang_conf,
marker_distance_m, confidence, detected
```

| Kolom | Keterangan |
|-------|------------|
| `x_m`, `y_m` | Posisi **tengah** robot dalam koordinat dunia (meter) |
| `yaw_rad`, `yaw_deg` | Orientasi (yaw) robot — 0° = arah sumbu X |
| `depan_x_m`, `depan_y_m` | Posisi marker depan (meter) |
| `belakang_x_m`, `belakang_y_m` | Posisi marker belakang (meter) |
| `marker_distance_m` | Jarak terukur antar dua marker (meter) |
| `confidence` | Nilai kepercayaan deteksi (0.0–1.0) |
| `detected` | `1` = pair valid ditemukan, `0` = tidak ada |

### Visualisasi Trajectory dengan Python

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("outputs/trajectory_yolo.csv")
valid = df[df["detected"] == 1]

plt.figure(figsize=(10, 8))
plt.plot(valid["x_m"], valid["y_m"], "b-o", markersize=3, label="Path robot")
plt.scatter(valid["x_m"].iloc[0], valid["y_m"].iloc[0], c="green", s=100, label="Start", zorder=5)
plt.scatter(valid["x_m"].iloc[-1], valid["y_m"].iloc[-1], c="red", s=100, label="End", zorder=5)
plt.xlabel("X (meter)")
plt.ylabel("Y (meter)")
plt.title("Trajectory Robot AGV")
plt.legend()
plt.axis("equal")
plt.grid(True)
plt.savefig("trajectory.png", dpi=150)
plt.show()
```

### Sistem Koordinat

```
        Y (meter)
        ^
        |
        |    [Area kalibrasi: 0–1.6m × 0–5.6m]
        |
        +-----------> X (meter)
       (0,0)
```

- **X** = arah samping (lebar ruangan)
- **Y** = arah maju (panjang ruangan)
- **Yaw = 0°** = robot menghadap arah +X
- **Yaw = 90°** = robot menghadap arah +Y (maju)

---

## 7. Format Output CSV

Contoh isi file `trajectory_yolo.csv`:

```csv
frame_index,timestamp_s,source_name,x_m,y_m,yaw_rad,yaw_deg,depan_x_m,depan_y_m,belakang_x_m,belakang_y_m,depan_conf,belakang_conf,marker_distance_m,confidence,detected
0,0.000123,frame_000000,,,,,,,,,,,0.000,0
1,0.082451,frame_000001,0.823411,2.145623,1.570796,90.000,0.823411,2.281623,0.823411,2.009623,0.972,0.965,0.272000,0.968,1
```

---

## 8. Tips & Troubleshooting

### ❌ NO VALID PAIR — dist=X.XXm

Jarak marker tidak cocok. Ukur ulang jarak fisik marker di robot dan sesuaikan:

```bash
python track_markers_yolo.py --front-rear-distance 0.28 --distance-tolerance 0.10
```

### ❌ NO VALID PAIR — depan OOB / belakang OOB

Robot berada di luar area kalibrasi homography. Nonaktifkan batas:

```bash
python track_markers_yolo.py --disable-world-bounds
```

### ❌ ValueError: Invalid CUDA device=0

Tidak ada GPU NVIDIA (Intel Arc tidak support CUDA). Gunakan CPU:

```bash
python track_markers_yolo.py --device cpu
```

### 🐌 FPS terlalu rendah

Gunakan model OpenVINO dan kurangi resolusi:

```bash
python track_markers_yolo.py --imgsz 320
```

### 🔁 Memutar ulang rekaman dengan tracking

```bash
python track_markers_yolo.py \
  --video outputs/recordings/tracking_yolo_20260505_114749.mp4 \
  --show \
  --no-undistort
```

### 📊 Hitung statistik trajectory

```python
import pandas as pd
import numpy as np

df = pd.read_csv("outputs/trajectory_yolo.csv")
valid = df[df["detected"] == 1].copy()

# Hitung jarak tempuh total
dx = valid["x_m"].diff()
dy = valid["y_m"].diff()
valid["step_m"] = np.sqrt(dx**2 + dy**2)
total_distance = valid["step_m"].sum()

duration = valid["timestamp_s"].iloc[-1] - valid["timestamp_s"].iloc[0]
avg_speed = total_distance / duration if duration > 0 else 0

print(f"Total jarak : {total_distance:.3f} m")
print(f"Durasi      : {duration:.1f} s")
print(f"Kec. rata²  : {avg_speed*100:.1f} cm/s")
```
