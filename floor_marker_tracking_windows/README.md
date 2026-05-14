# Standalone Windows Floor Marker Tracker

Tool ini tidak memakai ROS2. Input bisa dari folder gambar, video file, atau webcam OpenCV. Output utama berupa CSV trajectory, debug video, debug frame, dan plot pembanding manual terhadap CSV hasil SLAM/FAST-LIO.

## 1. Labelling kecil

Label yang dibutuhkan hanya pusat marker merah pada beberapa gambar dataset, bukan bounding box untuk training AI.

```powershell
python floor_marker_tracking_windows\label_floor_points.py --auto-suggest --max-images 30
```

Kontrol:

- Klik kiri: pilih pusat lingkaran merah.
- `ENTER`: terima titik.
- `s`: skip gambar.
- `q`: simpan lalu keluar.

Output label:

```text
floor_marker_tracking_windows\labels\floor_points.csv
```

Format CSV:

```csv
filename,pixel_x,pixel_y,grid_index,world_x_m,world_y_m,accepted
undistorted_0000.png,223,332,0,0.0,0.0,1
```

Koordinat world otomatis dibuat dari pola zigzag: `x` maju, `y` kiri, satu keramik `0.40 m`, default 5 titik per lane.

Contoh file kecil sudah disediakan di:

```text
floor_marker_tracking_windows\labels\example_floor_points.csv
```

## 2. Kalibrasi homography lantai

```powershell
python floor_marker_tracking_windows\calibrate_homography.py
```

Output:

```text
floor_marker_tracking_windows\calibration\homography.yaml
floor_marker_tracking_windows\calibration\homography_debug.png
```

Jika mean/median error masih besar, ulangi label pada titik yang salah. Target awal yang masuk akal: sekitar 3-5 cm jika klik pusat marker rapi.

## 3. Tracking marker merah-biru

Detector runtime sekarang mengutamakan marker berupa lingkaran warna di atas backing/kertas putih. Ini sengaja untuk menolak false positive seperti kulit, kursi, tape, atau benda lab lain yang warnanya mirip.

Dari folder gambar:

```powershell
python floor_marker_tracking_windows\track_markers.py --image-dir calibration_output\extrinsic_dataset --pattern "undistorted_*.png" --no-undistort
```

Dari video:

```powershell
python floor_marker_tracking_windows\track_markers.py --video path\to\video.mp4
```

Dari webcam:

```powershell
python floor_marker_tracking_windows\track_markers.py --camera 0 --show
```

Output:

```text
floor_marker_tracking_windows\outputs\trajectory_floor_marker.csv
floor_marker_tracking_windows\outputs\debug_tracking.mp4
floor_marker_tracking_windows\outputs\debug_frames\*.png
```

Asumsi default: merah adalah marker depan, biru adalah marker belakang, jarak titik tengah marker merah-biru `0.16 m`. Ubah jika jarak real robot berbeda:

```powershell
python floor_marker_tracking_windows\track_markers.py --camera 0 --front-rear-distance 0.16 --distance-tolerance 0.08
```

Jika marker terlalu blur atau terlalu banyak false positive, tuning awal yang paling penting:

```powershell
python floor_marker_tracking_windows\track_markers.py --camera 0 --min-circularity 0.50 --max-aspect-ratio 1.80 --min-area 150 --max-area 6000 --min-white-ratio 0.08
```

Jika marker tidak memakai backing putih, matikan filter ini:

```powershell
python floor_marker_tracking_windows\track_markers.py --camera 0 --no-white-backing
```

Untuk kasus marker biru/cyan tidak muncul, coba longgarkan filter bentuk dan backing:

```powershell
python floor_marker_tracking_windows\track_markers.py --camera 0 --min-white-ratio 0.05 --blue-min-circularity 0.25 --blue-max-aspect-ratio 2.60
```

Detector juga menjalankan jalur khusus marker robot: cari backing/kertas putih terlebih dahulu, lalu cari lingkaran merah/cyan di dalamnya. Ini membantu saat marker cyan tidak lolos threshold biru biasa.

Fallback tambahan untuk biru juga aktif: setelah marker merah ditemukan, kode mencari lingkaran biru secara lokal di sekitar marker merah. Ini menangani kasus mask biru menyatu dengan background sehingga contour global ditolak.

## 4. Bandingkan dengan SLAM / FAST-LIO

Siapkan CSV hasil SLAM dengan kolom posisi. Default nama kolom yang dibaca adalah `x_m` dan `y_m`.

```powershell
python floor_marker_tracking_windows\compare_trajectory.py --slam-csv path\to\slam_trajectory.csv
```

Jika kolom CSV SLAM berbeda:

```powershell
python floor_marker_tracking_windows\compare_trajectory.py --slam-csv slam.csv --slam-x pose_x --slam-y pose_y
```

## Roboflow / YOLOv8

Roboflow bisa dipakai nanti, tetapi belum perlu untuk tahap awal. Untuk YOLOv8, label minimalnya:

- `red_front_marker`
- `blue_rear_marker`

Pakai YOLOv8 hanya kalau OpenCV + homography + validasi bentuk + validasi jarak marker masih gagal pada kondisi lab nyata.
