"""
record_video.py

Rekam video dari kamera fisheye (undistorted) untuk keperluan dataset YOLO.
Menggunakan setting kamera yang sama dengan track_markers.py.

Folder output:
    outputs/recordings/

Controls:
    SPACE  : mulai / berhenti rekam
    s      : simpan frame saat ini sebagai gambar (manual snapshot)
    q      : keluar dan simpan video

Jalankan dari folder floor_marker_tracking_windows:
    python record_video.py
    python record_video.py --camera 2 --fps 15 --show-undistorted
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


# ── Path default ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INTRINSIC = PROJECT_ROOT / "calibration_output" / "fisheye_charuco_calibration.npz"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "yolo_dataset" / "Videos"


# ── Helpers ───────────────────────────────────────────────────────────────────
def find_external_camera(max_index: int = 5) -> int:
    for idx in range(1, max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                print(f"[INFO] Kamera eksternal ditemukan di index {idx}")
                return idx
    print("[INFO] Kamera eksternal tidak ditemukan, menggunakan index 0.")
    return 0


def load_intrinsic(path: Path):
    data = np.load(path)
    K = data["K"].astype(np.float64)
    D = data["D"].astype(np.float64)
    dim = tuple(int(x) for x in data["DIM"])
    return K, D, dim


def build_undistort_maps(K, D, dim, focal_scale: float):
    new_K = K.copy()
    new_K[0, 0] *= focal_scale
    new_K[1, 1] *= focal_scale
    return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), new_K, dim, cv2.CV_16SC2)


def overlay(frame, lines: list[str], recording: bool):
    for i, text in enumerate(lines):
        y = 30 + i * 28
        cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 80), 2, cv2.LINE_AA)
    if recording:
        # Indikator REC merah di pojok kanan atas
        h, w = frame.shape[:2]
        cv2.circle(frame, (w - 30, 25), 12, (0, 0, 220), -1)
        cv2.putText(frame, "REC", (w - 75, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2, cv2.LINE_AA)


def parse_args():
    parser = argparse.ArgumentParser(description="Rekam video kamera fisheye untuk dataset YOLO.")
    parser.add_argument("--camera", type=int, default=None, help="Index kamera (default: auto-detect)")
    parser.add_argument("--intrinsic", type=Path, default=DEFAULT_INTRINSIC)
    parser.add_argument("--focal-scale", type=float, default=0.85)
    parser.add_argument("--focus", type=int, default=5, help="Nilai manual focus (CAP_PROP_FOCUS).")
    parser.add_argument("--fps", type=float, default=20.0, help="FPS video output.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--show-undistorted", action="store_true",
                        help="Preview dan rekam frame undistorted (default: rekam raw + undistorted berdampingan).")
    parser.add_argument("--no-undistort", action="store_true", help="Nonaktifkan undistorsi, rekam raw saja.")
    parser.add_argument("--auto-record", action="store_true",
                        help="Langsung mulai rekam tanpa tekan SPACE.")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load kalibrasi ────────────────────────────────────────────────────────
    maps = None
    if not args.no_undistort and args.intrinsic.exists():
        K, D, dim = load_intrinsic(args.intrinsic)
        maps = build_undistort_maps(K, D, dim, args.focal_scale)
        print(f"[INFO] Kalibrasi intrinsic loaded: {args.intrinsic.name} | focal_scale={args.focal_scale}")
    elif not args.no_undistort:
        print(f"[WARN] File kalibrasi tidak ditemukan: {args.intrinsic}")
        print("[WARN] Merekam tanpa undistorsi.")

    # ── Buka kamera ──────────────────────────────────────────────────────────
    cam_idx = args.camera if args.camera is not None else find_external_camera()
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka kamera index {cam_idx}")

    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, args.focus)
    print(f"[INFO] Kamera {cam_idx} | Autofocus: OFF | Focus: {cap.get(cv2.CAP_PROP_FOCUS):.0f}")

    # ── Buat folder output ────────────────────────────────────────────────────
    args.output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = args.output_dir / "snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    # ── Baca frame pertama untuk info resolusi ────────────────────────────────
    ret, test_frame = cap.read()
    if not ret:
        raise RuntimeError("Tidak bisa membaca frame dari kamera.")

    if maps is not None:
        h_map = maps[0].shape[0]
        w_map = maps[0].shape[1]
        if test_frame.shape[1] != w_map or test_frame.shape[0] != h_map:
            test_frame = cv2.resize(test_frame, (w_map, h_map), interpolation=cv2.INTER_AREA)
        test_undis = cv2.remap(test_frame, maps[0], maps[1], cv2.INTER_LINEAR)
        record_h, record_w = test_undis.shape[:2]
    else:
        record_h, record_w = test_frame.shape[:2]

    print(f"[INFO] Resolusi rekaman: {record_w}x{record_h}")
    print(f"[INFO] Output dir: {args.output_dir.resolve()}")
    print("=" * 55)
    print("  SPACE = mulai/berhenti rekam")
    print("  s     = snapshot frame")
    print("  q     = keluar")
    print("=" * 55)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    recording = args.auto_record
    video_writer = None
    video_path = None
    frame_count = 0
    snap_count = 0

    if recording:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = args.output_dir / f"record_{ts}.mp4"
        video_writer = cv2.VideoWriter(str(video_path), fourcc, args.fps, (record_w, record_h))
        print(f"[REC] Merekam ke: {video_path}")

    window_name = "Record Video | SPACE=rec s=snap q=quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    # Set ukuran default window agar tidak terlalu kecil.
    # Memaksimalkan/resize window hanya mengubah tampilan preview,
    # TIDAK mempengaruhi resolusi frame yang direkam.
    display_w = min(record_w, 1280)
    display_h = int(record_h * display_w / max(record_w, 1))
    cv2.resizeWindow(window_name, display_w, display_h)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Gagal membaca frame, mencoba lagi...")
            continue

        # Undistort
        if maps is not None:
            if frame.shape[1] != record_w or frame.shape[0] != record_h:
                frame = cv2.resize(frame, (record_w, record_h), interpolation=cv2.INTER_AREA)
            display = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)
        else:
            display = frame.copy()

        # Tulis ke video jika sedang rekam
        if recording and video_writer is not None:
            video_writer.write(display)
            frame_count += 1

        # Overlay info
        status = "RECORDING" if recording else "STANDBY - tekan SPACE untuk mulai rekam"
        overlay(display, [status, f"Frame: {frame_count} | Snap: {snap_count}"], recording)

        cv2.imshow(window_name, display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord(" "):
            if not recording:
                # Mulai rekam
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                video_path = args.output_dir / f"record_{ts}.mp4"
                video_writer = cv2.VideoWriter(str(video_path), fourcc, args.fps, (record_w, record_h))
                frame_count = 0
                recording = True
                print(f"[REC] Mulai merekam: {video_path}")
            else:
                # Berhenti rekam
                recording = False
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
                print(f"[OK] Rekaman selesai: {video_path} ({frame_count} frames)")

        elif key == ord("s"):
            # Manual snapshot
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            snap_path = snapshot_dir / f"snap_{ts}.png"
            cv2.imwrite(str(snap_path), display)
            snap_count += 1
            print(f"[SNAP] {snap_path.name}")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"[OK] Video disimpan: {video_path} ({frame_count} frames)")
    cv2.destroyAllWindows()
    print(f"[OK] Snapshot: {snap_count} gambar di {snapshot_dir}")


if __name__ == "__main__":
    main()
