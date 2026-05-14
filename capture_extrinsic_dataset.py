"""
capture_extrinsic_dataset.py

Ambil gambar dari kamera fisheye yang sudah dikalibrasi intrinsic,
hasilnya disimpan sebagai dataset untuk kalibrasi extrinsic.

Folder output otomatis dibuat di:
    calibration_output/extrinsic_dataset/

Jalankan dari folder CalibrasiCameraFisheye:
    python capture_extrinsic_dataset.py

Controls:
    SPACE  : simpan gambar undistorted ke dataset
    p      : simpan pasangan (original + undistorted)
    r      : reset counter gambar
    q      : keluar
    +/-    : sesuaikan focal scale
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


# ── Path kalibrasi intrinsic ──────────────────────────────────────────────────
DEFAULT_CALIB_PATHS = [
    Path(r"C:\Users\alyus\Documents\Pemrograman_Dri\AGV2_ACS\dri_wsv2\CalibrasiCameraFisheye\calibration_output\fisheye_charuco_calibration.npz"),
    Path(__file__).resolve().parent / "calibration_output/fisheye_charuco_calibration.npz",
    Path(__file__).resolve().parent.parent / "calibration_output/fisheye_charuco_calibration.npz",
]

# ── Folder dataset extrinsic ──────────────────────────────────────────────────
OUTPUT_DIR = Path(__file__).resolve().parent / "calibration_output" / "extrinsic_dataset2"


# ─────────────────────────────────────────────────────────────────────────────
def find_external_camera(max_index: int = 5) -> int:
    for idx in range(1, max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                print(f"Kamera eksternal ditemukan di index {idx}")
                return idx
    print("Kamera eksternal tidak ditemukan, menggunakan index 0.")
    return 0


def resolve_calibration_path(path_arg: str | None) -> Path:
    if path_arg:
        p = Path(path_arg)
        if p.exists():
            return p
        raise FileNotFoundError(f"File kalibrasi tidak ditemukan: {p}")
    for p in DEFAULT_CALIB_PATHS:
        if p.exists():
            return p
    searched = "\n".join(f"  - {p.resolve()}" for p in DEFAULT_CALIB_PATHS)
    raise FileNotFoundError(f"File kalibrasi tidak ditemukan. Dicari di:\n{searched}")


def load_calibration(path: Path):
    data = np.load(path)
    K   = data["K"].astype(np.float64)
    D   = data["D"].astype(np.float64)
    dim = tuple(int(x) for x in data["DIM"])
    rms = float(data["rms"]) if "rms" in data else None
    return K, D, dim, rms


def build_undistort_maps(K, D, dim, focal_scale: float):
    new_K = K.copy()
    new_K[0, 0] *= focal_scale
    new_K[1, 1] *= focal_scale
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), new_K, dim, cv2.CV_16SC2
    )
    return map1, map2


def fit_to_dim(frame, dim):
    if frame.shape[1::-1] == dim:
        return frame
    return cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)


def overlay_info(frame, text_lines: list[str], start_y: int = 30, color=(0, 255, 120)):
    for i, text in enumerate(text_lines):
        y = start_y + i * 28
        cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
        cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)


def flash_saved(frame, msg: str):
    """Overlay teks 'SAVED' sebentar di tengah frame."""
    h, w = frame.shape[:2]
    cv2.putText(frame, msg, (w // 2 - 150, h // 2),
                cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 0, 0), 5)
    cv2.putText(frame, msg, (w // 2 - 150, h // 2),
                cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 220, 80), 3)


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Dataset capture untuk kalibrasi extrinsic")
    parser.add_argument("--calib",       help="Path ke file .npz kalibrasi intrinsic")
    parser.add_argument("--camera",      type=int,   default=None, help="Camera index")
    parser.add_argument("--focal-scale", type=float, default=0.85, help="Focal scale undistorsi")
    parser.add_argument("--focus",       type=int,   default=5,    help="Nilai manual focus (CAP_PROP_FOCUS)")
    parser.add_argument("--save-both",   action="store_true",      help="Simpan original+undistorted setiap capture")
    args = parser.parse_args()

    # ── Load kalibrasi ────────────────────────────────────────────────────────
    calib_path = resolve_calibration_path(args.calib)
    K, D, dim, rms = load_calibration(calib_path)
    focal_scale = min(max(args.focal_scale, 0.2), 3.0)
    map1, map2  = build_undistort_maps(K, D, dim, focal_scale)

    print("=" * 55)
    print(f"  Kalibrasi : {calib_path.name}")
    if rms is not None:
        print(f"  RMS       : {rms:.4f}")
    print(f"  DIM       : {dim}")
    print(f"  Focal sc  : {focal_scale:.2f}")
    print("=" * 55)

    # ── Buka kamera ──────────────────────────────────────────────────────────
    camera_id = args.camera if args.camera is not None else find_external_camera()
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka kamera ID {camera_id}")

    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_FOCUS, args.focus)
    print(f"  Autofocus : OFF | Focus = {cap.get(cv2.CAP_PROP_FOCUS):.0f}")

    # ── Buat folder dataset ───────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    orig_dir = OUTPUT_DIR / "original"
    orig_dir.mkdir(exist_ok=True)
    print(f"  Simpan ke : {OUTPUT_DIR.resolve()}")
    print("=" * 55)
    print("  SPACE = simpan undistorted | p = simpan pasangan")
    print("  +/-   = focal scale        | r = reset counter")
    print("  q     = keluar")
    print("=" * 55)

    # Hitung file yang sudah ada agar tidak overwrite
    existing = sorted(OUTPUT_DIR.glob("undistorted_*.png"))
    save_idx = int(existing[-1].stem.split("_")[-1]) + 1 if existing else 0

    flash_timer = 0
    flash_msg   = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Gagal membaca frame kamera.")
            break

        frame       = fit_to_dim(frame, dim)
        undistorted = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)

        # ── Preview ───────────────────────────────────────────────────────────
        preview_orig  = frame.copy()
        preview_undis = undistorted.copy()

        overlay_info(preview_orig,  ["ORIGINAL"], color=(200, 200, 200))
        overlay_info(preview_undis, [
            f"UNDISTORTED  scale={focal_scale:.2f}",
            f"Dataset: {save_idx} gambar tersimpan",
        ], color=(0, 220, 80))

        if flash_timer > 0:
            flash_saved(preview_undis, flash_msg)
            flash_timer -= 1

        preview = np.hstack([preview_orig, preview_undis])
        cv2.imshow("Extrinsic Dataset Capture  [SPACE=simpan | q=keluar]", preview)

        # ── Keyboard ──────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord(" "):   # Simpan undistorted saja
            fname = OUTPUT_DIR / f"undistorted_{save_idx:04d}.png"
            cv2.imwrite(str(fname), undistorted)
            print(f"  [SAVED] {fname.name}")
            flash_msg   = f"SAVED  undistorted_{save_idx:04d}.png"
            flash_timer = 25
            save_idx   += 1

        elif key == ord("p"):   # Simpan pasangan original + undistorted
            fname_u = OUTPUT_DIR / f"undistorted_{save_idx:04d}.png"
            fname_o = orig_dir   / f"original_{save_idx:04d}.png"
            cv2.imwrite(str(fname_u), undistorted)
            cv2.imwrite(str(fname_o), frame)
            print(f"  [SAVED PAIR] {fname_u.name}  +  original/{fname_o.name}")
            flash_msg   = f"SAVED PAIR  #{save_idx:04d}"
            flash_timer = 25
            save_idx   += 1

        elif key == ord("r"):   # Reset counter
            save_idx = 0
            print("  Counter reset ke 0")

        elif key in (ord("+"), ord("=")):
            focal_scale = min(focal_scale + 0.05, 3.0)
            map1, map2  = build_undistort_maps(K, D, dim, focal_scale)
            print(f"  Focal scale: {focal_scale:.2f}")

        elif key in (ord("-"), ord("_")):
            focal_scale = max(focal_scale - 0.05, 0.2)
            map1, map2  = build_undistort_maps(K, D, dim, focal_scale)
            print(f"  Focal scale: {focal_scale:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSelesai. Total gambar tersimpan: {save_idx}")
    print(f"Lokasi dataset: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
