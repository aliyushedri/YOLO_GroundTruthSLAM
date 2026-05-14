"""
test_fisheye_calibration.py

Preview fisheye calibration result by showing original and undistorted frames.

Run from dri_wsv2:
    python CalibrasiCameraFisheye/test_fisheye_calibration.py

Controls:
    q      : quit
    s      : save current original + undistorted preview
    +/-    : adjust focal scale
"""

import argparse
from pathlib import Path

import cv2
import numpy as np


# DEFAULT_CALIB_PATHS = [
#     Path("calibration_output/fisheye_charuco_calibration.npz"),
#     Path(__file__).resolve().parent / "calibration_output/fisheye_charuco_calibration.npz",
#     Path(__file__).resolve().parent.parent / "calibration_output/fisheye_charuco_calibration.npz",
# ]

DEFAULT_CALIB_PATHS = [
    Path(r"C:\Users\alyus\Documents\Pemrograman_Dri\AGV2_ACS\dri_wsv2\CalibrasiCameraFisheye\calibration_output\fisheye_charuco_calibration.npz"),
    Path(__file__).resolve().parent / "calibration_output/fisheye_charuco_calibration.npz",
    Path(__file__).resolve().parent.parent / "calibration_output/fisheye_charuco_calibration.npz",
]


def find_external_camera(max_index: int = 5) -> int:
    for idx in range(1, max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                print(f"External camera found at index {idx}")
                return idx
    print("No external camera found, using built-in camera (index 0).")
    return 0


def resolve_calibration_path(path_arg: str | None) -> Path:
    if path_arg:
        path = Path(path_arg)
        if path.exists():
            return path
        raise FileNotFoundError(f"Calibration file not found: {path}")

    for path in DEFAULT_CALIB_PATHS:
        if path.exists():
            return path

    searched = "\n".join(f"  - {path.resolve()}" for path in DEFAULT_CALIB_PATHS)
    raise FileNotFoundError(f"Calibration file not found. Searched:\n{searched}")


def load_calibration(path: Path):
    data = np.load(path)
    K = data["K"].astype(np.float64)
    D = data["D"].astype(np.float64)
    dim = tuple(int(x) for x in data["DIM"])
    rms = float(data["rms"]) if "rms" in data else None
    return K, D, dim, rms


def build_undistort_maps(K, D, dim, focal_scale):
    identity = np.eye(3)
    new_K = K.copy()
    new_K[0, 0] *= focal_scale
    new_K[1, 1] *= focal_scale

    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K,
        D,
        identity,
        new_K,
        dim,
        cv2.CV_16SC2,
    )
    return map1, map2


def draw_grid(frame, color=(0, 255, 255)):
    h, w = frame.shape[:2]
    for x in range(w // 4, w, w // 4):
        cv2.line(frame, (x, 0), (x, h), color, 1)
    for y in range(h // 4, h, h // 4):
        cv2.line(frame, (0, y), (w, y), color, 1)


def fit_to_dim(frame, dim):
    if frame.shape[1::-1] == dim:
        return frame
    return cv2.resize(frame, dim, interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calib", help="Path to fisheye_charuco_calibration.npz")
    parser.add_argument("--camera", type=int, default=None, help="Camera index")
    parser.add_argument("--focal-scale", type=float, default=0.95, help="Smaller=wider view, larger=more zoom")
    parser.add_argument("--image", help="Optional image path instead of live camera")
    args = parser.parse_args()

    calib_path = resolve_calibration_path(args.calib)
    K, D, dim, rms = load_calibration(calib_path)

    focal_scale = min(max(args.focal_scale, 0.2), 3.0)
    map1, map2 = build_undistort_maps(K, D, dim, focal_scale)

    print(f"Calibration : {calib_path.resolve()}")
    if rms is not None:
        print(f"RMS         : {rms:.4f}")
    print(f"DIM         : {dim}")
    print(f"Focal scale : {focal_scale:.2f}")

    if args.image:
        original = cv2.imread(args.image)
        if original is None:
            raise RuntimeError(f"Cannot read image: {args.image}")
        original = fit_to_dim(original, dim)
        undistorted = cv2.remap(original, map1, map2, interpolation=cv2.INTER_LINEAR)
        draw_grid(original)
        draw_grid(undistorted)
        preview = np.hstack([original, undistorted])
        cv2.imshow("Original | Undistorted", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    camera_id = args.camera if args.camera is not None else find_external_camera()
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera ID {camera_id}")

    # Matikan autofocus agar gambar stabil saat kalibrasi
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # 0 = off
    cap.set(cv2.CAP_PROP_FOCUS, 5)      # 0 = dekat, naikkan (mis. 30-50) jika objek jauh
    print(f"Autofocus   : OFF | Focus value: {cap.get(cv2.CAP_PROP_FOCUS):.0f}")

    save_dir = Path("calibration_output/test_preview")
    save_dir.mkdir(parents=True, exist_ok=True)
    save_index = 0

    print("Preview: left=original, right=undistorted")
    print("Press q=quit, s=save preview, -=wider view, +=more zoom")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read camera frame.")
            break

        frame = fit_to_dim(frame, dim)
        undistorted = cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)

        original_view = frame.copy()
        undistorted_view = undistorted.copy()
        draw_grid(original_view)
        draw_grid(undistorted_view)

        cv2.putText(original_view, "ORIGINAL", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(undistorted_view, f"UNDISTORTED scale={focal_scale:.2f}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        preview = np.hstack([original_view, undistorted_view])
        cv2.imshow("Fisheye calibration test", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            cv2.imwrite(str(save_dir / f"original_{save_index:03d}.png"), frame)
            cv2.imwrite(str(save_dir / f"undistorted_{save_index:03d}.png"), undistorted)
            print(f"Saved preview pair {save_index:03d} to {save_dir.resolve()}")
            save_index += 1
        if key in (ord("+"), ord("=")):
            focal_scale = min(focal_scale + 0.05, 3.0)
            map1, map2 = build_undistort_maps(K, D, dim, focal_scale)
            print(f"Focal scale: {focal_scale:.2f}")
        if key in (ord("-"), ord("_")):
            focal_scale = max(focal_scale - 0.05, 0.2)
            map1, map2 = build_undistort_maps(K, D, dim, focal_scale)
            print(f"Focal scale: {focal_scale:.2f}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
