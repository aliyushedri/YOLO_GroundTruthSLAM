from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import DEFAULT_INTRINSIC_PATH, build_undistort_maps, load_intrinsic_npz, maybe_undistort
from track_markers_yolo import CONFIG, find_external_camera


WINDOW_NAME = "HSV Color Picker"
LAST_FRAME: np.ndarray | None = None
LAST_HSV: np.ndarray | None = None


def parse_args():
    parser = argparse.ArgumentParser(description="Klik frame untuk membaca nilai BGR/RGB/HSV.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=CONFIG["camera_index"],
                        help="Index kamera. Default sama dengan tracker YOLO: auto-detect kamera eksternal.")
    source.add_argument("--video", type=Path, help="Path video.")
    source.add_argument("--image", type=Path, help="Path gambar.")
    parser.add_argument("--focus", type=int, default=CONFIG["camera_focus"],
                        help="Nilai manual focus kamera, sama default tracker YOLO.")
    parser.add_argument("--intrinsic", type=Path, default=DEFAULT_INTRINSIC_PATH)
    parser.add_argument("--no-undistort", action="store_true", default=CONFIG["no_undistort"])
    parser.add_argument("--focal-scale", type=float, default=CONFIG["focal_scale"])
    parser.add_argument("--roi", type=int, default=7, help="Ukuran ROI rata-rata untuk klik kanan. Default: 7.")
    parser.add_argument("--scale", type=float, default=1.0, help="Skala tampilan. Default: 1.0.")
    return parser.parse_args()


def clamp_roi(x: int, y: int, radius: int, width: int, height: int):
    x0 = max(0, x - radius)
    x1 = min(width, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(height, y + radius + 1)
    return x0, y0, x1, y1


def describe_color(hsv_value: np.ndarray) -> str:
    h, s, v = [int(a) for a in hsv_value]
    if v < 45:
        return "black/dark"
    if s < 25 and v > 190:
        return "white"
    if s < 35:
        return "gray/low saturation"
    if h <= 10 or h >= 170:
        return "red"
    if h <= 25:
        return "orange"
    if h <= 35:
        return "yellow"
    if h <= 85:
        return "green"
    if h <= 100:
        return "cyan/light blue"
    if h <= 130:
        return "blue"
    if h <= 155:
        return "purple"
    return "pink/magenta"


def print_sample(x: int, y: int, roi_size: int | None = None):
    if LAST_FRAME is None or LAST_HSV is None:
        return

    height, width = LAST_FRAME.shape[:2]
    if not (0 <= x < width and 0 <= y < height):
        return

    if roi_size is None or roi_size <= 1:
        bgr = LAST_FRAME[y, x].astype(np.float64)
        hsv = LAST_HSV[y, x].astype(np.float64)
        label = "pixel"
    else:
        radius = max(1, roi_size // 2)
        x0, y0, x1, y1 = clamp_roi(x, y, radius, width, height)
        bgr = LAST_FRAME[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
        hsv = LAST_HSV[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
        label = f"roi {x1 - x0}x{y1 - y0}"

    bgr_i = np.round(bgr).astype(int)
    rgb_i = bgr_i[::-1]
    hsv_i = np.round(hsv).astype(int)
    print(
        f"[{label}] ({x},{y}) "
        f"BGR={bgr_i.tolist()} RGB={rgb_i.tolist()} HSV={hsv_i.tolist()} "
        f"guess={describe_color(hsv_i)}"
    )


def on_mouse(event, x, y, flags, param):
    roi_size = int(param["roi"])
    scale = float(param["scale"])
    px = int(round(x / scale))
    py = int(round(y / scale))

    if event == cv2.EVENT_LBUTTONDOWN:
        print_sample(px, py)
    elif event == cv2.EVENT_RBUTTONDOWN:
        print_sample(px, py, roi_size=roi_size)


def draw_help(frame: np.ndarray) -> np.ndarray:
    out = frame.copy()
    lines = [
        "Left click: pixel HSV | Right click: ROI average HSV",
        "ESC/q: exit | p: print center pixel",
    ]
    y = 24
    for line in lines:
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        y += 24
    return out


def show_frame(frame: np.ndarray, scale: float):
    global LAST_FRAME, LAST_HSV
    LAST_FRAME = frame.copy()
    LAST_HSV = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    shown = draw_help(frame)
    if scale != 1.0:
        shown = cv2.resize(shown, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imshow(WINDOW_NAME, shown)


def main():
    args = parse_args()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse, {"roi": args.roi, "scale": args.scale})

    maps = None
    if not args.no_undistort:
        k, d, dim = load_intrinsic_npz(args.intrinsic)
        maps = build_undistort_maps(k, d, dim, args.focal_scale)
        print(f"[INFO] Undistort aktif: {args.intrinsic} | focal_scale={args.focal_scale}")

    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise RuntimeError(f"Gagal membaca gambar: {args.image}")
        frame = maybe_undistort(frame, maps)
        while True:
            show_frame(frame, args.scale)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("p"):
                h, w = frame.shape[:2]
                print_sample(w // 2, h // 2)
        cv2.destroyAllWindows()
        return

    if args.video:
        source = str(args.video)
        cap = cv2.VideoCapture(source)
    else:
        cam_idx = args.camera if args.camera is not None else find_external_camera()
        source = cam_idx
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
            print(f"[INFO] Kamera {cam_idx} | Autofocus: ON")

    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka input: {source}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = maybe_undistort(frame, maps)
        show_frame(frame, args.scale)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("p"):
            h, w = frame.shape[:2]
            print_sample(w // 2, h // 2)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
