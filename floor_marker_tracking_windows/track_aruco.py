"""
track_aruco.py

Tracking posisi robot menggunakan ArUco marker (A3, DICT_4X4_50).
Kalibrasi intrinsik fisheye dan homography extrinsic diambil dari common.py.

Cara pakai:
  # Mode kamera (auto-detect kamera eksternal)
  python track_aruco.py

  # Mode video
  python track_aruco.py --video path/to/video.mp4

  # Mode folder gambar
  python track_aruco.py --image-dir path/to/images/

  # Pilih ID marker tertentu
  python track_aruco.py --marker-ids 0 1 2
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from common import (
    DEFAULT_HOMOGRAPHY_PATH,
    DEFAULT_INTRINSIC_PATH,
    DEFAULT_LINEARIZATION_PATH,
    DEFAULT_OUTPUT_DIR,
    PoseSmoother,
    build_undistort_maps,
    list_image_files,
    load_homography,
    load_intrinsic_npz,
    load_linearization,
    maybe_undistort,
    pixel_to_world_linearized,
)

# ══════════════════════════════════════════════════════════════════════════════
# ██  KONFIGURASI UTAMA                                                      ██
# ══════════════════════════════════════════════════════════════════════════════
CONFIG = {

    # ── Kamera ────────────────────────────────────────────────────────────────
    "camera_index": None,       # None = auto-detect kamera eksternal
    "camera_focus": 6,          # nilai manual focus (CAP_PROP_FOCUS)

    # ── ArUco ─────────────────────────────────────────────────────────────────
    # DICT_4X4_50: paling sedikit bit → sel paling besar → paling tahan blur
    "aruco_dict":      cv2.aruco.DICT_4X4_50,
    # Daftar ID marker yang diterima (kosong = terima semua ID)
    "marker_ids":      [],
    # Ukuran fisik sisi marker (meter) — sesuaikan dengan hasil cetak A3
    "marker_size_m":   0.262,

    # ── Detector params (dioptimalkan untuk kamera blur) ──────────────────────
    "thresh_win_min":  3,
    "thresh_win_max":  53,
    "thresh_win_step": 10,
    "min_perimeter_rate":    0.02,
    "poly_approx_accuracy":  0.08,

    # ── Pre-processing frame ──────────────────────────────────────────────────
    "clahe_clip":      2.0,     # clip limit CLAHE (0.0 = nonaktif)
    "clahe_grid":      8,       # grid size CLAHE
    "blur_kernel":     0,       # GaussianBlur kernel size (0 = nonaktif, harus ganjil)

    # ── Kalibrasi fisheye ─────────────────────────────────────────────────────
    "focal_scale":     0.85,
    "no_undistort":    False,

    # ── Smoothing pose ────────────────────────────────────────────────────────
    "smoother_alpha":  0.45,

    # ── Display / Preview ─────────────────────────────────────────────────────
    "show_preview":    True,
    "preview_scale":   1.5,
    "max_frames":      0,       # 0 = tanpa batas

    # ── Record video ──────────────────────────────────────────────────────────
    "record_video":    False,
    "record_fps":      25.0,
    "record_fourcc":   "mp4v",

    # ── Debug video ───────────────────────────────────────────────────────────
    "save_debug_video":   False,
    "debug_video_fps":    20.0,
    "debug_video_fourcc": "mp4v",

    # ── Debug frames ──────────────────────────────────────────────────────────
    "save_debug_frames":  False,
    "save_every_n_frames": 15,

    # ── CSV trajectory ────────────────────────────────────────────────────────
    "save_csv":        True,
}
# ══════════════════════════════════════════════════════════════════════════════

# Warna visualisasi (BGR)
_COLORS = [
    (0, 255, 0),    # hijau
    (0, 0, 255),    # merah
    (255, 120, 0),  # biru
    (0, 255, 255),  # kuning
    (255, 0, 255),  # magenta
]
COLOR_TEXT_OK = (0, 255, 120)
COLOR_TEXT_NO = (0, 0, 255)


# ── ArUco setup ───────────────────────────────────────────────────────────────

def build_detector(cfg: dict):
    aruco_dict = cv2.aruco.getPredefinedDictionary(cfg["aruco_dict"])
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin   = cfg["thresh_win_min"]
    params.adaptiveThreshWinSizeMax   = cfg["thresh_win_max"]
    params.adaptiveThreshWinSizeStep  = cfg["thresh_win_step"]
    params.minMarkerPerimeterRate     = cfg["min_perimeter_rate"]
    params.polygonalApproxAccuracyRate = cfg["poly_approx_accuracy"]
    return cv2.aruco.ArucoDetector(aruco_dict, params)


def preprocess(frame: np.ndarray, cfg: dict) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if cfg["clahe_clip"] > 0:
        clahe = cv2.createCLAHE(
            clipLimit=cfg["clahe_clip"],
            tileGridSize=(cfg["clahe_grid"], cfg["clahe_grid"]),
        )
        gray = clahe.apply(gray)
    k = cfg["blur_kernel"]
    if k > 0 and k % 2 == 1:
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return gray


def detect_aruco(
    detector,
    gray: np.ndarray,
    accepted_ids: list[int],
) -> list[dict]:
    corners, ids, _ = detector.detectMarkers(gray)
    results = []
    if ids is None:
        return results
    for i, marker_id in enumerate(ids.flatten()):
        if accepted_ids and int(marker_id) not in accepted_ids:
            continue
        c = corners[i][0]  # shape (4, 2)
        cx = float(c[:, 0].mean())
        cy = float(c[:, 1].mean())
        results.append({
            "id": int(marker_id),
            "corners": c,
            "center_px": (cx, cy),
        })
    return results


# ── Visualisasi ───────────────────────────────────────────────────────────────

def draw_marker(frame: np.ndarray, det: dict, color: tuple, world_xy: tuple | None) -> None:
    c = det["corners"].astype(int)
    cv2.polylines(frame, [c], isClosed=True, color=color, thickness=3)
    cx, cy = int(det["center_px"][0]), int(det["center_px"][1])
    cv2.circle(frame, (cx, cy), 6, color, -1)

    # Axis indicator: garis dari tengah ke sudut-0
    ax, ay = int(c[0][0]), int(c[0][1])
    cv2.arrowedLine(frame, (cx, cy), (ax, ay), color, 2, tipLength=0.3)

    label = f"ID {det['id']}"
    if world_xy:
        label += f"  ({world_xy[0]:.2f},{world_xy[1]:.2f})m"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    tx = max(4, min(cx - tw // 2, frame.shape[1] - tw - 8))
    ty = max(th + 8, cy - int(c[:, 1].max() - c[:, 1].min()) // 2 - 8)
    cv2.rectangle(frame, (tx - 3, ty - th - 4), (tx + tw + 3, ty + 4), (0, 0, 0), -1)
    cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)


def draw_status(frame: np.ndarray, text: str, origin: tuple, color=COLOR_TEXT_OK,
                scale: float = 0.60, thickness: int = 2) -> None:
    x, y = origin
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(frame, (x - 4, y - th - bl - 4), (x + tw + 4, y + bl + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


# ── Kamera / sumber frame ─────────────────────────────────────────────────────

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


def frame_source(args):
    if args.image_dir:
        files = list_image_files(args.image_dir, args.pattern)
        for idx, path in enumerate(files):
            frame = cv2.imread(str(path))
            if frame is not None:
                yield idx, frame, path.name
        return

    if args.video:
        cap = cv2.VideoCapture(str(args.video))
    else:
        cam_idx = args.camera if args.camera is not None else find_external_camera()
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_FOCUS, args.focus)
            print(f"[INFO] Kamera {cam_idx} | Autofocus: OFF | Focus: {cap.get(cv2.CAP_PROP_FOCUS):.0f}")

    if not cap.isOpened():
        raise RuntimeError("Tidak bisa membuka sumber input.")

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, frame, f"frame_{idx:06d}"
        idx += 1
    cap.release()


# ── Pose robot dari satu marker ───────────────────────────────────────────────

def marker_yaw(corners: np.ndarray) -> float:
    """Yaw dari arah sudut-0 ke sudut-1 (sisi atas marker)."""
    dx = corners[1][0] - corners[0][0]
    dy = corners[1][1] - corners[0][1]
    return math.atan2(dy, dx)


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def pose_to_start_frame(x, y, yaw, origin):
    ox, oy, oyaw = origin
    dx, dy = x - ox, y - oy
    c, s = math.cos(-oyaw), math.sin(-oyaw)
    return c * dx - s * dy, s * dx + c * dy, wrap_angle(yaw - oyaw)


# ── Argparse ──────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Track robot via ArUco + homography fisheye.")

    # Input
    g = p.add_mutually_exclusive_group(required=False)
    g.add_argument("--video", type=Path)
    g.add_argument("--image-dir", type=Path)
    g.add_argument("--camera", type=int, default=CONFIG["camera_index"])
    p.add_argument("--pattern", default="*.png")
    p.add_argument("--focus", type=int, default=CONFIG["camera_focus"])

    # ArUco
    p.add_argument("--marker-ids", type=int, nargs="+", default=CONFIG["marker_ids"],
                   help="ID marker yang diterima (kosong = semua)")
    p.add_argument("--marker-size", type=float, default=CONFIG["marker_size_m"],
                   help="Ukuran sisi marker dalam meter")

    # Kalibrasi
    p.add_argument("--homography", type=Path, default=DEFAULT_HOMOGRAPHY_PATH)
    p.add_argument("--linearization", type=Path, default=DEFAULT_LINEARIZATION_PATH)
    p.add_argument("--no-linearization", action="store_true")
    p.add_argument("--intrinsic", type=Path, default=DEFAULT_INTRINSIC_PATH)
    p.add_argument("--no-undistort", action="store_true", default=CONFIG["no_undistort"])
    p.add_argument("--focal-scale", type=float, default=CONFIG["focal_scale"])

    # Output
    _ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    p.add_argument("--output-csv", type=Path,
                   default=DEFAULT_OUTPUT_DIR / "trajectory_result" / f"trajectory_aruco_{_ts}.csv")
    p.add_argument("--debug-video", type=Path,
                   default=DEFAULT_OUTPUT_DIR / "recordings" / "debug_tracking_aruco.mp4")
    p.add_argument("--debug-frames", type=Path,
                   default=DEFAULT_OUTPUT_DIR / "debug_frames_aruco")

    # Record
    p.add_argument("--show", action="store_true", default=CONFIG["show_preview"])
    p.add_argument("--record", action="store_true", default=CONFIG["record_video"])
    p.add_argument("--record-dir", type=Path,
                   default=DEFAULT_OUTPUT_DIR / "recordings")
    p.add_argument("--record-fps", type=float, default=CONFIG["record_fps"])
    p.add_argument("--record-fourcc", type=str, default=CONFIG["record_fourcc"])
    p.add_argument("--save-debug-video", action="store_true", default=CONFIG["save_debug_video"])
    p.add_argument("--debug-video-fps", type=float, default=CONFIG["debug_video_fps"])
    p.add_argument("--debug-video-fourcc", type=str, default=CONFIG["debug_video_fourcc"])
    p.add_argument("--save-debug-frames", action="store_true", default=CONFIG["save_debug_frames"])
    p.add_argument("--save-every", type=int, default=CONFIG["save_every_n_frames"])
    p.add_argument("--save-csv", action="store_true", default=CONFIG["save_csv"])
    p.add_argument("--max-frames", type=int, default=CONFIG["max_frames"])

    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    is_camera_mode = not args.video and not args.image_dir
    if is_camera_mode:
        args.show = True

    # Detector ArUco
    detector = build_detector(CONFIG)
    accepted_ids = list(args.marker_ids)
    print(f"[INFO] ArUco dict   : DICT_4X4_50")
    print(f"[INFO] Accepted IDs : {accepted_ids if accepted_ids else 'semua'}")
    print(f"[INFO] Marker size  : {args.marker_size} m")

    # Homography extrinsic
    hdata = load_homography(args.homography)
    homography = hdata["H"]
    world_bounds = hdata.get("world_bounds")

    linearization = None
    if not args.no_linearization and args.linearization.exists():
        linearization = load_linearization(args.linearization)
        print(f"[INFO] Linearization: {args.linearization}")

    # Undistort maps fisheye intrinsic
    maps = None
    if not args.no_undistort:
        k, d, dim = load_intrinsic_npz(args.intrinsic)
        maps = build_undistort_maps(k, d, dim, args.focal_scale)
        print(f"[INFO] Undistort    : AKTIF (focal_scale={args.focal_scale})")
    else:
        print("[INFO] Undistort    : NONAKTIF")

    # Siapkan folder output
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.debug_video.parent.mkdir(parents=True, exist_ok=True)
    args.debug_frames.mkdir(parents=True, exist_ok=True)

    record_writer = None
    record_path = None
    if args.record:
        args.record_dir.mkdir(parents=True, exist_ok=True)
        _ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        record_path = args.record_dir / f"tracking_aruco_{_ts}.mp4"
        print(f"[INFO] Rekaman      : AKTIF → {record_path}")

    smoother = PoseSmoother(alpha=CONFIG["smoother_alpha"])
    run_start_epoch_s = time.time()
    run_start_iso = datetime.fromtimestamp(run_start_epoch_s).isoformat(timespec="milliseconds")
    start_t = time.perf_counter()
    fps_counter = 0
    fps_time = start_t
    fps_display = 0.0
    origin = None      # pose pertama yang valid → titik referensi (0,0,0)
    video_out = None

    print(f"[INFO] Save CSV     : {'AKTIF' if args.save_csv else 'NONAKTIF'}")
    print(f"[INFO] Run start    : {run_start_iso}")

    _csv_ctx = (
        args.output_csv.open("w", newline="", encoding="utf-8")
        if args.save_csv
        else contextlib.nullcontext()
    )

    with _csv_ctx as f:
        if args.save_csv:
            writer = csv.DictWriter(f, fieldnames=[
                "frame_index", "timestamp_s", "wall_time_epoch_s",
                "run_start_epoch_s", "run_start_iso", "source_name",
                "marker_id",
                "x_m", "y_m", "yaw_rad", "yaw_deg",
                "x_rel_m", "y_rel_m", "yaw_rel_rad", "yaw_rel_deg",
                "origin_x_m", "origin_y_m", "origin_yaw_rad", "origin_yaw_deg",
                "detected",
            ])
            writer.writeheader()

        for frame_idx, frame, source_name in frame_source(args):
            if args.max_frames and frame_idx >= args.max_frames:
                break

            frame = maybe_undistort(frame, maps)
            debug = frame.copy()
            gray = preprocess(frame, CONFIG)

            detections = detect_aruco(detector, gray, accepted_ids)

            # FPS
            fps_counter += 1
            now = time.perf_counter()
            if now - fps_time >= 1.0:
                fps_display = fps_counter / (now - fps_time)
                fps_counter = 0
                fps_time = now
            t = now - start_t
            wall_time_epoch_s = run_start_epoch_s + t

            # Gambar semua marker terdeteksi
            poses = []
            for det in detections:
                world_xy = pixel_to_world_linearized(homography, det["center_px"], linearization)
                color = _COLORS[det["id"] % len(_COLORS)]
                draw_marker(debug, det, color, world_xy)
                yaw = marker_yaw(det["corners"])
                poses.append((det["id"], world_xy[0], world_xy[1], yaw))

            # Pilih marker utama: ID terkecil dari yang terdeteksi
            best = None
            if poses:
                best = min(poses, key=lambda p: p[0])

            row_base = {
                "frame_index": frame_idx,
                "timestamp_s": f"{t:.6f}",
                "wall_time_epoch_s": f"{wall_time_epoch_s:.6f}",
                "run_start_epoch_s": f"{run_start_epoch_s:.6f}",
                "run_start_iso": run_start_iso,
                "source_name": source_name,
                "marker_id": "",
                "x_m": "", "y_m": "", "yaw_rad": "", "yaw_deg": "",
                "x_rel_m": "", "y_rel_m": "", "yaw_rel_rad": "", "yaw_rel_deg": "",
                "origin_x_m": "", "origin_y_m": "", "origin_yaw_rad": "", "origin_yaw_deg": "",
                "detected": 0,
            }

            if best is not None:
                mid, wx, wy, yaw = best
                wx, wy, yaw = smoother.update(wx, wy, yaw)

                if origin is None:
                    origin = (wx, wy, yaw)
                    print(
                        f"[INFO] Origin diset dari frame {frame_idx}, ID {mid}: "
                        f"x={wx:.4f} y={wy:.4f} yaw={math.degrees(yaw):.2f} deg"
                    )

                x_rel, y_rel, yaw_rel = pose_to_start_frame(wx, wy, yaw, origin)

                draw_status(debug,
                    f"ID {mid}  x={wx:.3f}m  y={wy:.3f}m  yaw={math.degrees(yaw):.1f}deg",
                    (15, 42), COLOR_TEXT_OK, scale=0.62)
                draw_status(debug,
                    f"rel: dx={x_rel:.3f}m  dy={y_rel:.3f}m  dyaw={math.degrees(yaw_rel):.1f}deg",
                    (15, 72), (200, 255, 200), scale=0.55)

                row_base.update({
                    "marker_id": mid,
                    "x_m": f"{wx:.6f}", "y_m": f"{wy:.6f}",
                    "yaw_rad": f"{yaw:.6f}", "yaw_deg": f"{math.degrees(yaw):.3f}",
                    "x_rel_m": f"{x_rel:.6f}", "y_rel_m": f"{y_rel:.6f}",
                    "yaw_rel_rad": f"{yaw_rel:.6f}", "yaw_rel_deg": f"{math.degrees(yaw_rel):.3f}",
                    "origin_x_m": f"{origin[0]:.6f}", "origin_y_m": f"{origin[1]:.6f}",
                    "origin_yaw_rad": f"{origin[2]:.6f}",
                    "origin_yaw_deg": f"{math.degrees(origin[2]):.3f}",
                    "detected": 1,
                })
            else:
                draw_status(debug,
                    f"NO MARKER DETECTED | acc_ids={accepted_ids if accepted_ids else 'all'}",
                    (15, 42), COLOR_TEXT_NO, scale=0.60)

            draw_status(debug,
                f"FPS: {fps_display:.1f} | ArUco 4x4_50 | {len(detections)} marker",
                (15, debug.shape[0] - 15), (200, 200, 200), scale=0.50, thickness=1)

            if args.save_csv:
                writer.writerow(row_base)

            if args.save_debug_video:
                if video_out is None:
                    h, w = debug.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*args.debug_video_fourcc)
                    video_out = cv2.VideoWriter(str(args.debug_video), fourcc, args.debug_video_fps, (w, h))
                video_out.write(debug)

            if args.record and record_path is not None:
                if record_writer is None:
                    h, w = debug.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*args.record_fourcc)
                    record_writer = cv2.VideoWriter(str(record_path), fourcc, args.record_fps, (w, h))
                record_writer.write(debug)

            if args.save_debug_frames and frame_idx % args.save_every == 0:
                cv2.imwrite(str(args.debug_frames / f"frame_{frame_idx:06d}.png"), debug)

            if args.show:
                if frame_idx == 0:
                    cv2.namedWindow("ArUco Tracker", cv2.WINDOW_NORMAL)
                    ph = int(debug.shape[0] * CONFIG["preview_scale"])
                    pw = int(debug.shape[1] * CONFIG["preview_scale"])
                cv2.resizeWindow("ArUco Tracker", pw, ph)
                cv2.imshow("ArUco Tracker", debug)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if video_out is not None:
        video_out.release()
    if record_writer is not None:
        record_writer.release()
        print(f"[OK] Rekaman: {record_path}")
    if args.show:
        cv2.destroyAllWindows()
    if args.save_csv:
        print(f"[OK] CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
