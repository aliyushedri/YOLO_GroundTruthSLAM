from __future__ import annotations

import argparse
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
    MarkerDetection,
    PoseSmoother,
    build_undistort_maps,
    cleanup_mask,
    draw_detection,
    list_image_files,
    load_homography,
    load_intrinsic_npz,
    load_linearization,
    maybe_undistort,
    pixel_to_world_linearized,
    white_backing_ratio,
)


FRONT_COLOR_NAME = "orange"
REAR_COLOR_NAME = "royal_blue"
FRONT_DRAW_COLOR = (0, 120, 255)      # BGR orange
REAR_DRAW_COLOR = (255, 87, 0)        # BGR royal blue


def find_external_camera(max_index: int = 5) -> int:
    """Cari kamera eksternal mulai index 1, fallback ke 0."""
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


def parse_args():
    parser = argparse.ArgumentParser(description="Track marker orange depan dan royal-blue belakang tanpa ROS2.")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--video", type=Path)
    group.add_argument("--image-dir", type=Path)
    group.add_argument("--camera", type=int, help="Index kamera (default: auto-detect kamera eksternal)")
    parser.add_argument("--pattern", default="*.png")
    parser.add_argument("--homography", type=Path, default=DEFAULT_HOMOGRAPHY_PATH)
    parser.add_argument("--linearization", type=Path, default=DEFAULT_LINEARIZATION_PATH)
    parser.add_argument("--no-linearization", action="store_true")
    parser.add_argument("--intrinsic", type=Path, default=DEFAULT_INTRINSIC_PATH)
    parser.add_argument("--no-undistort", action="store_true")
    parser.add_argument("--focal-scale", type=float, default=0.85)
    parser.add_argument("--front-rear-distance", type=float, default=0.28, help="Jarak titik tengah marker depan-belakang pada robot, meter.")
    parser.add_argument("--distance-tolerance", type=float, default=0.08, help="Toleransi jarak marker, meter.")
    parser.add_argument("--min-area", type=float, default=250.0)
    parser.add_argument("--max-area", type=float, default=4000000.0)
    parser.add_argument("--min-circularity", type=float, default=0.35)
    parser.add_argument("--max-aspect-ratio", type=float, default=2.00)
    parser.add_argument("--rear-min-circularity", "--blue-min-circularity", dest="rear_min_circularity", type=float, default=0.35)
    parser.add_argument("--rear-max-aspect-ratio", "--blue-max-aspect-ratio", dest="rear_max_aspect_ratio", type=float, default=2.00)
    parser.add_argument("--no-white-backing", action="store_true", help="Matikan filter marker di atas bidang putih.")
    parser.add_argument("--min-white-ratio", type=float, default=0.10)
    parser.add_argument("--disable-world-bounds", action="store_true")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_DIR / "trajectory_floor_marker.csv")
    parser.add_argument("--debug-video", type=Path, default=DEFAULT_OUTPUT_DIR / "debug_tracking.mp4")
    parser.add_argument("--debug-frames", type=Path, default=DEFAULT_OUTPUT_DIR / "debug_frames")
    parser.add_argument("--save-every", type=int, default=15)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--focus", type=int, default=5, help="Nilai manual focus kamera (CAP_PROP_FOCUS).")
    parser.add_argument("--record", action="store_true", help="Rekam video tracking saat mode kamera aktif.")
    parser.add_argument("--record-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "recordings",
                        help="Folder output rekaman video tracking.")
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def frame_source(args):
    if args.image_dir:
        files = list_image_files(args.image_dir, args.pattern)
        for idx, path in enumerate(files):
            frame = cv2.imread(str(path))
            if frame is not None:
                yield idx, frame, path.name
        return

    if args.video:
        src = str(args.video)
        cap = cv2.VideoCapture(src)
    else:
        # Mode kamera: gunakan index eksplisit atau auto-detect
        cam_idx = args.camera if args.camera is not None else find_external_camera()
        src = cam_idx
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_FOCUS, args.focus)
            print(f"[INFO] Kamera {cam_idx} | Autofocus: OFF | Focus: {cap.get(cv2.CAP_PROP_FOCUS):.0f}")

    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka input: {src}")
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, frame, f"frame_{idx:06d}"
        idx += 1
    cap.release()


def in_world_bounds(x, y, bounds):
    if not bounds:
        return True
    margin = float(bounds.get("margin_m", 0.0))
    return (
        float(bounds["min_x_m"]) - margin <= x <= float(bounds["max_x_m"]) + margin
        and float(bounds["min_y_m"]) - margin <= y <= float(bounds["max_y_m"]) + margin
    )


def orange_mask_hsv(frame_bgr: np.ndarray) -> np.ndarray:
    """Mask untuk marker depan orange solid #FF2A00."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hsv_mask = cv2.inRange(
        hsv,
        np.array([0, 90, 70], dtype=np.uint8),
        np.array([24, 255, 255], dtype=np.uint8),
    )

    b, g, r = cv2.split(frame_bgr)
    b_i = b.astype(np.int16)
    g_i = g.astype(np.int16)
    r_i = r.astype(np.int16)
    rgb_mask = (
        (r_i > 110)
        & ((r_i - b_i) > 55)
        & ((r_i - g_i) > 18)
        & (g_i > b_i + 8)
    ).astype(np.uint8) * 255
    return cv2.bitwise_or(hsv_mask, rgb_mask)


def royal_blue_mask_hsv(frame_bgr: np.ndarray) -> np.ndarray:
    """Mask untuk marker belakang royal blue #0057FF."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hsv_mask = cv2.inRange(
        hsv,
        np.array([100, 85, 45], dtype=np.uint8),
        np.array([128, 255, 255], dtype=np.uint8),
    )

    b, g, r = cv2.split(frame_bgr)
    b_i = b.astype(np.int16)
    g_i = g.astype(np.int16)
    r_i = r.astype(np.int16)
    rgb_mask = (
        (b_i > 105)
        & ((b_i - r_i) > 55)
        & ((b_i - g_i) > 25)
    ).astype(np.uint8) * 255
    return cv2.bitwise_or(hsv_mask, rgb_mask)


def marker_mask_new(frame_bgr: np.ndarray, color_name: str) -> np.ndarray:
    if color_name == FRONT_COLOR_NAME:
        return orange_mask_hsv(frame_bgr)
    if color_name == REAR_COLOR_NAME:
        return royal_blue_mask_hsv(frame_bgr)
    raise ValueError(f"color_name tidak dikenal: {color_name}")


def detect_new_color_markers(
    frame_bgr: np.ndarray,
    color_name: str,
    min_area: float,
    max_area: float,
    min_circularity: float,
    max_aspect_ratio: float,
    require_white_backing: bool,
    min_white_ratio: float,
) -> list[MarkerDetection]:
    mask = cleanup_mask(marker_mask_new(frame_bgr, color_name), kernel_size=5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: list[MarkerDetection] = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 1e-6:
            continue
        circularity = float(4.0 * math.pi * area / (perimeter * perimeter))
        if circularity < min_circularity:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = max(w / max(h, 1), h / max(w, 1))
        if aspect_ratio > max_aspect_ratio:
            continue
        white_ratio = white_backing_ratio(frame_bgr, contour)
        if require_white_backing and white_ratio < min_white_ratio:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        extent = area / max(float(w * h), 1.0)
        confidence = min(
            1.0,
            0.42 * circularity
            + 0.28 * min(extent / 0.75, 1.0)
            + 0.20 * min(white_ratio / 0.45, 1.0)
            + 0.10,
        )
        detections.append(
            MarkerDetection(
                color_name=color_name,
                center_px=(float(cx), float(cy)),
                radius_px=float(radius),
                area_px=area,
                circularity=circularity,
                aspect_ratio=float(aspect_ratio),
                white_ratio=float(white_ratio),
                confidence=float(confidence),
                contour=contour,
            )
        )

    return sorted(detections, key=lambda d: d.confidence * d.area_px, reverse=True)


def choose_pair(red_dets, blue_dets, homography, expected_dist, tolerance, world_bounds=None, linearization=None):
    best = None
    best_score = -1e9
    for red in red_dets:
        rx, ry = pixel_to_world_linearized(homography, red.center_px, linearization)
        if not in_world_bounds(rx, ry, world_bounds):
            continue
        for blue in blue_dets:
            bx, by = pixel_to_world_linearized(homography, blue.center_px, linearization)
            if not in_world_bounds(bx, by, world_bounds):
                continue
            dist = math.hypot(rx - bx, ry - by)
            dist_err = abs(dist - expected_dist)
            if dist_err > tolerance:
                continue
            score = red.confidence + blue.confidence - 2.0 * dist_err
            if score > best_score:
                best_score = score
                best = (red, blue, rx, ry, bx, by, dist, score)
    return best


def main():
    args = parse_args()

    # Tentukan mode sumber input
    is_camera_mode = not args.video and not args.image_dir
    # Auto-enable show dan record untuk mode kamera
    if is_camera_mode:
        args.show = True
        if not args.record:
            args.record = True

    hdata = load_homography(args.homography)
    homography = hdata["H"]
    world_bounds = None if args.disable_world_bounds else hdata.get("world_bounds")
    linearization = None
    if not args.no_linearization:
        if args.linearization.exists():
            linearization = load_linearization(args.linearization)
            print(f"[INFO] Linearization aktif: {args.linearization}")
        else:
            print(f"[WARN] Linearization tidak ditemukan, fallback homography murni: {args.linearization}")

    maps = None
    if not args.no_undistort:
        k, d, dim = load_intrinsic_npz(args.intrinsic)
        maps = build_undistort_maps(k, d, dim, args.focal_scale)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.debug_video.parent.mkdir(parents=True, exist_ok=True)
    args.debug_frames.mkdir(parents=True, exist_ok=True)

    # Siapkan folder rekaman jika diperlukan
    record_writer = None
    if args.record:
        args.record_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        record_path = args.record_dir / f"tracking_{timestamp}.mp4"
        print(f"[INFO] Rekaman akan disimpan ke: {record_path}")

    smoother = PoseSmoother(alpha=0.45)
    writer = None
    video_out = None
    start_t = time.perf_counter()
    print("[INFO] Mode warna      : DEPAN=orange #FF2A00 | BELAKANG=royal blue #0057FF")

    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_index",
                "timestamp_s",
                "source_name",
                "x_m",
                "y_m",
                "yaw_rad",
                "yaw_deg",
                "front_x_m",
                "front_y_m",
                "rear_x_m",
                "rear_y_m",
                "red_x_m",
                "red_y_m",
                "blue_x_m",
                "blue_y_m",
                "marker_distance_m",
                "confidence",
                "detected",
            ],
        )
        writer.writeheader()

        for frame_idx, frame, source_name in frame_source(args):
            if args.max_frames and frame_idx >= args.max_frames:
                break
            frame = maybe_undistort(frame, maps)
            debug = frame.copy()

            red_dets = detect_new_color_markers(
                frame,
                FRONT_COLOR_NAME,
                min_area=args.min_area,
                max_area=args.max_area,
                min_circularity=args.min_circularity,
                max_aspect_ratio=args.max_aspect_ratio,
                require_white_backing=not args.no_white_backing,
                min_white_ratio=args.min_white_ratio,
            )
            blue_dets = detect_new_color_markers(
                frame,
                REAR_COLOR_NAME,
                min_area=args.min_area,
                max_area=args.max_area,
                min_circularity=args.rear_min_circularity,
                max_aspect_ratio=args.rear_max_aspect_ratio,
                require_white_backing=not args.no_white_backing,
                min_white_ratio=args.min_white_ratio,
            )
            pair = choose_pair(
                red_dets,
                blue_dets,
                homography,
                args.front_rear_distance,
                args.distance_tolerance,
                world_bounds,
                linearization,
            )

            for idx, det in enumerate(red_dets[:5]):
                draw_detection(debug, det, FRONT_DRAW_COLOR, f"O{idx}")
            for idx, det in enumerate(blue_dets[:5]):
                draw_detection(debug, det, REAR_DRAW_COLOR, f"B{idx}")

            t = time.perf_counter() - start_t
            row = {
                "frame_index": frame_idx,
                "timestamp_s": f"{t:.6f}",
                "source_name": source_name,
                "x_m": "",
                "y_m": "",
                "yaw_rad": "",
                "yaw_deg": "",
                "front_x_m": "",
                "front_y_m": "",
                "rear_x_m": "",
                "rear_y_m": "",
                "red_x_m": "",
                "red_y_m": "",
                "blue_x_m": "",
                "blue_y_m": "",
                "marker_distance_m": "",
                "confidence": "0.000",
                "detected": 0,
            }

            if pair is not None:
                red, blue, rx, ry, bx, by, dist, score = pair
                x = 0.5 * (rx + bx)
                y = 0.5 * (ry + by)
                yaw = math.atan2(ry - by, rx - bx)
                x, y, yaw = smoother.update(x, y, yaw)
                confidence = max(0.0, min(1.0, 0.5 * score))

                draw_detection(debug, red, FRONT_DRAW_COLOR, "front/orange")
                draw_detection(debug, blue, REAR_DRAW_COLOR, "rear/royal-blue")
                cv2.line(
                    debug,
                    (int(red.center_px[0]), int(red.center_px[1])),
                    (int(blue.center_px[0]), int(blue.center_px[1])),
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    debug,
                    f"x={x:.2f} y={y:.2f} yaw={math.degrees(yaw):.1f} deg dist={dist:.2f}",
                    (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 120),
                    2,
                    cv2.LINE_AA,
                )
                row.update(
                    {
                        "x_m": f"{x:.6f}",
                        "y_m": f"{y:.6f}",
                        "yaw_rad": f"{yaw:.6f}",
                        "yaw_deg": f"{math.degrees(yaw):.3f}",
                        "front_x_m": f"{rx:.6f}",
                        "front_y_m": f"{ry:.6f}",
                        "rear_x_m": f"{bx:.6f}",
                        "rear_y_m": f"{by:.6f}",
                        "red_x_m": f"{rx:.6f}",
                        "red_y_m": f"{ry:.6f}",
                        "blue_x_m": f"{bx:.6f}",
                        "blue_y_m": f"{by:.6f}",
                        "marker_distance_m": f"{dist:.6f}",
                        "confidence": f"{confidence:.3f}",
                        "detected": 1,
                    }
                )
            else:
                cv2.putText(
                    debug,
                    f"NO VALID PAIR | orange={len(red_dets)} royal_blue={len(blue_dets)}",
                    (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            writer.writerow(row)

            if video_out is None:
                h, w = debug.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_out = cv2.VideoWriter(str(args.debug_video), fourcc, 20.0, (w, h))
            video_out.write(debug)

            # Rekaman video tracking (folder recordings/)
            if args.record:
                if record_writer is None:
                    h, w = debug.shape[:2]
                    fourcc_rec = cv2.VideoWriter_fourcc(*"mp4v")
                    record_writer = cv2.VideoWriter(str(record_path), fourcc_rec, 20.0, (w, h))
                record_writer.write(debug)

            # if args.save_every > 0 and frame_idx % args.save_every == 0:
            #     cv2.imwrite(str(args.debug_frames / f"debug_{frame_idx:06d}.png"), debug)

            if args.show:
                cv2.imshow("floor marker tracker", debug)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

    if video_out is not None:
        video_out.release()
    if record_writer is not None:
        record_writer.release()
        print(f"[OK] rekaman tracking: {record_path}")
    if args.show:
        cv2.destroyAllWindows()

    print(f"[OK] trajectory: {args.output_csv}")
    print(f"[OK] debug video: {args.debug_video}")
    print(f"[OK] debug frames: {args.debug_frames}")


if __name__ == "__main__":
    main()
