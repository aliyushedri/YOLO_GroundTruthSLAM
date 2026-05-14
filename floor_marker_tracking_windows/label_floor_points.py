"""
label_floor_points.py

Label titik lantai secara semi-otomatis menggunakan YOLOv26.
Marker lantai dideteksi otomatis menggunakan class "belakang" (class 0)
dari model YOLO, kemudian user bisa meng-accept / adjust / skip / quit.

Dataset:
  Folder   : calibration_output/extrinsic_dataset/
  File     : undistorted_0000.png  …  undistorted_0074.png  (75 gambar)
  Urutan   : 0000 → 0001 → … → 0074 (stride=1, semua gambar diproses)

Grid layout (zigzag):
  - 5 titik per lane  (points_per_lane = 5)
  - Jarak antar titik : ~40 cm  (tile_size = 0.40 m)
  - Lane genap (0,2,4,…) : x naik dari 0.0 m → 1.6 m  (kiri → kanan)
  - Lane ganjil (1,3,5,…): x turun dari 1.6 m → 0.0 m  (kanan → kiri)
  - y bertambah per lane  : 0.0, 0.4, 0.8, …, 5.6 m

  Contoh mapping (tile_size=0.40, points_per_lane=5):
    Index 0  → lane 0, offset 0 → world (0.0, 0.0)
    Index 1  → lane 0, offset 1 → world (0.4, 0.0)
    Index 4  → lane 0, offset 4 → world (1.6, 0.0)
    Index 5  → lane 1, offset 0 → world (1.6, 0.4)  ← balik arah
    Index 9  → lane 1, offset 4 → world (0.0, 0.4)
    Index 74 → lane 14, offset 4 → world (1.6, 5.6)

Output CSV kompatibel dengan calibrate_homography.py tanpa perubahan.

Cara pakai:
  # Mode interaktif (YOLO auto-suggest + manual override)
  python label_floor_points.py

  # Mode full-auto (tanpa GUI, accept semua deteksi YOLO)
  python label_floor_points.py --auto-accept

  # Custom model path
  python label_floor_points.py --model Yolo_model/best.pt

  # Setelah labeling, calibrate seperti biasa:
  python calibrate_homography.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import (
    DEFAULT_DATASET_DIR,
    DEFAULT_LABEL_PATH,
    LabelPoint,
    grid_index_to_world,
    list_image_files,
    load_labels,
    numeric_index,
    save_labels,
)

# ── YOLO class index untuk marker lantai ──────────────────────────────────────
# Gunakan class "depan" (class 1) sebagai floor marker untuk labeling.
CLASS_FLOOR_MARKER = 1

WINDOW = "Label floor YOLO [ENTER=accept, c=click-manual, s=skip, q=save+quit]"


def load_yolo_model(model_path: str | Path, device: str = "cpu"):
    """Load model YOLOv26 dan tentukan device."""
    try:
        from ultralytics import YOLO
        import torch
    except ImportError:
        raise ImportError(
            "Package 'ultralytics' belum terinstal.\n"
            "Install dengan: pip install ultralytics"
        )
    model = YOLO(str(model_path))

    cuda_available = torch.cuda.is_available()
    if device != "cpu" and not cuda_available:
        print(
            f"[WARN] device='{device}' diminta tapi CUDA tidak tersedia.\n"
            f"       Otomatis fallback ke CPU."
        )
        device = "cpu"

    active_device = "CPU" if device == "cpu" else f"GPU (CUDA) device={device}"
    print(f"[INFO] Model YOLO dimuat  : {model_path}")
    print(f"[INFO] Device aktif       : {active_device}")
    print(f"[INFO] Class names        : {model.names}")
    return model, device


def detect_floor_marker(
    model,
    frame: np.ndarray,
    cls_id: int = CLASS_FLOOR_MARKER,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    imgsz: int = 640,
    device: str = "cpu",
) -> tuple[float, float, float, tuple[float, float, float, float]] | None:
    """
    Deteksi marker lantai (class tertentu) pada frame.

    Returns:
        (cx, cy, confidence, bbox_xyxy) untuk deteksi terbaik, atau None.
    """
    predict_kwargs = dict(
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=imgsz,
        verbose=False,
    )
    if device:
        predict_kwargs["device"] = device

    results = model.predict(frame, **predict_kwargs)

    best = None
    best_conf = -1.0

    if results and len(results) > 0:
        result = results[0]
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            for i in range(len(boxes)):
                cid = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                if cid != cls_id:
                    continue
                if conf > best_conf:
                    x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    best = (cx, cy, conf, (x1, y1, x2, y2))
                    best_conf = conf

    return best


def parse_args():
    parser = argparse.ArgumentParser(
        description="Label titik lantai semi-otomatis menggunakan YOLOv26."
    )
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--pattern", default="undistorted_*.png")
    parser.add_argument("--output", type=Path, default=DEFAULT_LABEL_PATH)

    # ── Grid layout ────────────────────────────────────────────────────────
    # Jarak antar titik di sumbu x dan y ≈ 40 cm
    parser.add_argument(
        "--tile-size", type=float, default=0.40,
        help="Jarak antar titik grid dalam meter (default: 0.40 = 40 cm).",
    )
    parser.add_argument(
        "--points-per-lane", type=int, default=5,
        help="Jumlah titik per lane/baris (default: 5).",
    )

    # ── Urutan proses ──────────────────────────────────────────────────────
    # Proses SEMUA gambar 0000–0074 (stride=1), total 75 gambar
    parser.add_argument(
        "--max-images", type=int, default=75,
        help="Jumlah maksimum gambar yang dilabel (default: 75 = semua).",
    )
    parser.add_argument(
        "--stride", type=int, default=1,
        help="Ambil tiap N gambar. Default 1 = semua gambar 0000–0074.",
    )

    # ── YOLO options ──────────────────────────────────────────────────────
    _DEFAULT_MODEL = Path(__file__).resolve().parent / "Yolo_model" / "best.pt"
    parser.add_argument(
        "--model", type=Path, default=_DEFAULT_MODEL,
        help=f"Path ke model YOLO (.pt atau folder OpenVINO) (default: {_DEFAULT_MODEL}).",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold YOLO.")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold YOLO NMS.")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran input gambar YOLO.")
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device inferensi YOLO: 'cpu' (default), '0' = GPU NVIDIA.",
    )
    parser.add_argument(
        "--cls-marker", type=int, default=CLASS_FLOOR_MARKER,
        help=f"Index class marker lantai di model YOLO (default: {CLASS_FLOOR_MARKER} = belakang).",
    )

    # ── Mode ──────────────────────────────────────────────────────────────
    parser.add_argument(
        "--auto-accept", action="store_true",
        help="Langsung accept semua deteksi YOLO tanpa interaksi GUI."
    )
    parser.add_argument(
        "--min-conf-auto", type=float, default=0.50,
        help="Confidence minimum untuk auto-accept (default: 0.50).",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    cls_marker = args.cls_marker

    # Load YOLO model
    yolo_model, resolved_device = load_yolo_model(args.model, device=args.device)

    # Ambil semua gambar, urut berdasarkan index angka (0000 → 0074)
    files = list_image_files(args.image_dir, args.pattern)
    if args.stride > 1:
        files = files[:: args.stride]

    print(f"[INFO] Dataset           : {args.image_dir}")
    print(f"[INFO] Jumlah gambar     : {len(files)} (stride={args.stride})")
    print(f"[INFO] Tile size         : {args.tile_size} m ({args.tile_size*100:.0f} cm)")
    print(f"[INFO] Points per lane   : {args.points_per_lane}")
    print(f"[INFO] Class marker      : {cls_marker} (belakang)")
    total_lanes = (len(files) + args.points_per_lane - 1) // args.points_per_lane
    print(f"[INFO] Total lanes       : {total_lanes}")
    print(f"[INFO] Grid range X      : 0.0 – {(args.points_per_lane-1)*args.tile_size:.1f} m")
    print(f"[INFO] Grid range Y      : 0.0 – {(total_lanes-1)*args.tile_size:.1f} m")

    existing = load_labels(args.output)
    existing_by_file = {row.filename: row for row in existing if row.accepted}
    labels = list(existing)

    # ── Mode auto-accept (tanpa GUI) ──────────────────────────────────────
    if args.auto_accept:
        added = 0
        skipped = 0
        for img_path in files:
            if img_path.name in existing_by_file:
                continue
            if added + skipped >= args.max_images:
                break

            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[SKIP] tidak bisa baca {img_path}")
                continue

            det = detect_floor_marker(
                yolo_model, img,
                cls_id=cls_marker,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                imgsz=args.imgsz,
                device=resolved_device,
            )

            grid_index = numeric_index(img_path)
            world_x, world_y = grid_index_to_world(grid_index, args.tile_size, args.points_per_lane)

            if det is not None and det[2] >= args.min_conf_auto:
                cx, cy, conf, _ = det
                x, y = int(round(cx)), int(round(cy))
                labels.append(LabelPoint(img_path.name, x, y, grid_index, world_x, world_y, 1))
                added += 1
                print(
                    f"[LABEL] {img_path.name}: pixel=({x},{y})"
                    f" world=({world_x:.2f},{world_y:.2f}) conf={conf:.3f}"
                )
            else:
                reason = "no detection" if det is None else f"conf={det[2]:.3f} < {args.min_conf_auto}"
                labels.append(LabelPoint(img_path.name, -1, -1, grid_index, world_x, world_y, 0))
                skipped += 1
                print(f"[SKIP] {img_path.name}: {reason}")

        save_labels(args.output, labels)
        print(f"\n[DONE] label tersimpan   : {args.output}")
        print(f"[DONE] accepted          : {added}")
        print(f"[DONE] skipped           : {skipped}")
        return

    # ── Mode interaktif (GUI) ─────────────────────────────────────────────
    clicked: list[tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked[:] = [(x, y)]

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)

    added = 0
    for img_path in files:
        if img_path.name in existing_by_file:
            continue
        if added >= args.max_images:
            break

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[SKIP] tidak bisa baca {img_path}")
            continue

        # ── Deteksi YOLO ──────────────────────────────────────────────────
        det = detect_floor_marker(
            yolo_model, img,
            cls_id=cls_marker,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
            imgsz=args.imgsz,
            device=resolved_device,
        )

        clicked.clear()
        yolo_center = None
        yolo_bbox = None
        yolo_conf = 0.0

        if det is not None:
            cx, cy, conf, bbox = det
            yolo_center = (cx, cy)
            yolo_bbox = bbox
            yolo_conf = conf
            # Pre-fill klik dengan hasil YOLO
            clicked[:] = [(int(round(cx)), int(round(cy)))]

        grid_index = numeric_index(img_path)
        world_x, world_y = grid_index_to_world(grid_index, args.tile_size, args.points_per_lane)

        while True:
            view = img.copy()

            # Info header
            header = f"{img_path.name} | grid={grid_index} world=({world_x:.2f},{world_y:.2f})"
            if yolo_center is not None:
                header += f" | YOLO conf={yolo_conf:.2f}"
            else:
                header += " | YOLO: no detection"

            cv2.putText(
                view, header, (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA,
            )
            cv2.putText(
                view, header, (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2, cv2.LINE_AA,
            )

            # Info grid
            lane = grid_index // args.points_per_lane
            offset = grid_index % args.points_per_lane
            direction = "→" if lane % 2 == 0 else "←"
            grid_info = (
                f"lane={lane} offset={offset} {direction}"
                f" | tile={args.tile_size*100:.0f}cm"
            )
            cv2.putText(
                view, grid_info, (15, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 0), 1, cv2.LINE_AA,
            )

            # Instruksi
            cv2.putText(
                view, "ENTER=accept  c=click-manual  s=skip  q=quit",
                (15, view.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
            )

            # Gambar bounding box YOLO (magenta)
            if yolo_bbox is not None:
                x1, y1, x2, y2 = [int(round(v)) for v in yolo_bbox]
                cv2.rectangle(view, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.putText(
                    view, f"YOLO {yolo_conf:.2f}",
                    (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 2, cv2.LINE_AA,
                )

            # Lingkaran YOLO center suggestion (magenta)
            if yolo_center is not None:
                cv2.circle(view, (int(yolo_center[0]), int(yolo_center[1])), 18, (255, 0, 255), 2)

            # Crosshair titik terpilih (kuning)
            if clicked:
                x, y = clicked[-1]
                cv2.drawMarker(view, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
                cv2.circle(view, (x, y), 10, (0, 255, 255), 2)

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(30) & 0xFF

            if key in (13, 10):  # ENTER = accept
                if not clicked:
                    print("[INFO] tidak ada titik terpilih (klik manual atau tunggu YOLO), lalu ENTER.")
                    continue
                x, y = clicked[-1]
                labels.append(LabelPoint(img_path.name, x, y, grid_index, world_x, world_y, 1))
                save_labels(args.output, labels)
                added += 1
                src = "YOLO" if (
                    yolo_center
                    and x == int(round(yolo_center[0]))
                    and y == int(round(yolo_center[1]))
                ) else "manual"
                print(
                    f"[LABEL] {img_path.name}: pixel=({x},{y})"
                    f" world=({world_x:.2f},{world_y:.2f}) [{src}]"
                )
                break

            if key == ord("c"):  # c = mode klik manual (reset YOLO suggestion)
                clicked.clear()
                print("[INFO] mode klik manual — klik pusat marker, lalu ENTER.")

            if key == ord("s"):  # s = skip
                labels.append(LabelPoint(img_path.name, -1, -1, grid_index, world_x, world_y, 0))
                save_labels(args.output, labels)
                print(f"[SKIP] {img_path.name}")
                break

            if key == ord("q"):  # q = save + quit
                save_labels(args.output, labels)
                cv2.destroyAllWindows()
                print(f"[DONE] label tersimpan: {args.output}")
                return

    save_labels(args.output, labels)
    cv2.destroyAllWindows()
    print(f"\n[DONE] label tersimpan   : {args.output}")
    print(f"[DONE] total accepted    : {added}")


if __name__ == "__main__":
    main()
