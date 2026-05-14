"""
track_markers_yolo.py

Tracking marker depan/belakang menggunakan model YOLOv26 (Ultralytics).

Class yang dideteksi:
  0: depan   (marker depan robot)
  1: belakang (marker belakang robot)

Transformasi pixel → koordinat dunia (meter) tetap menggunakan
homography yang sudah dikalibrasi sebelumnya.

Cara pakai:
  # Mode kamera (default, auto-detect kamera eksternal)
  python track_markers_yolo.py --model best.pt

  # Mode video
  python track_markers_yolo.py --model best.pt --video path/to/video.mp4

  # Mode folder gambar
  python track_markers_yolo.py --model best.pt --image-dir path/to/images/

  # Training model YOLO26 terlebih dahulu:
  #   yolo train model=yolo26n.pt data=dataset.yaml epochs=100 imgsz=640
  #   → hasil training: runs/detect/train/weights/best.pt
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import queue
import threading
import time
from dataclasses import dataclass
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
# ██  KONFIGURASI UTAMA — ubah di sini tanpa perlu menyentuh kode di bawah  ██
# ══════════════════════════════════════════════════════════════════════════════
CONFIG = {

    # ── Kamera ────────────────────────────────────────────────────────────────
    # None  → auto-detect kamera eksternal (index 1, 2, … dst.)
    # int   → paksa pakai index tertentu (misal: 0, 1, 2)
    "camera_index": None,
    "camera_focus": 6,              # nilai manual focus (CAP_PROP_FOCUS)

    # ── Model YOLO ────────────────────────────────────────────────────────────
    # Path ke model: folder OpenVINO (lebih cepat di Intel) atau file .pt
    "model_path": None,             # None → pakai default (Yolo_model/best_openvino_model)
    "device":    "cpu",             # "cpu" | "0" (GPU NVIDIA) | "openvino"
    "conf_threshold": 0.20,         # minimum confidence YOLO
    "iou_threshold":  0.45,         # IoU NMS YOLO
    "imgsz":          640,          # ukuran input gambar ke YOLO (pixel)

    # ── Class indices (sesuaikan dengan urutan label saat training) ───────────
    "cls_depan":    1,              # index class "depan"
    "cls_belakang": 0,              # index class "belakang"

    # ── Kalibrasi fisheye ─────────────────────────────────────────────────────
    "focal_scale":    0.85,         # skala focal untuk undistort (0.8–1.0)
    "no_undistort":   False,        # True → skip undistorsi

    # ── Pairing marker ────────────────────────────────────────────────────────
    "front_rear_distance": 0.28,    # jarak titik tengah marker depan-belakang (meter)
    "distance_tolerance":  0.08,    # toleransi jarak (meter)
    "disable_world_bounds": False,  # True → abaikan batas area world

    # ── Display / Preview ─────────────────────────────────────────────────────
    "show_preview":   True,         # True → tampilkan window OpenCV
    "max_frames":     0,            # 0 → tanpa batas; N → berhenti setelah N frame

    # ── Record video tracking (frame yang sudah di-annotate) ──────────────────
    "record_video":   False,         # True → aktifkan rekaman video tracking
    "record_fps":     25.0,         # FPS video rekaman
    "record_fourcc":  "mp4v",       # codec: "mp4v" | "XVID" | "avc1"
    # folder output rekaman → outputs/recordings/tracking_yolo_<timestamp>.mp4
    # (diisi otomatis dari DEFAULT_OUTPUT_DIR; ubah di common.py jika perlu)

    # ── Debug video (semua frame tanpa filter) ────────────────────────────────
    "save_debug_video":  False,      # True → simpan debug_tracking_yolo.mp4
    "debug_video_fps":   20.0,      # FPS debug video
    "debug_video_fourcc": "mp4v",   # codec debug video

    # ── Debug frames (simpan gambar per-frame) ────────────────────────────────
    "save_debug_frames": False,     # True → simpan frame PNG ke folder debug_frames
    "save_every_n_frames": 15,      # simpan 1 frame setiap N frame (jika aktif)

    # ── CSV trajectory ────────────────────────────────────────────────────────
    "save_csv":   True,             # True → simpan trajectory ke CSV

    # ── Smoothing pose ────────────────────────────────────────────────────────
    "smoother_alpha": 0.45,         # alpha EMA smoother (0=statis, 1=raw)

    # ── Preview window ────────────────────────────────────────────────────────
    # Skala tampilan preview (1.0 = ukuran asli, 1.5 = 50% lebih besar, dst.)
    # Tidak mempengaruhi resolusi video yang direkam.
    "preview_scale": 1.5,
}
# ══════════════════════════════════════════════════════════════════════════════


# ── YOLO class indices ────────────────────────────────────────────────────────
# Sesuaikan dengan urutan class pada dataset YOLO yang digunakan untuk training.
CLASS_DEPAN = 1       # index class "depan"
CLASS_BELAKANG = 0    # index class "belakang"
CLASS_NAMES = {CLASS_DEPAN: "depan", CLASS_BELAKANG: "belakang"}

# ── Warna visualisasi (BGR) ──────────────────────────────────────────────────
COLOR_DEPAN = (0, 0, 255)       # merah
COLOR_BELAKANG = (255, 120, 0)  # biru
COLOR_LINE = (0, 255, 255)      # kuning
COLOR_TEXT_OK = (0, 255, 120)    # hijau
COLOR_TEXT_NO = (0, 0, 255)     # merah

# ── Dataclass untuk deteksi YOLO ─────────────────────────────────────────────
def wrap_angle_rad(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def pose_to_start_frame(
    x: float,
    y: float,
    yaw: float,
    origin: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Ubah pose world ke frame start robot: +X depan robot, +Y kiri robot."""
    ox, oy, oyaw = origin
    dx = x - ox
    dy = y - oy
    c = math.cos(-oyaw)
    s = math.sin(-oyaw)
    x_rel = c * dx - s * dy
    y_rel = s * dx + c * dy
    yaw_rel = wrap_angle_rad(yaw - oyaw)
    return x_rel, y_rel, yaw_rel


@dataclass
class YoloDetection:
    """Satu bounding-box dari hasil inferensi YOLO."""
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # x1, y1, x2, y2
    center_px: tuple[float, float]                 # titik tengah (cx, cy)


class WebSocketPoseSender:
    """Non-blocking WebSocket client untuk kirim pose YOLO ke ROS bridge."""

    def __init__(self, url: str, queue_size: int, reconnect_s: float):
        self.url = url
        self.reconnect_s = max(0.1, float(reconnect_s))
        self.queue: queue.Queue[dict | None] = queue.Queue(maxsize=max(1, int(queue_size)))
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="yolo_ws_sender", daemon=True)

    def start(self) -> None:
        self.thread.start()
        print(f"[INFO] WebSocket YOLO : AKTIF -> {self.url}")

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout=2.0)

    def send(self, payload: dict) -> None:
        if self.stop_event.is_set():
            return
        try:
            self.queue.put_nowait(payload)
        except queue.Full:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.queue.put_nowait(payload)
            except queue.Full:
                pass

    def _run(self) -> None:
        try:
            import websocket
        except ImportError:
            print("[WARN] Package 'websocket-client' belum terinstal; WebSocket dinonaktifkan.")
            return

        ws = None
        while not self.stop_event.is_set():
            if ws is None:
                try:
                    ws = websocket.create_connection(self.url, timeout=2.0)
                    print(f"[INFO] WebSocket connected: {self.url}")
                except Exception as exc:
                    print(f"[WARN] WebSocket belum tersambung: {exc}")
                    self.stop_event.wait(self.reconnect_s)
                    continue

            try:
                payload = self.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if payload is None:
                break

            try:
                payload = dict(payload)
                payload["send_wall_time_epoch_s"] = time.time()
                ws.send(json.dumps(payload, separators=(",", ":")))
            except Exception as exc:
                print(f"[WARN] WebSocket putus: {exc}")
                with contextlib.suppress(Exception):
                    ws.close()
                ws = None
                self._requeue_latest(payload)
                self.stop_event.wait(self.reconnect_s)

        if ws is not None:
            with contextlib.suppress(Exception):
                ws.close()

    def _requeue_latest(self, payload: dict) -> None:
        try:
            self.queue.put_nowait(payload)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self.queue.get_nowait()
            with contextlib.suppress(queue.Full):
                self.queue.put_nowait(payload)


def load_yolo_model(model_path: str | Path, device: str = ""):
    """Load model YOLOv26 menggunakan Ultralytics dan laporkan device yang dipakai."""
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

    # Jika user minta GPU (device = "0","1",...) tapi tidak ada CUDA → fallback CPU
    if device != "" and not device.lower().startswith("cpu"):
        if not cuda_available:
            print(
                f"[WARN] device='{device}' diminta tapi CUDA tidak tersedia\n"
                f"       (GPU Anda Intel Arc = tidak support CUDA PyTorch).\n"
                f"       Otomatis fallback ke CPU."
            )
            device = "cpu"

    # Tentukan device aktif dan string yang dikirim ke ultralytics
    if device == "":
        if cuda_available:
            active_device = f"GPU (CUDA) [{torch.cuda.get_device_name(0)}]"
            device = "0"
        else:
            active_device = "CPU"
            device = "cpu"
    elif device.lower() == "cpu":
        active_device = "CPU"
    else:
        active_device = f"GPU (CUDA) device={device}"

    print(f"[INFO] Model YOLO dimuat  : {model_path}")
    print(f"[INFO] Device aktif       : {active_device}")
    print(f"[INFO] Class names        : {model.names}")
    return model, device


def detect_markers_yolo(
    model,
    frame: np.ndarray,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    imgsz: int = 640,
    device: str = "",
) -> tuple[list[YoloDetection], list[YoloDetection]]:
    """
    Jalankan inferensi YOLO pada frame.

    Returns:
        (depan_dets, belakang_dets) — list deteksi untuk masing-masing class,
        diurutkan berdasarkan confidence (tertinggi dulu).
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

    depan_dets: list[YoloDetection] = []
    belakang_dets: list[YoloDetection] = []

    if results and len(results) > 0:
        result = results[0]
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0

                det = YoloDetection(
                    class_id=cls_id,
                    class_name=CLASS_NAMES.get(cls_id, f"cls_{cls_id}"),
                    confidence=conf,
                    bbox_xyxy=(x1, y1, x2, y2),
                    center_px=(cx, cy),
                )

                if cls_id == CLASS_DEPAN:
                    depan_dets.append(det)
                elif cls_id == CLASS_BELAKANG:
                    belakang_dets.append(det)

    # Urutkan berdasarkan confidence (tertinggi dulu)
    depan_dets.sort(key=lambda d: d.confidence, reverse=True)
    belakang_dets.sort(key=lambda d: d.confidence, reverse=True)

    return depan_dets, belakang_dets


def draw_yolo_detection(
    frame: np.ndarray,
    det: YoloDetection,
    color: tuple[int, int, int],
    label: str = "",
    label_slot: int = 0,
) -> None:
    """Gambar bounding-box dan label pada frame."""
    x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
    cx, cy = int(round(det.center_px[0])), int(round(det.center_px[1]))

    # Bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.circle(frame, (cx, cy), 5, color, -1)
    # Label
    text = f"{label} {det.confidence:.2f}" if label else f"{det.class_name} {det.confidence:.2f}"
    text_scale = 0.42
    text_thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, text_scale, text_thickness)
    tx = max(4, min(x1, frame.shape[1] - tw - 8))
    ty = max(th + 6, y1 - 8 - (label_slot * (th + 8)))
    if ty - th - baseline < 0:
        ty = min(frame.shape[0] - 6, y2 + 16 + (label_slot * (th + 8)))
    cv2.rectangle(
        frame,
        (tx - 3, ty - th - baseline - 3),
        (tx + tw + 3, ty + baseline + 3),
        (0, 0, 0),
        -1,
    )
    cv2.putText(frame, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, text_thickness, cv2.LINE_AA)


def draw_status_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = COLOR_TEXT_OK,
    scale: float = 0.62,
    thickness: int = 2,
) -> None:
    x, y = origin
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(frame, (x - 4, y - th - baseline - 4), (x + tw + 4, y + baseline + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def in_world_bounds(x: float, y: float, bounds: dict | None) -> bool:
    """Cek apakah titik dunia (meter) masih dalam batas area."""
    if not bounds:
        return True
    margin = float(bounds.get("margin_m", 0.0))
    return (
        float(bounds["min_x_m"]) - margin <= x <= float(bounds["max_x_m"]) + margin
        and float(bounds["min_y_m"]) - margin <= y <= float(bounds["max_y_m"]) + margin
    )


def choose_pair(
    depan_dets: list[YoloDetection],
    belakang_dets: list[YoloDetection],
    homography: np.ndarray,
    expected_dist: float,
    tolerance: float,
    world_bounds: dict | None = None,
    linearization: dict | None = None,
) -> tuple | None:
    """
    Pilih pasangan dari bbox YOLO confidence tertinggi lebih dulu.

    Returns:
        (depan, belakang, dx, dy, bx, by, dist, score) atau None jika tidak ada pasangan valid.
    """
    if not depan_dets or not belakang_dets:
        return None

    dep = depan_dets[0]
    bel = belakang_dets[0]
    dx, dy = pixel_to_world_linearized(homography, dep.center_px, linearization)
    bx, by = pixel_to_world_linearized(homography, bel.center_px, linearization)
    if not in_world_bounds(dx, dy, world_bounds) or not in_world_bounds(bx, by, world_bounds):
        return None

    dist = math.hypot(dx - bx, dy - by)
    dist_err = abs(dist - expected_dist)
    if dist_err > tolerance:
        return None

    score = dep.confidence + bel.confidence - 2.0 * dist_err
    return dep, bel, dx, dy, bx, by, dist, score


def diagnose_pair(
    depan_dets: list[YoloDetection],
    belakang_dets: list[YoloDetection],
    homography: np.ndarray,
    expected_dist: float,
    tolerance: float,
    world_bounds: dict | None,
    linearization: dict | None = None,
) -> str:
    """Kembalikan string penjelasan singkat kenapa NO VALID PAIR."""
    if not depan_dets or not belakang_dets:
        return "(tidak ada deteksi lengkap)"

    dep = depan_dets[0]
    bel = belakang_dets[0]
    dx, dy = pixel_to_world_linearized(homography, dep.center_px, linearization)
    bx, by = pixel_to_world_linearized(homography, bel.center_px, linearization)

    dep_in = in_world_bounds(dx, dy, world_bounds)
    bel_in = in_world_bounds(bx, by, world_bounds)
    dist = math.hypot(dx - bx, dy - by)

    reasons = []
    if not dep_in:
        reasons.append(f"depan OOB({dx:.2f},{dy:.2f}m)")
    if not bel_in:
        reasons.append(f"belakang OOB({bx:.2f},{by:.2f}m)")
    if dep_in and bel_in:
        reasons.append(f"dist={dist:.3f}m (exp={expected_dist:.2f}±{tolerance:.2f})")
    return " | ".join(reasons) if reasons else f"dist={dist:.3f}m"


# ── Frame source (kamera / video / folder gambar) ────────────────────────────

def opencv_camera_backend() -> int:
    return cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY


def find_external_camera(max_index: int = 5) -> int:
    """Cari kamera eksternal mulai index 1, fallback ke 0."""
    backend = opencv_camera_backend()
    for idx in range(1, max_index + 1):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                print(f"[INFO] Kamera eksternal ditemukan di index {idx}")
                return idx
    print("[INFO] Kamera eksternal tidak ditemukan, menggunakan index 0.")
    return 0


def frame_source(args):
    """Generator yang menghasilkan (frame_idx, frame_bgr, source_name, capture_wall_time_epoch_s)."""
    if args.image_dir:
        files = list_image_files(args.image_dir, args.pattern)
        for idx, path in enumerate(files):
            frame = cv2.imread(str(path))
            capture_wall_time_epoch_s = time.time()
            if frame is not None:
                yield idx, frame, path.name, capture_wall_time_epoch_s
        return

    if args.video:
        src = str(args.video)
        cap = cv2.VideoCapture(src)
    else:
        # Mode kamera: gunakan index eksplisit atau auto-detect
        cam_idx = args.camera if args.camera is not None else find_external_camera()
        src = cam_idx
        cap = cv2.VideoCapture(cam_idx, opencv_camera_backend())
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            cap.set(cv2.CAP_PROP_FOCUS, args.focus)
            print(f"[INFO] Kamera {cam_idx} | Autofocus: OFF | Focus: {cap.get(cv2.CAP_PROP_FOCUS):.0f}")

    if not cap.isOpened():
        raise RuntimeError(f"Tidak bisa membuka input: {src}")
    idx = 0
    while True:
        ok, frame = cap.read()
        capture_wall_time_epoch_s = time.time()
        if not ok:
            break
        yield idx, frame, f"frame_{idx:06d}", capture_wall_time_epoch_s
        idx += 1
    cap.release()


# ── Argparse ──────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Track marker depan & belakang menggunakan YOLOv26 + homography."
    )

    # Model YOLO — default ke OpenVINO (lebih cepat di Intel CPU/Arc)
    _DEFAULT_MODEL = Path(__file__).resolve().parent / "Yolo_model" / "best_openvino_model"
    parser.add_argument(
        "--model", type=Path, default=_DEFAULT_MODEL,
        help=f"Path ke model YOLO (.pt atau folder OpenVINO) (default: {_DEFAULT_MODEL}).",
    )
    parser.add_argument("--conf", type=float, default=CONFIG["conf_threshold"], help="Confidence threshold YOLO.")
    parser.add_argument("--iou", type=float, default=CONFIG["iou_threshold"], help="IoU threshold YOLO NMS.")
    parser.add_argument("--imgsz", type=int, default=CONFIG["imgsz"], help="Ukuran input gambar YOLO.")
    parser.add_argument(
        "--device", type=str, default=CONFIG["device"],
        help="Device inferensi YOLO: 'cpu' (default, untuk OpenVINO/Intel Arc), '0' = GPU NVIDIA.",
    )

    # Class index override (jika urutan class di model berbeda)
    parser.add_argument("--cls-depan", type=int, default=CONFIG["cls_depan"],
                        help=f"Index class 'depan' di model YOLO (default: {CONFIG['cls_depan']}).")
    parser.add_argument("--cls-belakang", type=int, default=CONFIG["cls_belakang"],
                        help=f"Index class 'belakang' di model YOLO (default: {CONFIG['cls_belakang']}).")

    # Sumber input
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--video", type=Path)
    group.add_argument("--image-dir", type=Path)
    group.add_argument("--camera", type=int, default=CONFIG["camera_index"],
                       help="Index kamera (default: auto-detect kamera eksternal)")
    parser.add_argument("--pattern", default="*.png")

    # Kalibrasi
    parser.add_argument("--homography", type=Path, default=DEFAULT_HOMOGRAPHY_PATH)
    parser.add_argument("--linearization", type=Path, default=DEFAULT_LINEARIZATION_PATH)
    parser.add_argument("--no-linearization", action="store_true")
    parser.add_argument("--intrinsic", type=Path, default=DEFAULT_INTRINSIC_PATH)
    parser.add_argument("--no-undistort", action="store_true", default=CONFIG["no_undistort"])
    parser.add_argument("--focal-scale", type=float, default=CONFIG["focal_scale"])

    # Parameter pairing
    parser.add_argument("--front-rear-distance", type=float, default=CONFIG["front_rear_distance"],
                        help="Jarak titik tengah marker depan-belakang pada robot, meter.")
    parser.add_argument("--distance-tolerance", type=float, default=CONFIG["distance_tolerance"],
                        help="Toleransi jarak marker, meter.")
    parser.add_argument("--disable-world-bounds", action="store_true",
                        default=CONFIG["disable_world_bounds"])

    # Output
    _ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser.add_argument("--output-csv", type=Path,
                        default=DEFAULT_OUTPUT_DIR / "trajectory_result" / f"trajectory_yolo_{_ts}.csv")
    parser.add_argument("--debug-video", type=Path,
                        default=DEFAULT_OUTPUT_DIR / "recordings" / "debug_tracking_yolo.mp4")
    parser.add_argument("--debug-frames", type=Path,
                        default=DEFAULT_OUTPUT_DIR / "debug_frames_yolo")


    # Display & record
    parser.add_argument("--show", action="store_true", default=CONFIG["show_preview"])
    parser.add_argument("--focus", type=int, default=CONFIG["camera_focus"],
                        help="Nilai manual focus kamera.")
    parser.add_argument("--record", action="store_true", default=CONFIG["record_video"],
                        help="Rekam video tracking.")
    parser.add_argument("--record-dir", type=Path,
                        default=DEFAULT_OUTPUT_DIR / "recordings",
                        help="Folder output rekaman video tracking.")
    parser.add_argument("--record-fps", type=float, default=CONFIG["record_fps"],
                        help="FPS video rekaman tracking.")
    parser.add_argument("--record-fourcc", type=str, default=CONFIG["record_fourcc"],
                        help="Codec video rekaman (mp4v, XVID, avc1).")
    parser.add_argument("--save-debug-video", action="store_true",
                        default=CONFIG["save_debug_video"],
                        help="Simpan debug video (semua frame).")
    parser.add_argument("--debug-video-fps", type=float, default=CONFIG["debug_video_fps"],
                        help="FPS debug video.")
    parser.add_argument("--debug-video-fourcc", type=str, default=CONFIG["debug_video_fourcc"],
                        help="Codec debug video.")
    parser.add_argument("--save-debug-frames", action="store_true",
                        default=CONFIG["save_debug_frames"],
                        help="Simpan frame PNG ke folder debug_frames.")
    parser.add_argument("--save-every", type=int, default=CONFIG["save_every_n_frames"],
                        help="Simpan 1 frame setiap N frame (jika --save-debug-frames aktif).")
    parser.add_argument("--save-csv", action="store_true", default=CONFIG["save_csv"],
                        help="Simpan trajectory ke CSV.")
    parser.add_argument("--max-frames", type=int, default=CONFIG["max_frames"])
    parser.add_argument("--ws-enable", action="store_true",
                        help="Aktifkan streaming pose valid ke ROS WebSocket bridge.")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8766/yolo",
                        help="URL WebSocket ROS bridge, contoh ws://192.168.1.10:8766/yolo.")
    parser.add_argument("--ws-queue-size", type=int, default=30,
                        help="Jumlah payload maksimum yang ditahan saat koneksi lambat/putus.")
    parser.add_argument("--ws-reconnect-s", type=float, default=1.0,
                        help="Interval reconnect WebSocket saat koneksi gagal.")

    return parser.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Update class indices jika user override lewat argumen
    global CLASS_DEPAN, CLASS_BELAKANG, CLASS_NAMES
    CLASS_DEPAN = args.cls_depan
    CLASS_BELAKANG = args.cls_belakang
    CLASS_NAMES = {CLASS_DEPAN: "depan", CLASS_BELAKANG: "belakang"}

    # Tentukan mode sumber input
    is_camera_mode = not args.video and not args.image_dir
    if is_camera_mode:
        args.show = True
        # CATATAN: args.record TIDAK dipaksa True di sini.
        # Nilai diambil sepenuhnya dari CONFIG["record_video"] atau argumen --record.

    # Load model YOLO — resolved_device sudah fallback ke "cpu" jika tidak ada CUDA
    yolo_model, resolved_device = load_yolo_model(args.model, device=args.device)
    args.device = resolved_device   # pastikan detect_markers_yolo pakai device yang sudah divalidasi
    active_device = resolved_device.upper()

    # Load homography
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

    # Undistort maps
    maps = None
    if not args.no_undistort:
        k, d, dim = load_intrinsic_npz(args.intrinsic)
        maps = build_undistort_maps(k, d, dim, args.focal_scale)

    # Siapkan folder output
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.debug_video.parent.mkdir(parents=True, exist_ok=True)
    args.debug_frames.mkdir(parents=True, exist_ok=True)

    # Siapkan folder rekaman
    record_writer = None
    record_path = None
    if args.record:
        args.record_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        record_path = args.record_dir / f"tracking_yolo_{timestamp}.mp4"
        print(f"[INFO] Rekaman video   : AKTIF  → {record_path}")
        print(f"[INFO]   FPS={args.record_fps}  codec={args.record_fourcc}")
    else:
        print("[INFO] Rekaman video   : NONAKTIF (CONFIG record_video=False)")

    smoother = PoseSmoother(alpha=CONFIG["smoother_alpha"])
    video_out = None
    run_start_epoch_s = time.time()
    run_start_iso = datetime.fromtimestamp(run_start_epoch_s).isoformat(timespec="milliseconds")
    start_t = time.perf_counter()
    fps_counter = 0
    fps_time = start_t
    fps_display = 0.0
    yolo_origin = None
    ws_sender = None
    if args.ws_enable:
        ws_sender = WebSocketPoseSender(args.ws_url, args.ws_queue_size, args.ws_reconnect_s)
        ws_sender.start()
    else:
        print("[INFO] WebSocket YOLO : NONAKTIF")

    # Print status konfigurasi saat startup
    print(f"[INFO] Save CSV        : {'AKTIF' if args.save_csv else 'NONAKTIF'}  → {args.output_csv if args.save_csv else '(dilewati)'}")
    print(f"[INFO] Debug video     : {'AKTIF' if args.save_debug_video else 'NONAKTIF'}  → {args.debug_video if args.save_debug_video else '(dilewati)'}")
    print(f"[INFO] Debug frames    : {'AKTIF' if args.save_debug_frames else 'NONAKTIF'} (setiap {args.save_every} frame)")
    print("[INFO] Frame koordinat : deteksi valid pertama = (0,0), +X depan robot, +Y kiri robot")

    print(f"[INFO] Run start epoch : {run_start_epoch_s:.6f} ({run_start_iso})")

    # Buka file CSV jika diaktifkan; jika tidak, pakai nullcontext
    _csv_ctx = (
        args.output_csv.open("w", newline="", encoding="utf-8")
        if args.save_csv
        else contextlib.nullcontext()
    )
    with _csv_ctx as f:
        if args.save_csv:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "frame_index",
                    "timestamp_s",
                    "time_rel_s",
                    "wall_time_epoch_s",
                    "capture_wall_time_epoch_s",
                    "detect_done_wall_time_epoch_s",
                    "send_wall_time_epoch_s",
                    "run_start_epoch_s",
                    "run_start_iso",
                    "source_name",
                    "x_m",
                    "y_m",
                    "yaw_rad",
                    "yaw_deg",
                    "robot_x_m",
                    "robot_y_m",
                    "robot_yaw_rad",
                    "robot_yaw_deg",
                    "x_rel_m",
                    "y_rel_m",
                    "yaw_rel_rad",
                    "yaw_rel_deg",
                    "origin_x_m",
                    "origin_y_m",
                    "origin_yaw_rad",
                    "origin_yaw_deg",
                    "depan_x_m",
                    "depan_y_m",
                    "belakang_x_m",
                    "belakang_y_m",
                    "depan_conf",
                    "belakang_conf",
                    "marker_distance_m",
                    "confidence",
                    "detected",
                ],
            )
            writer.writeheader()

        for frame_idx, frame, source_name, capture_wall_time_epoch_s in frame_source(args):
            if args.max_frames and frame_idx >= args.max_frames:
                break

            frame = maybe_undistort(frame, maps)
            debug = frame.copy()

            # ── Deteksi YOLO ──────────────────────────────────────────────
            depan_dets, belakang_dets = detect_markers_yolo(
                yolo_model,
                frame,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                imgsz=args.imgsz,
                device=args.device,
            )
            detect_done_wall_time_epoch_s = time.time()
            # ── Pilih pasangan terbaik ────────────────────────────────────
            pair = choose_pair(
                depan_dets,
                belakang_dets,
                homography,
                args.front_rear_distance,
                args.distance_tolerance,
                world_bounds,
                linearization,
            )
            # ── Visualisasi semua deteksi ─────────────────────────────────
            for idx, det in enumerate(depan_dets[:5]):
                draw_yolo_detection(debug, det, COLOR_DEPAN, f"D{idx}", label_slot=idx)
            for idx, det in enumerate(belakang_dets[:5]):
                draw_yolo_detection(debug, det, COLOR_BELAKANG, f"B{idx}", label_slot=idx + len(depan_dets[:5]))

            # ── FPS counter ───────────────────────────────────────────────
            fps_counter += 1
            now = time.perf_counter()
            if now - fps_time >= 1.0:
                fps_display = fps_counter / (now - fps_time)
                fps_counter = 0
                fps_time = now

            t = now - start_t
            wall_time_epoch_s = capture_wall_time_epoch_s
            row = {
                "frame_index": frame_idx,
                "timestamp_s": f"{t:.6f}",
                "time_rel_s": f"{t:.6f}",
                "wall_time_epoch_s": f"{wall_time_epoch_s:.6f}",
                "capture_wall_time_epoch_s": f"{capture_wall_time_epoch_s:.6f}",
                "detect_done_wall_time_epoch_s": f"{detect_done_wall_time_epoch_s:.6f}",
                "send_wall_time_epoch_s": "",
                "run_start_epoch_s": f"{run_start_epoch_s:.6f}",
                "run_start_iso": run_start_iso,
                "source_name": source_name,
                "x_m": "",
                "y_m": "",
                "yaw_rad": "",
                "yaw_deg": "",
                "robot_x_m": "",
                "robot_y_m": "",
                "robot_yaw_rad": "",
                "robot_yaw_deg": "",
                "x_rel_m": "",
                "y_rel_m": "",
                "yaw_rel_rad": "",
                "yaw_rel_deg": "",
                "origin_x_m": "",
                "origin_y_m": "",
                "origin_yaw_rad": "",
                "origin_yaw_deg": "",
                "depan_x_m": "",
                "depan_y_m": "",
                "belakang_x_m": "",
                "belakang_y_m": "",
                "depan_conf": "",
                "belakang_conf": "",
                "marker_distance_m": "",
                "confidence": "0.000",
                "detected": 0,
            }

            if pair is not None:
                dep, bel, dx, dy, bx, by, dist, score = pair
                raw_x = 0.5 * (dx + bx)
                raw_y = 0.5 * (dy + by)
                raw_yaw = math.atan2(dy - by, dx - bx)
                if yolo_origin is None:
                    yolo_origin = (raw_x, raw_y, raw_yaw)
                    print(
                        "[INFO] Origin YOLO diset dari deteksi valid pertama: "
                        f"x={raw_x:.6f} y={raw_y:.6f} yaw={math.degrees(raw_yaw):.3f} deg"
                    )
                x, y, yaw = smoother.update(raw_x, raw_y, raw_yaw)
                x_rel, y_rel, yaw_rel = pose_to_start_frame(x, y, yaw, yolo_origin)
                confidence = max(0.0, min(1.0, 0.5 * score))

                # Gambar pasangan terpilih
                draw_yolo_detection(debug, dep, (0, 255, 0), "DEPAN", label_slot=0)
                draw_yolo_detection(debug, bel, (0, 255, 0), "BELAKANG", label_slot=1)

                # Garis penghubung
                cv2.line(
                    debug,
                    (int(dep.center_px[0]), int(dep.center_px[1])),
                    (int(bel.center_px[0]), int(bel.center_px[1])),
                    COLOR_LINE, 2,
                )

                # Info pose
                draw_status_text(
                    debug,
                    f"x0={x_rel:.2f} y0={y_rel:.2f} yaw0={math.degrees(yaw_rel):.1f} deg dist={dist:.2f}",
                    (15, 42),
                    COLOR_TEXT_OK,
                    scale=0.62,
                    thickness=2,
                )

                row.update({
                    "x_m": f"{x:.6f}",
                    "y_m": f"{y:.6f}",
                    "yaw_rad": f"{yaw:.6f}",
                    "yaw_deg": f"{math.degrees(yaw):.3f}",
                    "robot_x_m": f"{x_rel:.6f}",
                    "robot_y_m": f"{y_rel:.6f}",
                    "robot_yaw_rad": f"{yaw_rel:.6f}",
                    "robot_yaw_deg": f"{math.degrees(yaw_rel):.3f}",
                    "x_rel_m": f"{x_rel:.6f}",
                    "y_rel_m": f"{y_rel:.6f}",
                    "yaw_rel_rad": f"{yaw_rel:.6f}",
                    "yaw_rel_deg": f"{math.degrees(yaw_rel):.3f}",
                    "origin_x_m": f"{yolo_origin[0]:.6f}",
                    "origin_y_m": f"{yolo_origin[1]:.6f}",
                    "origin_yaw_rad": f"{yolo_origin[2]:.6f}",
                    "origin_yaw_deg": f"{math.degrees(yolo_origin[2]):.3f}",
                    "depan_x_m": f"{dx:.6f}",
                    "depan_y_m": f"{dy:.6f}",
                    "belakang_x_m": f"{bx:.6f}",
                    "belakang_y_m": f"{by:.6f}",
                    "depan_conf": f"{dep.confidence:.3f}",
                    "belakang_conf": f"{bel.confidence:.3f}",
                    "marker_distance_m": f"{dist:.6f}",
                    "confidence": f"{confidence:.3f}",
                    "detected": 1,
                })
                if ws_sender is not None:
                    send_wall_time_epoch_s = time.time()
                    row["send_wall_time_epoch_s"] = f"{send_wall_time_epoch_s:.6f}"
                    ws_sender.send({
                        "schema": "agv_yolo_marker_pose_v1",
                        "frame_index": frame_idx,
                        "source_name": source_name,
                        "timestamp_s": t,
                        "time_rel_s": t,
                        "wall_time_epoch_s": wall_time_epoch_s,
                        "capture_wall_time_epoch_s": capture_wall_time_epoch_s,
                        "detect_done_wall_time_epoch_s": detect_done_wall_time_epoch_s,
                        "send_wall_time_epoch_s": send_wall_time_epoch_s,
                        "run_start_epoch_s": run_start_epoch_s,
                        "run_start_iso": run_start_iso,
                        "x_m": x,
                        "y_m": y,
                        "yaw_rad": yaw,
                        "yaw_deg": math.degrees(yaw),
                        "robot_x_m": x_rel,
                        "robot_y_m": y_rel,
                        "robot_yaw_rad": yaw_rel,
                        "robot_yaw_deg": math.degrees(yaw_rel),
                        "x_rel_m": x_rel,
                        "y_rel_m": y_rel,
                        "yaw_rel_rad": yaw_rel,
                        "yaw_rel_deg": math.degrees(yaw_rel),
                        "origin_x_m": yolo_origin[0],
                        "origin_y_m": yolo_origin[1],
                        "origin_yaw_rad": yolo_origin[2],
                        "origin_yaw_deg": math.degrees(yolo_origin[2]),
                        "depan_x_m": dx,
                        "depan_y_m": dy,
                        "belakang_x_m": bx,
                        "belakang_y_m": by,
                        "depan_conf": dep.confidence,
                        "belakang_conf": bel.confidence,
                        "marker_distance_m": dist,
                        "confidence": confidence,
                        "detected": 1,
                    })
            else:
                diag = diagnose_pair(
                    depan_dets, belakang_dets, homography,
                    args.front_rear_distance, args.distance_tolerance, world_bounds, linearization,
                )
                draw_status_text(
                    debug,
                    f"NO VALID PAIR | depan={len(depan_dets)} belakang={len(belakang_dets)}",
                    (15, 42),
                    COLOR_TEXT_NO,
                    scale=0.60,
                    thickness=2,
                )
                draw_status_text(debug, diag, (15, 70), (0, 180, 255), scale=0.46, thickness=1)

            # FPS overlay
            draw_status_text(
                debug,
                f"FPS: {fps_display:.1f} | Aliyus Hedri || YOLO26 | {active_device}",
                (15, debug.shape[0] - 15),
                (200, 200, 200),
                scale=0.50,
                thickness=1,
            )
            if args.save_csv:
                writer.writerow(row)

            # Debug video (semua frame)
            if args.save_debug_video:
                if video_out is None:
                    h, w = debug.shape[:2]
                    fourcc_dbg = cv2.VideoWriter_fourcc(*args.debug_video_fourcc)
                    video_out = cv2.VideoWriter(
                        str(args.debug_video), fourcc_dbg, args.debug_video_fps, (w, h)
                    )
                video_out.write(debug)

            # Rekaman video tracking
            if args.record and record_path is not None:
                if record_writer is None:
                    h, w = debug.shape[:2]
                    fourcc_rec = cv2.VideoWriter_fourcc(*args.record_fourcc)
                    record_writer = cv2.VideoWriter(
                        str(record_path), fourcc_rec, args.record_fps, (w, h)
                    )
                record_writer.write(debug)

            # Debug frames (simpan PNG per-N-frame)
            if args.save_debug_frames and frame_idx % args.save_every == 0:
                frame_path = args.debug_frames / f"frame_{frame_idx:06d}.png"
                cv2.imwrite(str(frame_path), debug)

            # Preview window
            if args.show:
                if frame_idx == 0:
                    # Buat window sekali saja saat frame pertama
                    cv2.namedWindow("YOLO26 Marker Tracker", cv2.WINDOW_NORMAL)
                    ph = int(debug.shape[0] * CONFIG["preview_scale"])
                    pw = int(debug.shape[1] * CONFIG["preview_scale"])
                cv2.resizeWindow("YOLO26 Marker Tracker", pw, ph)
                cv2.imshow("YOLO26 Marker Tracker", debug)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

    if video_out is not None:
        video_out.release()
    if record_writer is not None:
        record_writer.release()
        print(f"[OK] rekaman tracking: {record_path}")
    if ws_sender is not None:
        ws_sender.stop()
    if args.show:
        cv2.destroyAllWindows()

    print(f"[OK] trajectory: {args.output_csv}")
    print(f"[OK] debug video: {args.debug_video}")
    print(f"[OK] debug frames: {args.debug_frames}")


if __name__ == "__main__":
    main()
