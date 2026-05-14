from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "calibration_output" / "extrinsic_dataset2"
DEFAULT_INTRINSIC_PATH = PROJECT_ROOT / "calibration_output" / "fisheye_charuco_calibration.npz"
DEFAULT_LABEL_PATH = Path(__file__).resolve().parent / "labels" / "floor_points2.csv"
DEFAULT_HOMOGRAPHY_PATH = Path(__file__).resolve().parent / "calibration" / "homography2.yaml"
DEFAULT_LINEARIZATION_PATH = Path(__file__).resolve().parent / "calibration" / "linearization2.yaml"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "outputs2"


@dataclass
class LabelPoint:
    filename: str
    pixel_x: float
    pixel_y: float
    grid_index: int
    world_x_m: float
    world_y_m: float
    accepted: int = 1


@dataclass
class MarkerDetection:
    color_name: str
    center_px: tuple[float, float]
    radius_px: float
    area_px: float
    circularity: float
    aspect_ratio: float
    white_ratio: float
    confidence: float
    contour: np.ndarray


def numeric_index(path: Path) -> int:
    matches = re.findall(r"(\d+)", path.stem)
    if not matches:
        raise ValueError(f"Tidak ada index angka pada nama file: {path.name}")
    return int(matches[-1])


def list_image_files(image_dir: Path, pattern: str = "undistorted_*.png") -> list[Path]:
    def sort_key(path: Path):
        try:
            return (0, numeric_index(path), path.name)
        except ValueError:
            return (1, 0, path.name)

    files = sorted(image_dir.glob(pattern), key=sort_key)
    if not files:
        raise FileNotFoundError(f"Tidak ada gambar '{pattern}' di {image_dir}")
    return files


def grid_index_to_world(
    index: int,
    tile_size_m: float = 0.40,
    points_per_lane: int = 5,
) -> tuple[float, float]:
    lane = index // points_per_lane
    offset = index % points_per_lane
    if lane % 2 == 0:
        x = offset * tile_size_m
    else:
        x = (points_per_lane - 1 - offset) * tile_size_m
    y = lane * tile_size_m
    return x, y


def load_labels(csv_path: Path) -> list[LabelPoint]:
    if not csv_path.exists():
        return []
    labels: list[LabelPoint] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(
                LabelPoint(
                    filename=row["filename"],
                    pixel_x=float(row["pixel_x"]),
                    pixel_y=float(row["pixel_y"]),
                    grid_index=int(row["grid_index"]),
                    world_x_m=float(row["world_x_m"]),
                    world_y_m=float(row["world_y_m"]),
                    accepted=int(row.get("accepted", "1")),
                )
            )
    return labels


def save_labels(csv_path: Path, labels: Iterable[LabelPoint]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(labels)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "pixel_x",
                "pixel_y",
                "grid_index",
                "world_x_m",
                "world_y_m",
                "accepted",
            ],
        )
        writer.writeheader()
        for label in rows:
            writer.writerow(label.__dict__)


def load_intrinsic_npz(path: Path):
    data = np.load(path)
    k = data["K"].astype(np.float64)
    d = data["D"].astype(np.float64)
    dim = tuple(int(x) for x in data["DIM"])
    return k, d, dim


def build_undistort_maps(k, d, dim, focal_scale: float = 0.85):
    new_k = k.copy()
    new_k[0, 0] *= focal_scale
    new_k[1, 1] *= focal_scale
    return cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), new_k, dim, cv2.CV_16SC2)


def maybe_undistort(frame, maps):
    if maps is None:
        return frame
    map1, map2 = maps
    if frame.shape[1::-1] != (map1.shape[1], map1.shape[0]):
        frame = cv2.resize(frame, (map1.shape[1], map1.shape[0]), interpolation=cv2.INTER_AREA)
    return cv2.remap(frame, map1, map2, interpolation=cv2.INTER_LINEAR)


def pixel_to_world(homography: np.ndarray, point_px: tuple[float, float]) -> tuple[float, float]:
    src = np.array([[[point_px[0], point_px[1]]]], dtype=np.float64)
    dst = cv2.perspectiveTransform(src, homography)
    return float(dst[0, 0, 0]), float(dst[0, 0, 1])


def load_linearization(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    data["center"] = np.array(data["center"], dtype=np.float64)
    data["scale"] = np.array(data["scale"], dtype=np.float64)
    data["terms"] = [tuple(int(v) for v in term) for term in data["terms"]]
    coefficients = data["coefficients"]
    data["coefficients"] = {
        "dx": np.array(coefficients["dx"], dtype=np.float64),
        "dy": np.array(coefficients["dy"], dtype=np.float64),
    }
    return data


def _poly_design_matrix(world_xy: np.ndarray, terms: list[tuple[int, int]]) -> np.ndarray:
    x = world_xy[:, 0]
    y = world_xy[:, 1]
    return np.column_stack([(x ** px) * (y ** py) for px, py in terms])


def apply_linearization(world_xy, linearization: dict | None = None):
    if linearization is None:
        return world_xy

    original = np.asarray(world_xy, dtype=np.float64)
    one_point = original.ndim == 1
    points = original.reshape(-1, 2)

    center = linearization["center"]
    scale = np.maximum(linearization["scale"], 1e-12)
    normalized = (points - center) / scale
    design = _poly_design_matrix(normalized, linearization["terms"])
    coefficients = linearization["coefficients"]
    correction = np.column_stack([
        design @ coefficients["dx"],
        design @ coefficients["dy"],
    ])
    corrected = points + correction

    if one_point:
        return float(corrected[0, 0]), float(corrected[0, 1])
    return corrected.reshape(original.shape)


def pixel_to_world_linearized(
    homography: np.ndarray,
    point_px: tuple[float, float],
    linearization: dict | None = None,
) -> tuple[float, float]:
    world = pixel_to_world(homography, point_px)
    return apply_linearization(world, linearization)


def load_homography(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    data["H"] = np.array(data["H"], dtype=np.float64)
    return data


def save_homography(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = dict(data)
    serializable["H"] = np.asarray(data["H"], dtype=float).tolist()
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(serializable, f, sort_keys=False)


def red_mask_hsv(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    low1 = np.array([0, 55, 45], dtype=np.uint8)
    high1 = np.array([12, 255, 255], dtype=np.uint8)
    low2 = np.array([145, 45, 45], dtype=np.uint8)
    high2 = np.array([179, 255, 255], dtype=np.uint8)
    return cv2.bitwise_or(cv2.inRange(hsv, low1, high1), cv2.inRange(hsv, low2, high2))


def blue_mask_hsv(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Hue [90–130] covers cyan/teal/blue. Saturation min=80 rejects near-white objects
    # (lampu plafon, dinding putih). Value min=40 membuang shadow.
    hsv_mask = cv2.inRange(
        hsv,
        np.array([90, 80, 40], dtype=np.uint8),
        np.array([130, 255, 255], dtype=np.uint8),
    )

    b, g, r = cv2.split(frame_bgr)
    b_i = b.astype(np.int16)
    g_i = g.astype(np.int16)
    r_i = r.astype(np.int16)
    # Syarat ketat: biru harus dominan terhadap merah DAN hijau, bukan sekedar "tidak merah"
    cyan_like = (
        (b_i > 80)
        & (r_i < 140)
        & ((b_i - r_i) > 40)
        & ((b_i - g_i) > 10)
    ).astype(np.uint8) * 255

    return cv2.bitwise_or(hsv_mask, cyan_like)


def cleanup_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def white_backing_ratio(frame_bgr: np.ndarray, contour: np.ndarray, expand: float = 0.8) -> float:
    x, y, w, h = cv2.boundingRect(contour)
    pad = int(round(max(w, h) * expand))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(frame_bgr.shape[1], x + w + pad)
    y1 = min(frame_bgr.shape[0], y + h + pad)
    if x1 <= x0 or y1 <= y0:
        return 0.0

    roi = frame_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, np.array([0, 0, 70], dtype=np.uint8), np.array([179, 150, 255], dtype=np.uint8))

    shifted = contour.copy()
    shifted[:, 0, 0] -= x0
    shifted[:, 0, 1] -= y0
    colored = np.zeros(white.shape, dtype=np.uint8)
    cv2.drawContours(colored, [shifted], -1, 255, thickness=-1)
    colored = cv2.dilate(colored, np.ones((5, 5), dtype=np.uint8), iterations=1)
    backing_area = cv2.bitwise_and(white, cv2.bitwise_not(colored))
    return float(np.count_nonzero(backing_area)) / float(backing_area.size)


def white_backing_mask(frame_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(
        hsv,
        np.array([0, 0, 70], dtype=np.uint8),
        np.array([179, 150, 255], dtype=np.uint8),
    )
    return cleanup_mask(white, kernel_size=7)


def marker_mask(frame_bgr: np.ndarray, color_name: str) -> np.ndarray:
    if color_name == "red":
        return red_mask_hsv(frame_bgr)
    if color_name == "blue":
        return blue_mask_hsv(frame_bgr)
    raise ValueError(f"color_name tidak dikenal: {color_name}")


def detect_markers_on_white_backing(
    frame_bgr: np.ndarray,
    color_name: str,
    min_area: float,
    max_area: float,
    min_circularity: float,
    max_aspect_ratio: float,
    min_white_ratio: float,
) -> list[MarkerDetection]:
    backing = white_backing_mask(frame_bgr)
    color_mask = marker_mask(frame_bgr, color_name)
    backing_contours, _ = cv2.findContours(backing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: list[MarkerDetection] = []

    for backing_contour in backing_contours:
        bx, by, bw, bh = cv2.boundingRect(backing_contour)
        backing_area = float(cv2.contourArea(backing_contour))
        if backing_area < max(min_area * 2.0, 250.0) or backing_area > max_area * 20.0:
            continue

        roi_color = color_mask[by : by + bh, bx : bx + bw]
        roi_color = cleanup_mask(roi_color, kernel_size=3)
        contours, _ = cv2.findContours(roi_color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            contour_full = contour.copy()
            contour_full[:, 0, 0] += bx
            contour_full[:, 0, 1] += by
            area = float(cv2.contourArea(contour_full))
            if area < min_area or area > max_area:
                continue
            perimeter = float(cv2.arcLength(contour_full, True))
            if perimeter <= 1e-6:
                continue
            circularity = float(4.0 * math.pi * area / (perimeter * perimeter))
            if circularity < min_circularity:
                continue
            x, y, w, h = cv2.boundingRect(contour_full)
            aspect_ratio = max(w / max(h, 1), h / max(w, 1))
            if aspect_ratio > max_aspect_ratio:
                continue
            white_ratio = white_backing_ratio(frame_bgr, contour_full, expand=0.6)
            if white_ratio < min_white_ratio:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(contour_full)
            extent = area / max(float(w * h), 1.0)
            confidence = min(
                1.0,
                0.42 * circularity + 0.22 * min(extent / 0.75, 1.0) + 0.26 * min(white_ratio / 0.45, 1.0) + 0.10,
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
                    contour=contour_full,
                )
            )

    return detections


def detect_color_markers(
    frame_bgr: np.ndarray,
    color_name: str,
    min_area: float = 80.0,
    max_area: float = 8000.0,
    min_circularity: float = 0.35,
    max_aspect_ratio: float = 2.2,
    require_white_backing: bool = False,
    min_white_ratio: float = 0.18,
) -> list[MarkerDetection]:
    if color_name == "red":
        mask = red_mask_hsv(frame_bgr)
    elif color_name == "blue":
        mask = blue_mask_hsv(frame_bgr)
    else:
        raise ValueError(f"color_name tidak dikenal: {color_name}")

    mask = cleanup_mask(mask)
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
            0.40 * circularity + 0.25 * min(extent / 0.75, 1.0) + 0.25 * min(white_ratio / 0.45, 1.0) + 0.10,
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

    if require_white_backing:
        detections.extend(
            detect_markers_on_white_backing(
                frame_bgr,
                color_name,
                min_area,
                max_area,
                min_circularity,
                max_aspect_ratio,
                min_white_ratio,
            )
        )

    # Merge duplicate detections that come from the direct color path and backing-first path.
    merged: list[MarkerDetection] = []
    for det in sorted(detections, key=lambda d: d.confidence * d.area_px, reverse=True):
        keep = True
        for old in merged:
            dx = det.center_px[0] - old.center_px[0]
            dy = det.center_px[1] - old.center_px[1]
            if math.hypot(dx, dy) < max(det.radius_px, old.radius_px, 12.0):
                keep = False
                break
        if keep:
            merged.append(det)
    return merged


class PoseSmoother:
    def __init__(self, alpha: float = 0.45):
        self.alpha = float(alpha)
        self.xy: np.ndarray | None = None
        self.yaw: float | None = None

    def update(self, x: float, y: float, yaw: float) -> tuple[float, float, float]:
        if self.xy is None or self.yaw is None:
            self.xy = np.array([x, y], dtype=np.float64)
            self.yaw = yaw
            return x, y, yaw
        new_xy = np.array([x, y], dtype=np.float64)
        self.xy = self.alpha * new_xy + (1.0 - self.alpha) * self.xy
        dyaw = math.atan2(math.sin(yaw - self.yaw), math.cos(yaw - self.yaw))
        self.yaw = self.yaw + self.alpha * dyaw
        self.yaw = math.atan2(math.sin(self.yaw), math.cos(self.yaw))
        return float(self.xy[0]), float(self.xy[1]), float(self.yaw)


def draw_detection(frame: np.ndarray, det: MarkerDetection, color: tuple[int, int, int], label: str) -> None:
    cx, cy = det.center_px
    cv2.circle(frame, (int(round(cx)), int(round(cy))), int(round(det.radius_px)), color, 2)
    cv2.circle(frame, (int(round(cx)), int(round(cy))), 3, color, -1)
    cv2.putText(
        frame,
        f"{label} c={det.confidence:.2f} w={det.white_ratio:.2f}",
        (int(cx) + 8, int(cy) - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        2,
        cv2.LINE_AA,
    )
