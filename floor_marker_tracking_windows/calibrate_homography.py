from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common import (
    DEFAULT_DATASET_DIR,
    DEFAULT_HOMOGRAPHY_PATH,
    DEFAULT_LABEL_PATH,
    load_labels,
    save_homography,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Hitung homography pixel gambar ke koordinat lantai.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABEL_PATH)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_HOMOGRAPHY_PATH)
    parser.add_argument("--debug-image", type=Path, default=DEFAULT_HOMOGRAPHY_PATH.parent / "homography_debug.png")
    parser.add_argument("--ransac-threshold-m", type=float, default=0.08)
    return parser.parse_args()


def main():
    args = parse_args()
    labels = [row for row in load_labels(args.labels) if row.accepted and row.pixel_x >= 0 and row.pixel_y >= 0]
    if len(labels) < 4:
        raise RuntimeError(f"Butuh minimal 4 label accepted. Saat ini: {len(labels)}")

    image_points = np.array([[row.pixel_x, row.pixel_y] for row in labels], dtype=np.float64)
    world_points = np.array([[row.world_x_m, row.world_y_m] for row in labels], dtype=np.float64)
    h, inlier_mask = cv2.findHomography(image_points, world_points, cv2.RANSAC, args.ransac_threshold_m)
    if h is None:
        raise RuntimeError("cv2.findHomography gagal. Cek label pixel/world.")

    projected = cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), h).reshape(-1, 2)
    errors = np.linalg.norm(projected - world_points, axis=1)
    inliers = inlier_mask.reshape(-1).astype(bool) if inlier_mask is not None else np.ones(len(labels), dtype=bool)
    inlier_errors = errors[inliers]

    data = {
        "H": h,
        "source": {
            "labels": str(args.labels),
            "image_dir": str(args.image_dir),
        },
        "stats": {
            "num_labels": int(len(labels)),
            "num_inliers": int(inliers.sum()),
            "mean_error_m": float(errors.mean()),
            "median_error_m": float(np.median(errors)),
            "mean_inlier_error_m": float(inlier_errors.mean()) if len(inlier_errors) else None,
            "max_error_m": float(errors.max()),
        },
        "world_bounds": {
            "min_x_m": float(world_points[:, 0].min()),
            "max_x_m": float(world_points[:, 0].max()),
            "min_y_m": float(world_points[:, 1].min()),
            "max_y_m": float(world_points[:, 1].max()),
            "margin_m": 0.50,
        },
        "frames": {
            "image_pixel": "input undistorted image pixel",
            "floor_world": "x forward meter, y left meter",
        },
    }
    save_homography(args.output, data)

    first_image = args.image_dir / labels[0].filename
    img = cv2.imread(str(first_image))
    if img is not None:
        for row, err, ok in zip(labels, errors, inliers):
            color = (0, 255, 0) if ok else (0, 0, 255)
            p = (int(round(row.pixel_x)), int(round(row.pixel_y)))
            cv2.circle(img, p, 6, color, 2)
            cv2.putText(
                img,
                f"{row.grid_index}:{err*100:.1f}cm",
                (p[0] + 8, p[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2,
                cv2.LINE_AA,
            )
        args.debug_image.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.debug_image), img)

    print(f"[OK] homography: {args.output}")
    print(f"[OK] labels={len(labels)} inliers={int(inliers.sum())}")
    print(f"[OK] mean error={errors.mean()*100:.2f} cm | median={np.median(errors)*100:.2f} cm | max={errors.max()*100:.2f} cm")
    if img is not None:
        print(f"[OK] debug image: {args.debug_image}")


if __name__ == "__main__":
    main()
