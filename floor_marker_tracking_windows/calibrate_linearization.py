from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from common import (
    DEFAULT_HOMOGRAPHY_PATH,
    DEFAULT_LABEL_PATH,
    DEFAULT_LINEARIZATION_PATH,
    load_homography,
    load_labels,
    pixel_to_world_linearized,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fit linearisasi residual polynomial setelah homography."
    )
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABEL_PATH)
    parser.add_argument("--homography", type=Path, default=DEFAULT_HOMOGRAPHY_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_LINEARIZATION_PATH)
    parser.add_argument(
        "--debug-image",
        type=Path,
        default=DEFAULT_LINEARIZATION_PATH.parent / "linearization_debug.png",
    )
    parser.add_argument("--degree", type=int, default=3)
    return parser.parse_args()


def polynomial_terms(degree: int) -> list[tuple[int, int]]:
    terms = []
    for total in range(degree + 1):
        for px in range(total + 1):
            py = total - px
            terms.append((px, py))
    return terms


def design_matrix(normalized_xy: np.ndarray, terms: list[tuple[int, int]]) -> np.ndarray:
    x = normalized_xy[:, 0]
    y = normalized_xy[:, 1]
    return np.column_stack([(x ** px) * (y ** py) for px, py in terms])


def transform_points(homography: np.ndarray, image_points: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), homography).reshape(-1, 2)


def fit_model(
    homography_world: np.ndarray,
    residual: np.ndarray,
    degree: int,
) -> dict:
    center = homography_world.mean(axis=0)
    scale = np.maximum(homography_world.std(axis=0), 1e-12)
    terms = polynomial_terms(degree)
    normalized = (homography_world - center) / scale
    design = design_matrix(normalized, terms)
    coef_dx = np.linalg.lstsq(design, residual[:, 0], rcond=None)[0]
    coef_dy = np.linalg.lstsq(design, residual[:, 1], rcond=None)[0]
    return {
        "method": "poly_residual",
        "degree": int(degree),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "terms": [list(term) for term in terms],
        "coefficients": {
            "dx": coef_dx.tolist(),
            "dy": coef_dy.tolist(),
        },
    }


def apply_model(points: np.ndarray, model: dict) -> np.ndarray:
    center = np.array(model["center"], dtype=np.float64)
    scale = np.maximum(np.array(model["scale"], dtype=np.float64), 1e-12)
    terms = [tuple(term) for term in model["terms"]]
    coefficients = model["coefficients"]
    normalized = (points - center) / scale
    design = design_matrix(normalized, terms)
    correction = np.column_stack([
        design @ np.array(coefficients["dx"], dtype=np.float64),
        design @ np.array(coefficients["dy"], dtype=np.float64),
    ])
    return points + correction


def error_stats(errors: np.ndarray) -> dict:
    return {
        "mean_error_m": float(errors.mean()),
        "median_error_m": float(np.median(errors)),
        "max_error_m": float(errors.max()),
    }


def leave_one_out_errors(
    homography_world: np.ndarray,
    target_world: np.ndarray,
    degree: int,
) -> np.ndarray:
    predictions = []
    for i in range(len(homography_world)):
        mask = np.ones(len(homography_world), dtype=bool)
        mask[i] = False
        residual = target_world[mask] - homography_world[mask]
        model = fit_model(homography_world[mask], residual, degree)
        predictions.append(apply_model(homography_world[i : i + 1], model)[0])
    return np.linalg.norm(np.array(predictions) - target_world, axis=1)


def draw_debug_image(
    output_path: Path,
    homography_world: np.ndarray,
    target_world: np.ndarray,
    linearized_world: np.ndarray,
) -> None:
    all_points = np.vstack([homography_world, target_world, linearized_world])
    min_xy = all_points.min(axis=0)
    max_xy = all_points.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-6)
    size = np.array([1200, 900], dtype=np.float64)
    margin = 70.0
    scale = min((size[0] - 2 * margin) / span[0], (size[1] - 2 * margin) / span[1])

    def to_canvas(points: np.ndarray) -> np.ndarray:
        xy = (points - min_xy) * scale + margin
        xy[:, 1] = size[1] - xy[:, 1]
        return np.round(xy).astype(int)

    image = np.full((int(size[1]), int(size[0]), 3), 255, dtype=np.uint8)
    h_px = to_canvas(homography_world.copy())
    t_px = to_canvas(target_world.copy())
    l_px = to_canvas(linearized_world.copy())

    for h, t, l in zip(h_px, t_px, l_px):
        cv2.line(image, tuple(h), tuple(t), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.line(image, tuple(l), tuple(t), (0, 160, 0), 1, cv2.LINE_AA)
        cv2.circle(image, tuple(t), 4, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, tuple(h), 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(image, tuple(l), 3, (0, 160, 0), -1, cv2.LINE_AA)

    cv2.putText(image, "black=target red=homography green=linearized", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)


def main():
    args = parse_args()
    if args.degree < 1:
        raise ValueError("--degree harus >= 1")

    labels = [
        row for row in load_labels(args.labels)
        if row.accepted and row.pixel_x >= 0 and row.pixel_y >= 0
    ]
    if len(labels) < 4:
        raise RuntimeError(f"Butuh minimal 4 label accepted. Saat ini: {len(labels)}")

    homography_data = load_homography(args.homography)
    homography = homography_data["H"]
    image_points = np.array([[row.pixel_x, row.pixel_y] for row in labels], dtype=np.float64)
    target_world = np.array([[row.world_x_m, row.world_y_m] for row in labels], dtype=np.float64)

    homography_world = transform_points(homography, image_points)
    homography_errors = np.linalg.norm(homography_world - target_world, axis=1)
    residual = target_world - homography_world

    model = fit_model(homography_world, residual, args.degree)
    linearized_world = apply_model(homography_world, model)
    linearized_errors = np.linalg.norm(linearized_world - target_world, axis=1)
    loo_errors = leave_one_out_errors(homography_world, target_world, args.degree)

    output = {
        **model,
        "source": {
            "labels": str(args.labels),
            "homography": str(args.homography),
        },
        "stats": {
            "num_labels": int(len(labels)),
            "homography": error_stats(homography_errors),
            "linearized_train": error_stats(linearized_errors),
            "linearized_leave_one_out": error_stats(loo_errors),
        },
        "frames": homography_data.get("frames", {}),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        yaml.safe_dump(output, f, sort_keys=False)

    draw_debug_image(args.debug_image, homography_world, target_world, linearized_world)

    # Smoke-test path yang dipakai tracker.
    _ = pixel_to_world_linearized(homography, tuple(image_points[0]), output)

    print(f"[OK] linearization: {args.output}")
    print(f"[OK] labels={len(labels)} degree={args.degree} terms={len(model['terms'])}")
    print(
        "[OK] homography error="
        f"{homography_errors.mean()*100:.2f}/{np.median(homography_errors)*100:.2f}/"
        f"{homography_errors.max()*100:.2f} cm mean/median/max"
    )
    print(
        "[OK] linearized train error="
        f"{linearized_errors.mean()*100:.2f}/{np.median(linearized_errors)*100:.2f}/"
        f"{linearized_errors.max()*100:.2f} cm mean/median/max"
    )
    print(
        "[OK] linearized LOO error="
        f"{loo_errors.mean()*100:.2f}/{np.median(loo_errors)*100:.2f}/"
        f"{loo_errors.max()*100:.2f} cm mean/median/max"
    )
    print(f"[OK] debug image: {args.debug_image}")


if __name__ == "__main__":
    main()
