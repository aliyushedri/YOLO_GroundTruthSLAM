from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from common import DEFAULT_OUTPUT_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="Bandingkan trajectory floor marker dengan CSV SLAM/FAST-LIO.")
    parser.add_argument("--floor-csv", type=Path, default=DEFAULT_OUTPUT_DIR / "trajectory_floor_marker.csv")
    parser.add_argument("--slam-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "comparison_plot.png")
    parser.add_argument("--floor-x", default="x_m")
    parser.add_argument("--floor-y", default="y_m")
    parser.add_argument("--slam-x", default="x_m")
    parser.add_argument("--slam-y", default="y_m")
    return parser.parse_args()


def load_xy(path: Path, x_col: str, y_col: str):
    xs, ys = [], []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if x_col not in reader.fieldnames or y_col not in reader.fieldnames:
            raise RuntimeError(f"Kolom {x_col}/{y_col} tidak ada di {path}. Kolom tersedia: {reader.fieldnames}")
        for row in reader:
            if not row.get(x_col) or not row.get(y_col):
                continue
            xs.append(float(row[x_col]))
            ys.append(float(row[y_col]))
    return xs, ys


def main():
    args = parse_args()
    floor_x, floor_y = load_xy(args.floor_csv, args.floor_x, args.floor_y)
    slam_x, slam_y = load_xy(args.slam_csv, args.slam_x, args.slam_y)
    if not floor_x:
        raise RuntimeError(f"Tidak ada data valid di {args.floor_csv}")
    if not slam_x:
        raise RuntimeError(f"Tidak ada data valid di {args.slam_csv}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 7))
    plt.plot(floor_x, floor_y, "-o", markersize=2, linewidth=1.4, label="Floor marker")
    plt.plot(slam_x, slam_y, "-", linewidth=1.4, label="SLAM / FAST-LIO")
    plt.axis("equal")
    plt.grid(True, alpha=0.35)
    plt.xlabel("x forward (m)")
    plt.ylabel("y left (m)")
    plt.title("Trajectory comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.output, dpi=180)
    print(f"[OK] plot: {args.output}")


if __name__ == "__main__":
    main()
