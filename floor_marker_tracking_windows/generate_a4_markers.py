"""
Generate marker warna robot siap print A4.

Output default:
  print_templates/a4_depan_orange.png
  print_templates/a4_belakang_royal_blue.png
  print_templates/a4_backup_green.png
  print_templates/a4_backup_magenta.png
  print_templates/a4_backup_yellow.png

Print dengan setting:
  - paper: A4 landscape
  - scale: 100% / actual size
  - jangan fit to page
  - matte paper/sticker lebih disarankan
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


MM_PER_INCH = 25.4
A4_W_MM = 297.0
A4_H_MM = 210.0

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "print_templates"

MARKERS = {
    "depan_orange": {
        "title": "DEPAN",
        "subtitle": "ORANGE #FF2A00",
        "rgb": (255, 42, 0),
        "filename": "a4_depan_orange.png",
    },
    "belakang_royal_blue": {
        "title": "BELAKANG",
        "subtitle": "ROYAL BLUE #0057FF",
        "rgb": (0, 87, 255),
        "filename": "a4_belakang_royal_blue.png",
    },
    "backup_green": {
        "title": "BACKUP",
        "subtitle": "GREEN #00C853",
        "rgb": (0, 200, 83),
        "filename": "a4_backup_green.png",
    },
    "backup_magenta": {
        "title": "BACKUP",
        "subtitle": "MAGENTA #FF00A8",
        "rgb": (255, 0, 168),
        "filename": "a4_backup_magenta.png",
    },
    "backup_yellow": {
        "title": "BACKUP",
        "subtitle": "YELLOW #FFD400",
        "rgb": (255, 212, 0),
        "filename": "a4_backup_yellow.png",
    },
}


def mm_to_px(mm: float, dpi: int) -> int:
    return int(round(mm / MM_PER_INCH * dpi))


def draw_a4_marker(
    marker: dict,
    dpi: int,
    panel_mm: float,
    circle_mm: float,
    output_path: Path,
) -> None:
    width_px = mm_to_px(A4_W_MM, dpi)
    height_px = mm_to_px(A4_H_MM, dpi)
    page = np.full((height_px, width_px, 3), 255, dtype=np.uint8)

    panel_px = mm_to_px(panel_mm, dpi)
    circle_r_px = mm_to_px(circle_mm, dpi) // 2
    border_px = max(4, mm_to_px(1.2, dpi))
    outline_px = max(8, mm_to_px(2.8, dpi))

    cx = width_px // 2
    cy = height_px // 2
    panel_x1 = cx - panel_px // 2
    panel_y1 = cy - panel_px // 2
    panel_x2 = panel_x1 + panel_px
    panel_y2 = panel_y1 + panel_px

    # Panel putih dengan border hitam agar YOLO lebih konsisten melihat area marker.
    cv2.rectangle(page, (panel_x1, panel_y1), (panel_x2, panel_y2), (0, 0, 0), border_px)

    rgb = marker["rgb"]
    bgr = (rgb[2], rgb[1], rgb[0])
    cv2.circle(page, (cx, cy), circle_r_px, bgr, -1, cv2.LINE_AA)
    cv2.circle(page, (cx, cy), circle_r_px, (0, 0, 0), outline_px, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), page)
    if not ok:
        raise RuntimeError(f"Gagal menulis file: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate marker A4 landscape siap print.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Folder output PNG.")
    parser.add_argument("--dpi", type=int, default=300, help="Resolusi output. Default 300 DPI.")
    parser.add_argument("--panel-mm", type=float, default=190.0, help="Ukuran panel putih marker dalam mm.")
    parser.add_argument("--circle-mm", type=float, default=150.0, help="Diameter lingkaran warna dalam mm.")
    parser.add_argument(
        "--marker",
        choices=["all", *MARKERS.keys()],
        default="all",
        help="Marker yang dibuat.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = MARKERS.items() if args.marker == "all" else [(args.marker, MARKERS[args.marker])]

    for _, marker in selected:
        out_path = args.out_dir / marker["filename"]
        draw_a4_marker(marker, args.dpi, args.panel_mm, args.circle_mm, out_path)
        print(f"[OK] {out_path}")


if __name__ == "__main__":
    main()
