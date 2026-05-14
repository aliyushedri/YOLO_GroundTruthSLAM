"""
generate_aruco_a3_robot.py

Generate ArUco markers (A3 size) optimized for robot movement detection
with blurry top-down camera conditions.

Design choices for blur robustness:
- DICT_4X4_50: fewest bits (4x4 grid), largest cell size per marker area
- Large marker fills most of A3 page — more pixels per cell when viewed from distance
- Bold quiet zone (white border) prevents edge confusion under blur
- Multiple markers per sheet (IDs 0, 1, 2, 3) for redundancy and pose estimation

Install:
    pip install opencv-contrib-python numpy

Run:
    python generate_aruco_a3_robot.py

Output files:
    aruco_A3_ID0.png  — single large marker, ID 0
    aruco_A3_4up.png  — sheet with 4 markers (IDs 0-3), quarter A3 each
"""

import cv2
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# DICT_4X4_50: 4x4 bit grid → largest cells → most blur-tolerant
ARUCO_DICT = cv2.aruco.DICT_4X4_50

DPI = 300
A3_W_MM, A3_H_MM = 420, 297          # A3 landscape
MARGIN_MM = 10                        # white margin around marker

OUTPUT_DIR = Path(r"C:\Users\alyus\Documents\Pemrograman_Dri\AGV2_ACS\CalibrasiCameraFisheye")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def mm2px(mm: float, dpi: int = DPI) -> int:
    return int(round(mm / 25.4 * dpi))



# ---------------------------------------------------------------------------
# Single large marker — one per A3 sheet
# ---------------------------------------------------------------------------

def generate_single(marker_id: int = 0) -> np.ndarray:
    page_w = mm2px(A3_W_MM)
    page_h = mm2px(A3_H_MM)
    margin = mm2px(MARGIN_MM)

    # Marker fills page minus equal margin on all sides
    marker_side = min(page_w - 2 * margin, page_h - 2 * margin)
    # Snap down to multiple of 6 (4 data cells + 2 border cells) for crisp pixels
    cell_px = marker_side // 6
    marker_side = cell_px * 6

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    marker_img = np.zeros((marker_side, marker_side), dtype=np.uint8)
    cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_side, marker_img, borderBits=1)

    page = np.ones((page_h, page_w), dtype=np.uint8) * 255

    x0 = (page_w - marker_side) // 2
    y0 = (page_h - marker_side) // 2
    page[y0:y0 + marker_side, x0:x0 + marker_side] = marker_img

    return page


# ---------------------------------------------------------------------------
# 4-up sheet — 4 markers (IDs 0-3), 2x2 grid, quarter A3 each
# Better for attaching multiple markers to a robot body
# ---------------------------------------------------------------------------

def generate_4up(start_id: int = 0) -> np.ndarray:
    page_w = mm2px(A3_W_MM)
    page_h = mm2px(A3_H_MM)
    margin = mm2px(5)

    cell_w = page_w // 2
    cell_h = page_h // 2

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    page = np.ones((page_h, page_w), dtype=np.uint8) * 255

    for row in range(2):
        for col in range(2):
            mid = start_id + row * 2 + col
            x0 = col * cell_w + margin
            y0 = row * cell_h + margin
            marker_side = min(cell_w - 2 * margin, cell_h - 2 * margin)
            # Snap to 6-cell grid
            cell_px = marker_side // 6
            marker_side = cell_px * 6

            marker_img = np.zeros((marker_side, marker_side), dtype=np.uint8)
            cv2.aruco.generateImageMarker(aruco_dict, mid, marker_side, marker_img, borderBits=1)

            mx = x0 + (cell_w - 2 * margin - marker_side) // 2
            my = y0 + (cell_h - 2 * margin - marker_side) // 2
            page[my:my + marker_side, mx:mx + marker_side] = marker_img

    return page


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Single large marker, ID 0 ---
    img0 = generate_single(marker_id=0)
    out0 = OUTPUT_DIR / "aruco_A3_ID0_robot.png"
    cv2.imwrite(str(out0), img0)
    print(f"Saved: {out0}")

    # --- Single large marker, ID 1 (backup / second robot) ---
    img1 = generate_single(marker_id=1)
    out1 = OUTPUT_DIR / "aruco_A3_ID1_robot.png"
    cv2.imwrite(str(out1), img1)
    print(f"Saved: {out1}")

    # --- 4-up sheet (IDs 0-3) for multi-marker layout ---
    img4 = generate_4up(start_id=0)
    out4 = OUTPUT_DIR / "aruco_A3_4up_IDs0-3_robot.png"
    cv2.imwrite(str(out4), img4)
    print(f"Saved: {out4}")

    print()
    print("=" * 55)
    print("PRINT INSTRUCTIONS:")
    print("  Paper  : A3")
    print("  Scale  : 100% — actual size, NO fit-to-page")
    print("  DPI    : 300")
    print("  Orientation: landscape")
    print()
    print("DETECTION TIPS (blurry camera):")
    print("  dict   : DICT_4X4_50  (fewest bits = largest cells)")
    print("  detector param — adaptiveThreshWinSizeMin : 3")
    print("  detector param — adaptiveThreshWinSizeMax : 53")
    print("  detector param — adaptiveThreshWinSizeStep: 10")
    print("  detector param — minMarkerPerimeterRate   : 0.02")
    print("  detector param — polygonalApproxAccuracyRate: 0.08")
    print("  Pre-process frame: cv2.GaussianBlur + CLAHE")
    print("=" * 55)


if __name__ == "__main__":
    main()
