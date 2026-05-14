"""
generate_charuco_a3.py

Generate ChArUco calibration board for fisheye camera calibration.

Recommended for low-resolution fisheye top-down robot tracking:
- Paper size: A3 landscape
- Board: 7 x 10 squares
- squareLength: 40 mm
- markerLength: 30 mm

Install:
    pip install opencv-contrib-python numpy

Run:
    python generate_charuco_a3.py

Output:
    charuco_A3_7x10_40mm_30mm.png
"""

import cv2
import numpy as np
from pathlib import Path


# =========================
# Board configuration
# =========================
SQUARES_X = 7          # number of chessboard squares in X direction
SQUARES_Y = 10         # number of chessboard squares in Y direction
SQUARE_LENGTH_MM = 40  # size of each square
MARKER_LENGTH_MM = 30  # size of ArUco marker inside each square

# A3 at 300 DPI
DPI = 300
A3_WIDTH_MM = 420
A3_HEIGHT_MM = 297

OUTPUT_FILE = r"C:\Users\alyus\Documents\Pemrograman_Dri\AGV2_ACS\dri_wsv2\CalibrasiCameraFisheye\charuco_A3_7x10_40mm_30mm.png"


def mm_to_px(mm: float, dpi: int = DPI) -> int:
    return int(round(mm / 25.4 * dpi))


def main():
    # Use a common ArUco dictionary
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)

    square_px = mm_to_px(SQUARE_LENGTH_MM)
    marker_px = mm_to_px(MARKER_LENGTH_MM)

    board_w_px = SQUARES_X * square_px
    board_h_px = SQUARES_Y * square_px

    page_w_px = mm_to_px(A3_WIDTH_MM)
    page_h_px = mm_to_px(A3_HEIGHT_MM)

    # A3 landscape: 420 x 297 mm
    # Board 7 x 10 squares with 40 mm square = 280 x 400 mm.
    # Rotate board so it fits nicely on A3 landscape: 400 x 280 mm.
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        square_px,
        marker_px,
        aruco_dict
    )

    board_img = board.generateImage((board_w_px, board_h_px), marginSize=0, borderBits=1)

    # Rotate board to fit A3 landscape
    board_img = cv2.rotate(board_img, cv2.ROTATE_90_CLOCKWISE)
    board_h_px, board_w_px = board_img.shape[:2]

    page = np.ones((page_h_px, page_w_px), dtype=np.uint8) * 255

    x0 = (page_w_px - board_w_px) // 2
    y0 = (page_h_px - board_h_px) // 2

    page[y0:y0 + board_h_px, x0:x0 + board_w_px] = board_img

    # Add thin black border around board area
    cv2.rectangle(
        page,
        (x0, y0),
        (x0 + board_w_px - 1, y0 + board_h_px - 1),
        0,
        thickness=3
    )

    out_path = Path(OUTPUT_FILE)
    cv2.imwrite(str(out_path), page)

    print(f"Saved: {out_path.resolve()}")
    print("Print setting:")
    print("- Paper: A3 landscape")
    print("- Scale: 100%, actual size, no fit-to-page")
    print("- Board: 7 x 10 squares")
    print("- squareLength: 40 mm")
    print("- markerLength: 30 mm")


if __name__ == "__main__":
    main()
