"""
auto_charuco_fisheye_calibration.py

Live video auto-capture + fisheye calibration using ChArUco board.

Recommended board:
- ChArUco 7 x 10 squares
- squareLength = 40 mm
- markerLength = 30 mm
- A3 landscape, print 100% actual size

Install:
    pip install opencv-contrib-python numpy

Run:
    python auto_charuco_fisheye_calibration.py

Controls:
    q        : quit
    s/space  : save current valid frame manually
    c        : calibrate now
    r        : reset collected frames

Outputs:
    calibration_output/fisheye_charuco_calibration.npz
    calibration_output/fisheye_charuco_calibration.yml
    calibration_output/captured/*.png
"""

import time
from pathlib import Path

import cv2
import numpy as np


# =========================
# USER SETTINGS
# =========================
CAMERA_ID = None   # None = auto-detect external camera; set int to force specific index

SQUARES_X = 7
SQUARES_Y = 10
SQUARE_LENGTH_M = 0.039   # 40 mm
MARKER_LENGTH_M = 0.029   # 30 mm

ARUCO_DICT_ID = cv2.aruco.DICT_5X5_100

MIN_CHARUCO_CORNERS = 25
MIN_VALID_FRAMES = 90

BLUR_THRESHOLD = 80.0        # Laplacian variance; lower = blurrier, raise if too strict
OUTLIER_STD_FACTOR = 1.5    # remove frames with per-frame RMS > mean + factor*std

AUTO_CAPTURE = True
AUTO_CAPTURE_INTERVAL = 1  # seconds

OUTPUT_DIR = Path(r"C:\Users\alyus\Documents\Pemrograman_Dri\AGV2_ACS\dri_wsv2\CalibrasiCameraFisheye\calibration_output")
CAPTURE_DIR = OUTPUT_DIR / "captured"


def find_external_camera(max_index: int = 5) -> int:
    """Try camera indices starting from 1 (skip built-in at 0).
    Falls back to 0 if no external camera found."""
    for idx in range(1, max_index + 1):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                print(f"External camera found at index {idx}")
                return idx
    print("No external camera found, using built-in camera (index 0).")
    return 0


def create_charuco_board():
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)

    # OpenCV newer API
    try:
        board = cv2.aruco.CharucoBoard(
            (SQUARES_X, SQUARES_Y),
            SQUARE_LENGTH_M,
            MARKER_LENGTH_M,
            aruco_dict
        )
    except Exception:
        # OpenCV older API
        board = cv2.aruco.CharucoBoard_create(
            SQUARES_X,
            SQUARES_Y,
            SQUARE_LENGTH_M,
            MARKER_LENGTH_M,
            aruco_dict
        )

    return board, aruco_dict


def get_board_chessboard_corners(board):
    if hasattr(board, "getChessboardCorners"):
        return board.getChessboardCorners()
    if hasattr(board, "chessboardCorners"):
        return board.chessboardCorners
    raise RuntimeError("Cannot access ChArUco board chessboard corners.")


def detect_charuco(gray, board, aruco_dict):
    if hasattr(cv2.aruco, "CharucoDetector"):
        detector = cv2.aruco.CharucoDetector(board)
        ch_corners, ch_ids, marker_corners, marker_ids = detector.detectBoard(gray)

        if ch_corners is None or ch_ids is None:
            return False, None, None, marker_corners, marker_ids

        if len(ch_ids) < MIN_CHARUCO_CORNERS:
            return False, ch_corners, ch_ids, marker_corners, marker_ids

        return True, ch_corners, ch_ids, marker_corners, marker_ids

    try:
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, rejected = detector.detectMarkers(gray)
    except Exception:
        params = cv2.aruco.DetectorParameters_create()
        corners, ids, rejected = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

    if ids is None or len(ids) == 0:
        return False, None, None, corners, ids

    try:
        cv2.aruco.refineDetectedMarkers(gray, board, corners, ids, rejected)
    except Exception:
        pass

    if not hasattr(cv2.aruco, "interpolateCornersCharuco"):
        raise RuntimeError(
            "This OpenCV build does not provide ChArUco interpolation. "
            "Install opencv-contrib-python or use OpenCV with cv2.aruco.CharucoDetector."
        )

    ret, ch_corners, ch_ids = cv2.aruco.interpolateCornersCharuco(
        markerCorners=corners,
        markerIds=ids,
        image=gray,
        board=board
    )

    if ch_corners is None or ch_ids is None:
        return False, None, None, corners, ids

    if len(ch_ids) < MIN_CHARUCO_CORNERS:
        return False, ch_corners, ch_ids, corners, ids

    return True, ch_corners, ch_ids, corners, ids


def is_blurry(gray: np.ndarray) -> bool:
    """Return True if frame is too blurry to use."""
    return cv2.Laplacian(gray, cv2.CV_64F).var() < BLUR_THRESHOLD


def add_frame(objpoints, imgpoints, frame, ch_corners, ch_ids, board, index):
    all_obj_corners = get_board_chessboard_corners(board)

    ids = ch_ids.flatten().astype(int)
    obj = all_obj_corners[ids].astype(np.float32).reshape(1, -1, 3)
    img = ch_corners.astype(np.float32).reshape(1, -1, 2)

    objpoints.append(obj)
    imgpoints.append(img)

    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(CAPTURE_DIR / f"frame_{index:03d}.png"), frame)

    return len(ids)


def calibrate_fisheye(objpoints, imgpoints, image_size):
    K = np.zeros((3, 3), dtype=np.float64)
    D = np.zeros((4, 1), dtype=np.float64)

    rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(len(objpoints))]
    tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(len(objpoints))]

    flags = (
        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
        + cv2.fisheye.CALIB_CHECK_COND
        + cv2.fisheye.CALIB_FIX_SKEW
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        200,
        1e-7
    )

    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        objpoints,
        imgpoints,
        image_size,
        K,
        D,
        rvecs,
        tvecs,
        flags,
        criteria
    )

    return rms, K, D, rvecs, tvecs


def per_frame_rms(objpoints, imgpoints, K, D, rvecs, tvecs):
    """Compute reprojection RMS per frame."""
    errors = []
    for i, (obj, img, rvec, tvec) in enumerate(zip(objpoints, imgpoints, rvecs, tvecs)):
        projected, _ = cv2.fisheye.projectPoints(obj, rvec, tvec, K, D)
        projected = projected.reshape(-1, 1, 2)
        img_pts = img.reshape(-1, 1, 2)
        err = np.sqrt(np.mean((projected - img_pts) ** 2))
        errors.append(err)
    return np.array(errors)


def filter_outliers_and_recalibrate(objpoints, imgpoints, image_size, K, D, rvecs, tvecs):
    """Remove frames with reprojection error > mean + OUTLIER_STD_FACTOR*std, then recalibrate."""
    errors = per_frame_rms(objpoints, imgpoints, K, D, rvecs, tvecs)
    threshold = errors.mean() + OUTLIER_STD_FACTOR * errors.std()
    kept = [i for i, e in enumerate(errors) if e <= threshold]
    removed = len(errors) - len(kept)

    if removed == 0:
        return None, objpoints, imgpoints  # nothing to remove

    print(f"Outlier filter: removing {removed} frame(s) (threshold={threshold:.4f})")
    obj_f = [objpoints[i] for i in kept]
    img_f = [imgpoints[i] for i in kept]

    rms2, K2, D2, rv2, tv2 = calibrate_fisheye(obj_f, img_f, image_size)
    print(f"RMS after filter: {rms2:.6f} (was {errors.mean():.6f} avg per-frame)")
    return rms2, obj_f, img_f


def save_calibration(rms, K, D, image_size):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    npz_path = OUTPUT_DIR / "fisheye_charuco_calibration.npz"
    yml_path = OUTPUT_DIR / "fisheye_charuco_calibration.yml"

    np.savez(
        npz_path,
        rms=rms,
        K=K,
        D=D,
        DIM=np.array(image_size),
        squares_x=SQUARES_X,
        squares_y=SQUARES_Y,
        square_length_m=SQUARE_LENGTH_M,
        marker_length_m=MARKER_LENGTH_M
    )

    fs = cv2.FileStorage(str(yml_path), cv2.FILE_STORAGE_WRITE)
    fs.write("rms", float(rms))
    fs.write("K", K)
    fs.write("D", D)
    fs.write("image_width", int(image_size[0]))
    fs.write("image_height", int(image_size[1]))
    fs.write("squares_x", int(SQUARES_X))
    fs.write("squares_y", int(SQUARES_Y))
    fs.write("square_length_m", float(SQUARE_LENGTH_M))
    fs.write("marker_length_m", float(MARKER_LENGTH_M))
    fs.release()

    print("\n=== CALIBRATION SAVED ===")
    print(f"NPZ : {npz_path.resolve()}")
    print(f"YML : {yml_path.resolve()}")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

    board, aruco_dict = create_charuco_board()

    cam_id = CAMERA_ID if CAMERA_ID is not None else find_external_camera()
    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera ID {cam_id}")

    objpoints = []
    imgpoints = []
    last_capture_time = 0
    frame_index = 0
    image_size = None

    print("Live ChArUco fisheye calibration")
    print("Move board: center, left, right, top, bottom, all corners, near, far, tilted.")
    print("Press q=quit, s/space=save valid frame, c=calibrate, r=reset.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read camera frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        image_size = gray.shape[::-1]

        valid, ch_corners, ch_ids, marker_corners, marker_ids = detect_charuco(
            gray, board, aruco_dict
        )

        display = frame.copy()

        if marker_ids is not None and len(marker_ids) > 0:
            cv2.aruco.drawDetectedMarkers(display, marker_corners, marker_ids)

        if ch_corners is not None and ch_ids is not None:
            try:
                cv2.aruco.drawDetectedCornersCharuco(display, ch_corners, ch_ids)
            except Exception:
                pass

        now = time.time()

        if AUTO_CAPTURE and valid and (now - last_capture_time > AUTO_CAPTURE_INTERVAL):
            gray_cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if is_blurry(gray_cur):
                cv2.putText(display, "BLUR - skip", (20, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            else:
                n = add_frame(objpoints, imgpoints, frame, ch_corners, ch_ids, board, frame_index)
                frame_index += 1
                last_capture_time = now
                print(f"Auto saved frame {len(objpoints):03d} | corners: {n}")

        status_color = (0, 255, 0) if valid else (0, 0, 255)
        status_text = "VALID" if valid else "NO/LOW DETECTION"

        cv2.putText(display, f"Status: {status_text}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.putText(display, f"Saved: {len(objpoints)}/{MIN_VALID_FRAMES}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, "q quit | s save | c calibrate | r reset", (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        cv2.imshow("Auto ChArUco Fisheye Calibration", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r"):
            objpoints.clear()
            imgpoints.clear()
            frame_index = 0
            print("Reset collected frames.")

        if key == ord("s") or key == 32:
            if valid:
                gray_cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if is_blurry(gray_cur):
                    print("Cannot save: frame is too blurry.")
                else:
                    n = add_frame(objpoints, imgpoints, frame, ch_corners, ch_ids, board, frame_index)
                    frame_index += 1
                    print(f"Manual saved frame {len(objpoints):03d} | corners: {n}")
            else:
                print("Cannot save: ChArUco detection not valid.")

        if key == ord("c") or len(objpoints) >= MIN_VALID_FRAMES:
            if len(objpoints) < 10:
                print("Need at least 10 valid frames before calibration.")
                continue

            print("\nCalibrating fisheye camera...")
            try:
                rms, K, D, rvecs, tvecs = calibrate_fisheye(objpoints, imgpoints, image_size)

                # Iterative outlier removal
                for _ in range(3):
                    result = filter_outliers_and_recalibrate(
                        objpoints, imgpoints, image_size, K, D, rvecs, tvecs
                    )
                    new_rms, obj_f, img_f = result
                    if new_rms is None:
                        break
                    rms, K, D, rvecs, tvecs = calibrate_fisheye(obj_f, img_f, image_size)
                    objpoints, imgpoints = obj_f, img_f

                print("\n=== RESULT ===")
                print("RMS:", rms)
                print("K:\n", K)
                print("D:\n", D)
                print(f"Frames used: {len(objpoints)}")

                save_calibration(rms, K, D, image_size)
                break

            except cv2.error as e:
                print("\nCalibration failed.")
                print("Tip: collect more varied frames and avoid blurry/partial board.")
                print(e)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
