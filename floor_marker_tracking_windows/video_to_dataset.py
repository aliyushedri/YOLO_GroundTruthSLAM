"""
video_to_dataset.py

Ekstrak frame dari video untuk membuat dataset gambar pelatihan YOLO.

Fitur:
  - Ekstrak tiap N frame (--stride) atau berdasarkan selisih visual (--motion-threshold)
  - Preview interaktif: tekan SPACE untuk simpan manual, s untuk skip, q untuk keluar
  - Mode auto: ekstrak otomatis tanpa interaksi
  - Bisa proses satu video atau seluruh folder

Folder output:
    yolo_dataset/images/   ← gambar hasil ekstraksi

Jalankan dari folder floor_marker_tracking_windows:
    # Satu video, stride otomatis
    python video_to_dataset.py --video outputs/recordings/record_20260504_120000.mp4

    # Seluruh folder video, ambil tiap 10 frame
    python video_to_dataset.py --video-dir outputs/recordings --stride 10

    # Mode interaktif: review tiap frame sebelum disimpan
    python video_to_dataset.py --video outputs/recordings/record_xxx.mp4 --interactive

    # Hanya frame yang ada gerakan signifikan
    python video_to_dataset.py --video-dir outputs/recordings --motion-threshold 0.015
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


# ── Default paths ─────────────────────────────────────────────────────────────
DEFAULT_VIDEO_DIR = Path(__file__).resolve().parent / "outputs" / "recordings"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "yolo_dataset" / "images"


# ── Motion detection ──────────────────────────────────────────────────────────
def frame_diff_ratio(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Hitung rasio pixel yang berubah antara dua frame (0.0–1.0)."""
    diff = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(diff, 25, 1, cv2.THRESH_BINARY)
    return float(thresh.sum()) / float(thresh.size)


# ── Overlay ───────────────────────────────────────────────────────────────────
def draw_info(frame, lines: list[str]):
    for i, text in enumerate(lines):
        y = 30 + i * 28
        cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 80), 2, cv2.LINE_AA)


# ── Core extraction ───────────────────────────────────────────────────────────
def extract_from_video(
    video_path: Path,
    output_dir: Path,
    stride: int,
    motion_threshold: float,
    interactive: bool,
    max_frames: int,
    prefix: str,
    start_index: int,
) -> int:
    """
    Ekstrak frame dari satu video.
    Returns jumlah frame yang disimpan.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[SKIP] Tidak bisa membuka: {video_path.name}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    duration_s = total_frames / fps
    print(f"\n[VIDEO] {video_path.name}")
    print(f"        {total_frames} frames | {fps:.1f} FPS | {duration_s:.1f} detik")

    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    frame_idx = 0
    prev_gray = None
    window_open = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Filter stride
        if frame_idx % stride != 0:
            frame_idx += 1
            continue

        # Filter motion
        if motion_threshold > 0:
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                diff = frame_diff_ratio(prev_gray, curr_gray)
                if diff < motion_threshold:
                    frame_idx += 1
                    prev_gray = curr_gray
                    continue
            prev_gray = curr_gray

        # Mode interaktif
        if interactive:
            if not window_open:
                cv2.namedWindow("video_to_dataset | SPACE=simpan  s=skip  q=selesai", cv2.WINDOW_NORMAL)
                window_open = True

            display = frame.copy()
            progress = frame_idx / max(total_frames, 1) * 100
            draw_info(display, [
                f"{video_path.name}  frame {frame_idx}/{total_frames}  ({progress:.1f}%)",
                f"Tersimpan: {saved}  |  SPACE=simpan  s=skip  q=selesai video ini",
            ])
            cv2.imshow("video_to_dataset | SPACE=simpan  s=skip  q=selesai", display)

            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                print(f"  [SKIP] Video dihentikan oleh user pada frame {frame_idx}.")
                break
            elif key == ord("s"):
                frame_idx += 1
                continue
            # SPACE atau Enter → simpan
            elif key not in (ord(" "), 13):
                frame_idx += 1
                continue

        # Simpan frame
        out_name = f"{prefix}_{start_index + saved:06d}.png"
        out_path = output_dir / out_name
        cv2.imwrite(str(out_path), frame)
        saved += 1

        if saved % 20 == 0:
            print(f"  [{saved} frames disimpan] frame_idx={frame_idx}")

        if max_frames > 0 and saved >= max_frames:
            print(f"  [INFO] Batas max-frames ({max_frames}) tercapai.")
            break

        frame_idx += 1

    cap.release()
    if window_open:
        cv2.destroyAllWindows()

    print(f"  [OK] {saved} frame disimpan dari {video_path.name}")
    return saved


# ── Argparse ──────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Ekstrak frame video menjadi dataset gambar untuk labeling YOLO."
    )

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="Path ke satu file video.")
    src.add_argument("--video-dir", type=Path, default=None,
                     help="Folder berisi video (.mp4/.avi/.mov). Semua video akan diproses.")

    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"Folder output gambar (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--stride", type=int, default=5,
                        help="Ambil tiap N frame (default: 5). Stride 1 = semua frame.")
    parser.add_argument("--motion-threshold", type=float, default=0.0,
                        help="Minimum rasio pixel berubah untuk disimpan (0.0=nonaktif, contoh: 0.015).")
    parser.add_argument("--interactive", action="store_true",
                        help="Mode review: tekan SPACE untuk simpan, s untuk skip.")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Batas maksimum frame per video (0=tidak ada batas).")
    parser.add_argument("--prefix", type=str, default="frame",
                        help="Prefix nama file output (default: 'frame').")
    parser.add_argument("--extensions", type=str, default="mp4,avi,mov,mkv",
                        help="Ekstensi video yang diproses saat --video-dir (default: mp4,avi,mov,mkv).")
    return parser.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Kumpulkan daftar video
    if args.video:
        if not args.video.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {args.video}")
        videos = [args.video]
    else:
        exts = [f".{e.strip().lower()}" for e in args.extensions.split(",")]
        videos = sorted(
            p for p in args.video_dir.iterdir()
            if p.suffix.lower() in exts
        )
        if not videos:
            raise FileNotFoundError(
                f"Tidak ada file video ({args.extensions}) di: {args.video_dir}"
            )

    print("=" * 60)
    print(f"  Video      : {len(videos)} file")
    print(f"  Output     : {args.output_dir.resolve()}")
    print(f"  Stride     : tiap {args.stride} frame")
    if args.motion_threshold > 0:
        print(f"  Motion thr : {args.motion_threshold:.4f}")
    print(f"  Mode       : {'interaktif' if args.interactive else 'otomatis'}")
    print("=" * 60)

    total_saved = 0
    for video_path in videos:
        n = extract_from_video(
            video_path=video_path,
            output_dir=args.output_dir,
            stride=args.stride,
            motion_threshold=args.motion_threshold,
            interactive=args.interactive,
            max_frames=args.max_frames,
            prefix=args.prefix,
            start_index=total_saved,
        )
        total_saved += n

    print("\n" + "=" * 60)
    print(f"  SELESAI: {total_saved} gambar tersimpan di:")
    print(f"  {args.output_dir.resolve()}")
    print("=" * 60)
    print("\nLangkah berikutnya:")
    print("  1. Buka folder tersebut di labeling tool (misalnya Roboflow atau labelImg)")
    print("  2. Label class: marker_red, marker_blue")
    print("  3. Export format YOLO → gunakan untuk training YOLOv8")


if __name__ == "__main__":
    main()
