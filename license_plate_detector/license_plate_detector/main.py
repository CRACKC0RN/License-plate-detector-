"""
main.py
-------
Entry point for the Real-Time Car License Plate Detection system.

Usage
-----
    python main.py --video test.MOV
    python main.py --video test.MOV --model model/binary_128_0.50_ver3.pb \
                   --labels model/binary_128_0.50_labels_ver2.txt
    python main.py --camera 0          # use webcam

Controls
--------
    Q  – quit
"""

import argparse
import os
import sys

import cv2

from plate_finder import PlateFinder
from ocr import OCR


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description="Real-Time Car License Plate Detection & Recognition")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--video",  metavar="PATH",
                       help="Path to input video file (e.g. test.MOV)")
    group.add_argument("--camera", metavar="INDEX", type=int,
                       help="Camera index for live feed (0 = default webcam)")

    p.add_argument("--model",  default="model/binary_128_0.50_ver3.pb",
                   metavar="PATH", help="Path to frozen TF model (.pb)")
    p.add_argument("--labels", default="model/binary_128_0.50_labels_ver2.txt",
                   metavar="PATH", help="Path to label file (.txt)")
    p.add_argument("--min-area", type=int, default=4100,
                   help="Minimum plate area in pixels (default 4100)")
    p.add_argument("--max-area", type=int, default=15000,
                   help="Maximum plate area in pixels (default 15000)")
    p.add_argument("--no-ocr", action="store_true",
                   help="Skip OCR – only show detected plate regions")
    return p


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def draw_overlay(frame, plate_text, coords):
    """Draw the recognised plate text above the detected region."""
    if coords is None:
        return
    x, y = coords
    cv2.putText(frame,
                plate_text,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args):
    # --- initialise plate finder ---
    finder = PlateFinder(minPlateArea=args.min_area,
                         maxPlateArea=args.max_area)

    # --- initialise OCR (optional) ---
    ocr = None
    if not args.no_ocr:
        if not os.path.isfile(args.model):
            print(f"[WARNING] Model file not found: {args.model}")
            print("[WARNING] Running without OCR (plate regions only).")
        elif not os.path.isfile(args.labels):
            print(f"[WARNING] Label file not found: {args.labels}")
            print("[WARNING] Running without OCR (plate regions only).")
        else:
            ocr = OCR(modelFile=args.model, labelFile=args.labels)
            print("[INFO] OCR model loaded successfully.")

    # --- open video source ---
    source = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        sys.exit(1)

    print("[INFO] Press 'Q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Show the raw frame
        cv2.imshow("Original Video", frame)

        # --- plate detection ---
        possible_plates = finder.find_possible_plates(frame)

        if possible_plates is not None:
            for i, plate_img in enumerate(possible_plates):
                chars     = finder.char_on_plate[i]
                coords    = finder.corresponding_area[i]

                if ocr is not None and chars:
                    plate_text, _ = ocr.label_image_list(
                        chars, image_size_output=128)
                    print(f"[PLATE] {plate_text}")
                    draw_overlay(frame, plate_text, coords)
                else:
                    plate_text = "Plate detected"

                cv2.imshow("Detected Plate", plate_img)

        # Refresh frame with overlay text
        cv2.imshow("Original Video", frame)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()
    run(args)
