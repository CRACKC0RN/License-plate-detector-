# Real-Time Car License Plate Detection & Recognition
**CMSC / IT Subject – Group Project**
**Due:** April 13, 2026 at 5:30 PM

---

## Group Members
1. BARRIED, JIMBOY H.
2. ALFERES, JEROKE V
3. ALIS, NINO H.

---

## Overview
This project detects and recognises car license plates from a video
(or live webcam feed) in real time using:

| Technology | Purpose |
|---|---|
| **OpenCV** | Image preprocessing, edge detection, morphology, contour analysis |
| **scikit-image** | Connected-component labelling for character segmentation |
| **TensorFlow** | Loading & running the pre-trained OCR model |
| **imutils** | Convenience helpers (resize, contour utilities) |

### Pipeline at a Glance
```
Video frame
    │
    ▼
Gaussian Blur + Grayscale
    │
    ▼
Sobel-X (vertical edges)
    │
    ▼
Otsu Thresholding
    │
    ▼
Closing Morphology  ──── reveals plate rectangle
    │
    ▼
Contour Extraction
    │
    ▼
Ratio & Area Validation ─── filters non-plate contours
    │
    ▼
clean_plate()  ──────────── refines plate region
    │
    ▼
segment_chars()  ────────── extracts each character
    │
    ▼
OCR (TensorFlow model)  ─── recognises plate number
    │
    ▼
Display / Print result
```

---

## File Structure
```
license_plate_detector/
├── main.py           ← entry point (run this)
├── plate_finder.py   ← PlateFinder class + segment_chars()
├── ocr.py            ← OCR class (TF inference)
├── requirements.txt  ← Python dependencies
├── model/
│   ├── binary_128_0.50_ver3.pb            ← frozen TF model
│   └── binary_128_0.50_labels_ver2.txt    ← label file
└── README.md
```

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place the model files
Download or copy the pre-trained model files into the `model/` folder:
- `binary_128_0.50_ver3.pb`
- `binary_128_0.50_labels_ver2.txt`

These files are available from the original project repository or your
course materials.

---

## Running the Program

### From a video file
```bash
python main.py --video test.MOV
```

### From a webcam
```bash
python main.py --camera 0
```

### Custom model paths
```bash
python main.py --video test.MOV \
               --model model/binary_128_0.50_ver3.pb \
               --labels model/binary_128_0.50_labels_ver2.txt
```

### Plate detection only (no OCR)
```bash
python main.py --video test.MOV --no-ocr
```

### All options
```
usage: main.py [-h] (--video PATH | --camera INDEX)
               [--model PATH] [--labels PATH]
               [--min-area MIN_AREA] [--max-area MAX_AREA]
               [--no-ocr]

optional arguments:
  --video PATH          Path to input video file
  --camera INDEX        Camera index (0 = default webcam)
  --model PATH          Path to frozen TF model (.pb)
  --labels PATH         Path to label text file
  --min-area MIN_AREA   Minimum plate area in px (default 4100)
  --max-area MAX_AREA   Maximum plate area in px (default 15000)
  --no-ocr              Skip OCR, only show plate regions
```

**Press Q to quit at any time.**

---

## How It Works (Detailed)

### `plate_finder.py` – PlateFinder

| Method | What it does |
|---|---|
| `preprocess()` | Blur → grayscale → Sobel-X → Otsu threshold → morphological close |
| `extract_contours()` | Find all external contours in preprocessed image |
| `find_possible_plates()` | Driver: preprocess → extract → validate → clean → segment |
| `check_plate()` | Validates a contour's aspect ratio and angle; calls `clean_plate` + `find_characters_on_plate` |
| `clean_plate()` | Re-runs contour analysis inside the ROI to get a tighter plate crop |
| `find_characters_on_plate()` | Calls `segment_chars()` |
| `validateRatio()` / `ratioCheck()` | Geometry guards: area range [4100, 15000], aspect ratio [3, 6], angle ≤ 15° |

### `segment_chars()` (module-level function)
1. Extract HSV Value channel.
2. Adaptive Gaussian threshold → bitwise NOT.
3. Connected-component labelling (scikit-image).
4. For each component: check aspect ratio, solidity, height ratio, width.
5. Draw convex hull of valid components onto a mask.
6. Find contours of mask → sort left-to-right → crop each character.

### `ocr.py` – OCR
- Loads a frozen TensorFlow `.pb` graph.
- `label_image_list()`: resizes each character to 128×128, normalises to
  [-0.5, 0.5], runs inference, appends top-1 label.

---

## Expected Output
```
[INFO] OCR model loaded successfully.
[INFO] Press 'Q' to quit.
[PLATE] 29A33185
[PLATE] 29A33185
...
```

Two windows appear:
- **Original Video** – raw frame with recognised plate text overlaid.
- **Detected Plate** – cropped plate region.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `[WARNING] Model file not found` | Copy `.pb` and `.txt` into `model/` folder |
| No plates detected | Adjust `--min-area` / `--max-area` for your video resolution |
| TensorFlow version errors | Use TF 2.x; the code uses `tf.compat.v1` for TF 1.x graph loading |

---

## References
- GeeksForGeeks – *Detect and Recognize Car License Plate from a video in real time*
- OpenCV documentation: https://docs.opencv.org
- scikit-image documentation: https://scikit-image.org
- TensorFlow documentation: https://www.tensorflow.org
