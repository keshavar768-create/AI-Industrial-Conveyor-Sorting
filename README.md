# AI-Based Industrial Conveyor Belt Sorting System

A Python computer-vision prototype for detecting objects on a conveyor-belt image or video, tracking unique objects, estimating production counts, and suggesting sorting bins.

## Features

- YOLO object detection on uploaded images.
- Video object tracking and unique track counting.
- Configurable class-to-bin routing rules.
- Annotated video preview.
- CSV export of detections and production summaries.
- Streamlit web dashboard.

## Important limitations

The default `yolov8n.pt` model is pretrained on the COCO dataset. It detects common everyday object classes; it is **not** an industrial defect detector and may not recognize your specific products.

For product-specific sorting or defect detection, train a custom YOLO model with labelled images and load the resulting weights in the sidebar. A route labelled `REVIEW` means no sorting rule has been configured for that class.

This repository is a software demonstration. It does not operate physical conveyor hardware. Real industrial equipment requires a PLC/microcontroller integration, sensors, encoder feedback, emergency stop, guarding, interlocks and qualified safety review.

## Project architecture

```text
Image/video input
      |
      v
OpenCV + YOLO detection
      |
      +----> Class labels and confidence
      |
      +----> Video tracking / unique counts
      |
      v
Configurable sorting-route rules
      |
      v
Streamlit dashboard + CSV reports
```

## Requirements

- Python 3.10 or 3.11 recommended
- pip
- Internet connection for the first model download

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/AI-Industrial-Conveyor-Sorting.git
cd AI-Industrial-Conveyor-Sorting
```

### 2. Create and activate a virtual environment

Windows:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the dashboard

```bash
streamlit run app.py
```

The app opens in your browser. Upload a JPG/PNG image or MP4/AVI/MOV video.

## Configure sorting bins

Edit `SORTING_RULES` in `src/classifier.py`:

```python
SORTING_RULES = {
    "bottle": "BIN_1",
    "cup": "BIN_2",
    "cell phone": "BIN_3",
}
```

These are demonstration routing labels only. They do not trigger a physical gate.

## Use custom industrial weights

1. Collect images of the products and defect types relevant to your application.
2. Label bounding boxes using an annotation tool.
3. Train a YOLO model using the Ultralytics training workflow.
4. Save the trained weights as `models/best.pt`.
5. Enter `models/best.pt` in the sidebar.

Example training command after preparing a valid YOLO dataset configuration:

```bash
yolo detect train data=path/to/data.yaml model=yolov8n.pt epochs=50 imgsz=640
```

The resulting weights are typically saved under `runs/detect/train/weights/best.pt`.

## Repository structure

```text
AI-Industrial-Conveyor-Sorting/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── detector.py
│   ├── counter.py
│   └── classifier.py
├── models/README.md
├── data/README.md
└── output/README.md
```

## Future improvements

- Add product-specific object detection and defect classification.
- Connect a photoelectric sensor and rotary encoder.
- Add PLC/ESP32 communication through a documented interface.
- Add production-rate charts and shift-wise reports.
- Add database-backed audit history and user authentication.

## Disclaimer

Educational prototype only. Do not connect software outputs directly to industrial machinery or safety-critical actuators without appropriate hardware safeguards and professional engineering validation.
