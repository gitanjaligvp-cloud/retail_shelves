# Product Detector — YOLOv8 Web App

A clean Flask web interface for your `best.pt` product detection model.

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Drop your model in the same folder as app.py
cp /path/to/best_pt.bin best.pt

# 3. Run
python app.py
```

Open **http://localhost:5000** in your browser.

## Usage

1. Drag & drop (or click to upload) any image
2. Adjust **Confidence** and **IoU** thresholds as needed
3. Hit **RUN DETECTION**
4. Annotated image + per-detection breakdown appears instantly

## Config

Override the model path via env var:

```bash
MODEL_PATH=/path/to/model.pt python app.py
```

## Model info

| Property | Value |
|---|---|
| Framework | Ultralytics YOLOv8 |
| Task | Object Detection |
| Classes | product (1 class) |
| Parameters | ~43.6 M |
| GFLOPs | 165.4 |
