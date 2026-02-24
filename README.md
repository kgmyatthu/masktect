# Face Mask Compliance Detection

Detects whether a person is wearing a mask, not wearing a mask, or wearing it incorrectly using YOLOv8.

## Learning Point: Detection vs Classification

This project uses **Object Detection** rather than **Image Classification**.
Learn more about the difference here: [docs/DETECTION_VS_CLASSIFICATION.md](docs/DETECTION_VS_CLASSIFICATION.md)

## Requirements

- Python 3.8+
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- OpenCV
- A webcam (for live detection)

## Installation

1.  Clone the repository.
2.  Install dependencies:

```bash
pip install -r requirements.txt
```

## Data Preparation

You need a dataset with 3 classes:
- `with_mask`
- `without_mask`
- `mask_weared_incorrect`

Recommended dataset: [Face Mask Detection (Kaggle)](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)

1.  Download the dataset from Kaggle.
2.  Run the preparation script to convert it to YOLO format:

```bash
python scripts/prepare_data.py --source /path/to/dataset
```
(Replace `/path/to/dataset` with the directory containing `images` and `annotations` folders).

**For Testing/Verification:**
You can generate a dummy dataset to test the pipeline:
```bash
python scripts/prepare_data.py --dummy
```

## Training

To train the model:

```bash
python train.py --epochs 50 --batch 16 --data data.yaml
```

- `--epochs`: Number of training epochs (default: 50).
- `--batch`: Batch size (default: 16).
- `--model`: Base model (default: `yolov8n.pt`).
- `--data`: Path to data configuration (default: `data.yaml`).

The trained model will be saved in `runs/detect/train/weights/best.pt`.

## Live Detection App

To run the live detection app using your webcam:

```bash
python detect_live.py --source 0 --model runs/detect/train/weights/best.pt
```

- `--source`: Video source. use `0` for webcam, or path to a video file (e.g., `test_video.mp4`).
- `--model`: Path to your trained model weights.
- `--conf`: Confidence threshold (default: 0.5).

## Directory Structure

- `data/`: Contains dataset (images and labels).
- `docs/`: Documentation.
- `scripts/`: Helper scripts (data preparation).
- `train.py`: Training script.
- `detect_live.py`: Live inference app.
- `requirements.txt`: Python dependencies.
