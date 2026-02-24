# Face Mask Compliance Detection

A complete application for training and deploying a Face Mask Detection system using YOLOv8, Streamlit, and OpenCV.

## Features

- **Detection Classes:** Mask, No mask, Incorrect mask.
- **Dataset Management:** Easily download datasets from Roboflow Universe using an API key.
- **Training Interface:** Configure and train YOLOv8 models directly from the UI.
- **Live Inference:** High-performance real-time webcam detection using OpenCV.
- **Learning Point:** Understand the difference between Object Detection and Classification.

## Installation

1.  Clone this repository.
2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  Run the Streamlit application:
    ```bash
    streamlit run app.py
    ```

2.  **Dataset Tab:**
    -   Enter your Roboflow API Key.
    -   Specify the Workspace and Project (defaults provided).
    -   Click "Download Dataset".

3.  **Train Tab:**
    -   Select the YOLOv8 model size (Nano, Small, Medium, etc.).
    -   Set the number of epochs and image size.
    -   Click "Start Training".
    -   Monitor progress in the terminal/console.

4.  **Inference Tab:**
    -   Select the trained model path (usually `runs/detect/train/weights/best.pt`).
    -   Click "Launch Live Feed".
    -   A new window will open showing the webcam feed with detections.
    -   Press 'q' to quit the live feed.

## Dependencies

-   `ultralytics`: For YOLOv8 training and inference.
-   `streamlit`: For the management dashboard.
-   `opencv-python`: For live video processing.
-   `roboflow`: For dataset downloading.
-   `numpy`, `pandas`, `Pillow`: Data manipulation and image processing.
