import cv2
from ultralytics import YOLO
import argparse
import sys

def run_app(source=0, model_path="yolov8n.pt", conf=0.5):
    """
    Runs the live detection app.

    Args:
        source (str or int): Video source. '0' for webcam, or path to video file.
        model_path (str): Path to the trained YOLOv8 model.
        conf (float): Confidence threshold.
    """
    print(f"Loading model from {model_path}...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # Convert source to int if it looks like a number (for webcam index)
    try:
        source = int(source)
    except ValueError:
        pass

    print(f"Opening video source: {source}")
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        print("Please check your webcam connection or video file path.")
        sys.exit(1)

    print("Starting inference... Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("End of stream or error reading frame.")
            break

        # Run inference
        results = model(frame, conf=conf)

        # Visualize the results on the frame
        annotated_frame = results[0].plot()

        # Display the resulting frame
        cv2.imshow("Face Mask Detection", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Mask Detection Live App")
    parser.add_argument("--source", default="0", help="Video source (0 for webcam, or path to video file)")
    parser.add_argument("--model", default="best.pt", help="Path to trained model weights (e.g. runs/detect/train/weights/best.pt)")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")

    args = parser.parse_args()

    run_app(source=args.source, model_path=args.model, conf=args.conf)
