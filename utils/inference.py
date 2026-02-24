from ultralytics import YOLO
import cv2
import math

def run_live_inference(model_path, conf_threshold=0.5):
    """
    Runs live inference on webcam feed.

    Args:
        model_path (str): Path to the trained model (.pt file).
        conf_threshold (float): Confidence threshold for detections.
    """
    try:
        model = YOLO(model_path)
        class_names = model.names

        # Define colors for classes (BGR)
        # Try to map based on class names, otherwise default
        colors = {}
        for class_id, class_name in class_names.items():
            name_lower = class_name.lower()
            if "no" in name_lower and "mask" in name_lower:
                colors[class_id] = (0, 0, 255) # Red
            elif "incorrect" in name_lower or "improper" in name_lower:
                colors[class_id] = (0, 165, 255) # Orange
            elif "mask" in name_lower:
                colors[class_id] = (0, 255, 0) # Green
            else:
                colors[class_id] = (255, 255, 255) # White default

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        cv2.namedWindow("Face Mask Detection", cv2.WINDOW_NORMAL)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture image.")
                break

            results = model(frame, stream=True, conf=conf_threshold)

            for r in results:
                boxes = r.boxes
                for box in boxes:
                    # Bounding Box
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Class Name
                    cls = int(box.cls[0])
                    class_name = class_names[cls]
                    color = colors.get(cls, (255, 255, 255))

                    # Confidence
                    conf = math.ceil((box.conf[0] * 100)) / 100

                    # Draw Box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                    # Label
                    label = f'{class_name} {conf}'
                    t_size = cv2.getTextSize(label, 0, fontScale=1, thickness=2)[0]

                    # Ensure label is not off-screen
                    if y1 - t_size[1] - 3 >= 0:
                        # Draw label above the box
                        c2 = x1 + t_size[0], y1 - t_size[1] - 3
                        cv2.rectangle(frame, (x1, y1), c2, color, -1, cv2.LINE_AA)
                        cv2.putText(frame, label, (x1, y1 - 2), 0, 1, [255, 255, 255], thickness=2, lineType=cv2.LINE_AA)
                    else:
                        # Draw label inside the box (at the top)
                        c2 = x1 + t_size[0], y1 + t_size[1] + 3
                        cv2.rectangle(frame, (x1, y1), c2, color, -1, cv2.LINE_AA)
                        cv2.putText(frame, label, (x1, y1 + t_size[1] + 2), 0, 1, [255, 255, 255], thickness=2, lineType=cv2.LINE_AA)

            cv2.imshow('Face Mask Detection', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"Error during inference: {e}")

if __name__ == "__main__":
    # Test with default model if run directly
    # Note: 'yolov8n.pt' is generic object detection, won't have mask classes,
    # but good for testing if the camera opens.
    run_live_inference("yolov8n.pt")
