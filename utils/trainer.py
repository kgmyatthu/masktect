from ultralytics import YOLO
import os

def train_model(data_yaml_path, epochs=10, imgsz=640, batch=16, model_size="n", project="runs/detect", name="train"):
    """
    Trains a YOLOv8 model.

    Args:
        data_yaml_path (str): Path to the data.yaml file.
        epochs (int): Number of training epochs.
        imgsz (int): Image size.
        batch (int): Batch size.
        model_size (str): Model size code ('n', 's', 'm', 'l', 'x').
        project (str): Directory to save training results.
        name (str): Name of the training run.

    Returns:
        str: Path to the best model weights, or None if failed.
    """
    try:
        model_name = f"yolov8{model_size}.pt"
        model = YOLO(model_name)

        # Train the model
        results = model.train(
            data=data_yaml_path,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            project=project,
            name=name,
            exist_ok=True # Overwrite existing run if same name
        )

        # The best model is saved in project/name/weights/best.pt
        best_model_path = os.path.join(project, name, "weights", "best.pt")
        if os.path.exists(best_model_path):
            return best_model_path
        else:
            return None

    except Exception as e:
        print(f"Error during training: {e}")
        return None
