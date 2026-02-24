from ultralytics import YOLO
import argparse
import os

def train(epochs=50, batch_size=16, model_name="yolov8n.pt", data="data.yaml", device="cpu", patience=30, thread=1):
    # Load a model
    model = YOLO(model_name)  # load a pretrained model (recommended for training)

    # Train the model
    # Use GPU if available, else CPU
    results = model.train(data=data, epochs=epochs, imgsz=640, batch=batch_size, workers = thread, device=device, patience=patience)

    print("Training complete.")
    # The actual save dir is available in model.trainer.save_dir
    print(f"Model saved to {model.trainer.save_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Model name (e.g., yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--data", type=str, default="data.yaml", help="Path to data.yaml")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--patience", type=int, default=30, help="Early Stop")
    parser.add_argument("--thread", type=int, default=1, help="Number of green thread in loading data")

    args = parser.parse_args()

    train(epochs=args.epochs, batch_size=args.batch, model_name=args.model, data=args.data, device=args.device, patience=args.patience, thread=args.thread)
