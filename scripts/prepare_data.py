import os
import random
import shutil
import xml.etree.ElementTree as ET
from glob import glob
from pathlib import Path
from PIL import Image, ImageDraw

# Define classes
CLASSES = ['with_mask', 'without_mask', 'mask_weared_incorrect']
CLASS_MAP = {c: i for i, c in enumerate(CLASSES)}

DATA_DIR = Path('data')
IMAGES_DIR = DATA_DIR / 'images'
LABELS_DIR = DATA_DIR / 'labels'

def create_dirs():
    for split in ['train', 'val', 'test']:
        (IMAGES_DIR / split).mkdir(parents=True, exist_ok=True)
        (LABELS_DIR / split).mkdir(parents=True, exist_ok=True)

def create_dummy_data(num_samples=10):
    """Creates dummy images and labels for testing the pipeline."""
    print(f"Creating {num_samples} dummy samples...")
    create_dirs()

    for i in range(num_samples):
        # Create a random image
        img = Image.new('RGB', (640, 640), color=(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)))
        draw = ImageDraw.Draw(img)

        # Create random bounding boxes
        labels = []
        for _ in range(random.randint(1, 3)):
            cls_idx = random.randint(0, 2)

            # Box coordinates (normalized 0-1)
            w = random.uniform(0.1, 0.5)
            h = random.uniform(0.1, 0.5)
            x_center = random.uniform(w/2, 1 - w/2)
            y_center = random.uniform(h/2, 1 - h/2)

            labels.append(f"{cls_idx} {x_center} {y_center} {w} {h}")

            # Draw on image for visualization (optional)
            x1 = (x_center - w/2) * 640
            y1 = (y_center - h/2) * 640
            x2 = (x_center + w/2) * 640
            y2 = (y_center + h/2) * 640
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

        # Save image and label
        split = 'train' if i < num_samples * 0.8 else 'val'
        img.save(IMAGES_DIR / split / f"dummy_{i}.jpg")
        with open(LABELS_DIR / split / f"dummy_{i}.txt", "w") as f:
            f.write("\n".join(labels))

    print("Dummy data created.")

def convert_voc_to_yolo(xml_path, output_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    yolo_lines = []
    for obj in root.findall('object'):
        name = obj.find('name').text
        if name not in CLASS_MAP:
            continue
        cls_id = CLASS_MAP[name]

        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
             float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))

        # Convert to YOLO format (x_center, y_center, width, height) normalized
        dw = 1./w
        dh = 1./h
        x_center = (b[0] + b[1])/2.0
        y_center = (b[2] + b[3])/2.0
        width = b[1] - b[0]
        height = b[3] - b[2]

        x_center *= dw
        width *= dw
        y_center *= dh
        height *= dh

        yolo_lines.append(f"{cls_id} {x_center} {y_center} {width} {height}")

    with open(output_path, 'w') as f:
        f.write('\n'.join(yolo_lines))

def process_dataset(source_dir):
    """
    Assumes source_dir contains 'images' and 'annotations' (XML).
    Splits into train/val and converts to YOLO format.
    """
    print(f"Processing dataset from {source_dir}...")
    create_dirs()

    image_files = glob(os.path.join(source_dir, 'images', '*'))
    # Filter for image extensions
    image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print("No images found in source directory.")
        return

    random.shuffle(image_files)
    split_idx = int(len(image_files) * 0.8)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]

    for files, split in [(train_files, 'train'), (val_files, 'val')]:
        for img_path in files:
            # Copy image
            shutil.copy(img_path, IMAGES_DIR / split / os.path.basename(img_path))

            # Convert and save label
            # Assuming xml file has same basename as image
            xml_filename = os.path.splitext(os.path.basename(img_path))[0] + '.xml'
            xml_path = os.path.join(source_dir, 'annotations', xml_filename)

            if os.path.exists(xml_path):
                label_path = LABELS_DIR / split / (os.path.splitext(os.path.basename(img_path))[0] + '.txt')
                convert_voc_to_yolo(xml_path, label_path)
            else:
                print(f"Warning: Annotation not found for {img_path}")

    print("Dataset processing complete.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dummy', action='store_true', help='Create dummy data for testing')
    parser.add_argument('--source', type=str, help='Path to source dataset (containing images/ and annotations/)')

    args = parser.parse_args()

    if args.dummy:
        create_dummy_data()
    elif args.source:
        process_dataset(args.source)
    else:
        print("Please specify --dummy or --source <path_to_dataset>")
        print("Download dataset from: https://www.kaggle.com/datasets/andrewmvd/face-mask-detection")
