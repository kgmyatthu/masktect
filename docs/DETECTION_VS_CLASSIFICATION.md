# Detection vs. Classification: Understanding the Difference

In the context of computer vision, **Image Classification** and **Object Detection** are two fundamental tasks, but they serve different purposes. Understanding the distinction is crucial for choosing the right approach for your problem.

## Image Classification

**Goal:** Assign a single label (class) to an entire image.

- **Input:** An image.
- **Output:** A class label (e.g., "Cat", "Dog", "Mask").
- **Question Answered:** "What is in this image?"

**Example:**
If you feed a photo of a person wearing a mask into a classification model, it might output:
- `Mask: 98%`

**Limitations:**
- It assumes there is one main subject in the image.
- It doesn't tell you *where* the object is.
- If there are multiple people (some with masks, some without), a simple classifier might get confused or just output the most dominant class.

## Object Detection

**Goal:** Identify and locate multiple objects within an image.

- **Input:** An image.
- **Output:** A list of bounding boxes (coordinates) and a class label for each box.
- **Question Answered:** "What objects are in this image, and where are they?"

**Example:**
If you feed a photo of a crowd into an object detection model (like YOLO), it outputs:
- `Person 1: [x1, y1, x2, y2], Label: Mask`
- `Person 2: [x3, y3, x4, y4], Label: No Mask`
- `Person 3: [x5, y5, x6, y6], Label: Incorrect Mask`

**Why Object Detection for Face Mask Compliance?**

For a face mask compliance system, **Object Detection** is the superior choice because:
1.  **Multi-person scenarios:** In a real-world setting (e.g., an office entrance), multiple people might be in the frame at once. You need to check *each person individually*.
2.  **Localization:** You need to know exactly which face corresponds to which status (Mask/No Mask) to provide targeted feedback or enforcement.
3.  **Context:** Detection models implicitly learn the context of the object (the face) within the scene, making them robust to cluttered backgrounds.

## Summary

| Feature | Image Classification | Object Detection |
| :--- | :--- | :--- |
| **Output** | Single Label | Bounding Boxes + Labels |
| **Localization** | No | Yes |
| **Multi-object** | Poor | Excellent |
| **Use Case** | Is this image a cat? | Find all cats in this image. |
| **Our Choice** | Not suitable | **Suitable (YOLOv8)** |
