import torch
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights
import cv2
import matplotlib.pyplot as plt
import numpy as np

# ====================== Load Pre-trained Model ======================
print("Loading Pre-trained Faster R-CNN Model...")
weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
model.eval()  # Set to evaluation mode

# COCO dataset class names
COCO_CLASSES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'street sign', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant',
    'bear', 'zebra', 'giraffe', 'hat', 'backpack', 'umbrella', 'shoe', 'eye glasses',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
    'plate', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'mirror', 'dining table', 'window', 'desk',
    'toilet', 'door', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'blender', 'book', 'clock', 'vase', 'scissors',
    'teddy bear', 'hair drier', 'toothbrush'
]


# ====================== Object Detection Function ======================
def detect_objects(image_path, confidence_threshold=0.5):
    # Read image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Preprocess
    transform = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])
    input_tensor = transform(image_rgb).unsqueeze(0)  # Add batch dimension

    # Inference
    with torch.no_grad():
        predictions = model(input_tensor)

    # Process predictions
    boxes = predictions[0]['boxes'].numpy()
    scores = predictions[0]['scores'].numpy()
    labels = predictions[0]['labels'].numpy()

    # Draw bounding boxes
    for i in range(len(boxes)):
        if scores[i] >= confidence_threshold:
            box = boxes[i].astype(int)
            label = COCO_CLASSES[labels[i]]
            score = scores[i]

            # Draw rectangle
            cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 3)

            # Put text
            text = f"{label}: {score:.2f}"
            cv2.putText(image, text, (box[0], box[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display result
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(12, 8))
    plt.imshow(image_rgb)
    plt.axis('off')
    plt.title("Object Detection using Faster R-CNN")
    plt.show()

# ====================== Run Detection ======================
# Example usage:
# detect_objects("test_image.jpg", confidence_threshold=0.6)