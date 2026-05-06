import cv2
import numpy as np

# Load pre-trained model
net = cv2.dnn.readNetFromTensorflow(
    "frozen_inference_graph.pb",
    "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
)

# Load image
img = cv2.imread("image.jpg")
h, w = img.shape[:2]

# Convert image to blob
blob = cv2.dnn.blobFromImage(img, size=(320, 320), swapRB=True)
net.setInput(blob)

# Forward pass
detections = net.forward()

# Loop over detections
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:
        class_id = int(detections[0, 0, i, 1])

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")

        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(img, str(class_id), (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

cv2.imshow("Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()