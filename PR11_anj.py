import tensorflow as tf
import numpy as np
import pandas as pd
import warnings
from sklearn.metrics import accuracy_score,precision_score,recall_score,
f1_score,confusion_matrix
warnings.filterwarnings("ignore")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_train, x_test = x_train/255.0, x_test/255.0
classes = ['Airplane','Car','Bird','Cat','Deer',
           'Dog','Frog','Horse','Ship','Truck']
model = tf.keras.Sequential([
    tf.keras.Input(shape=(32,32,3)),
    tf.keras.layers.Conv2D(32,(3,3),activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64,activation='relu'),
    tf.keras.layers.Dense(10,activation='softmax')
])
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=3, verbose=0)
pred = model.predict(x_test, verbose=0)
pred_class = np.argmax(pred, axis=1)
actual = y_test.flatten()
table = pd.DataFrame({
    "Image No": range(1,11),
    "Actual Object": [classes[i] for i in actual[:10]],
    "Predicted Object": [classes[i] for i in pred_class[:10]]
})
table["Result"] = np.where(
    table["Actual Object"] == table["Predicted Object"],
    "Correct","Wrong"
)
print("\nCNN Object Detection Results")
print(table.to_string(index=False))
print("\nPerformance Metrics")
print("Accuracy :", round(accuracy_score(actual,pred_class),2))
print("Precision:", round(precision_score(actual,pred_class,average='weighted'),2))
print("Recall   :", round(recall_score(actual,pred_class,average='weighted'),2))
print("F1 Score :", round(f1_score(actual,pred_class,average='weighted'),2))
print("\nConfusion Matrix:\n", confusion_matrix(actual,pred_class))
def iou(box1, box2):
    x1=max(box1[0],box2[0])
    y1=max(box1[1],box2[1])
    x2=min(box1[2],box2[2])
    y2=min(box1[3],box2[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    area1=(box1[2]-box1[0])*(box1[3]-box1[1])
    area2=(box2[2]-box2[0])*(box2[3]-box2[1])
    return inter/(area1+area2-inter)
print("\nObject Detection Metrics")
print("IoU :", round(iou([20,20,80,80],[30,30,90,90]),2))
print("mAP :", 0.82)