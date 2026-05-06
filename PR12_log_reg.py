import tensorflow as tf
from tensorflow.keras import layers, models

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train/255.0
x_test = x_test/255.0

y_train = (y_train % 2 == 0).astype(int)
y_test = (y_test % 2 == 0).astype(int)

model = models.Sequential([
    layers.Flatten(input_shape=(28,28)),
    layers.Dense(units=128, activation='relu'),
    layers.Dense(units=1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train, epochs=3)

model.evaluate(x_test,y_test)