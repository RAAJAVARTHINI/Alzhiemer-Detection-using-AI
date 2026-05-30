import numpy as np
import cv2
import tensorflow as tf

IMG_SIZE = 128

model = tf.keras.models.load_model("archive_model.keras", compile=False)

classes = [
    "Non_Demented",
    "Very_Mild_Demented",
    "Mild_Demented",
    "Moderate_Demented"
]

images = [
    "non demented.jpg",
    "very mild demented.jpg",
    "mild demented.jpg",
    "moderately demented.jpg",
    "non dem sample",
    "moderately sample"
]

for image_path in images:
    

    print("\nProcessing:", image_path)

    img = cv2.imread(image_path)

    if img is None:
        print("Image not found:", image_path)
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = img.reshape(1, IMG_SIZE, IMG_SIZE, 3)

    prediction = model.predict(img)[0]

    stage_index = np.argmax(prediction)
    stage = classes[stage_index]

    print("Predicted Stage:", stage)