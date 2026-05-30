import numpy as np
import cv2
import tensorflow as tf
import requests
import time
from colorama import Fore, Style, init

init(autoreset=True)

# ESP32 IP
esp_ip = "http://10.75.208.29"

IMG_SIZE = 128

# Load trained model
model = tf.keras.models.load_model("archive_model.keras", compile=False)

classes = [
    "Non_Demented",
    "Very_Mild_Demented",
    "Mild_Demented",
    "Moderate_Demented"
]

images = [
     "mild.jpg",
     "very mild demented.jpg",
    "mild demented.jpg",
    "non dem.jpg"
    
]


def traffic_display(stage):

    print("\n====================================")

    if stage == "Non_Demented":
        print(Fore.GREEN + "        🟢 GREEN SIGNAL")
        print(Fore.GREEN + "        NON DEMENTED")
        print(Fore.GREEN + "        STATUS: SAFE")
        stage_value = 1

    elif stage == "Very_Mild_Demented":
        print(Fore.YELLOW + "        🟠 ORANGE SIGNAL")
        print(Fore.YELLOW + "        VERY MILD DEMENTED")
        print(Fore.YELLOW + "        STATUS: WARNING")
        stage_value = 2

    elif stage == "Mild_Demented":
        print(Fore.YELLOW + "        🟠 ORANGE SIGNAL")
        print(Fore.YELLOW + "        MILD DEMENTED")
        print(Fore.YELLOW + "        STATUS: WARNING")
        stage_value = 3

    elif stage == "Moderate_Demented":
        print(Fore.RED + "        🔴 RED SIGNAL")
        print(Fore.RED + "        MODERATE DEMENTED")
        print(Fore.RED + "        STATUS: CRITICAL")
        stage_value = 4

    else:
        stage_value = 1

    print("====================================")

    return stage_value


for image_path in images:

    print("\nProcessing:", image_path)

    img = cv2.imread(image_path)

    if img is None:
        print(Fore.RED + "Image not found:", image_path)
        continue

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = img.reshape(1, IMG_SIZE, IMG_SIZE, 3)

    prediction = model.predict(img)[0]

    stage_index = np.argmax(prediction)
    stage = classes[stage_index]

    print("Predicted Stage:", stage)

    stage_value = traffic_display(stage)

    try:

        url = f"{esp_ip}/stage?value={stage_value}"

        response = requests.get(url)

        print("ESP32 Response:", response.text)

    except:

        print(Fore.RED + "ESP32 connection failed")

    time.sleep(2)

print("\nAll images processed.")