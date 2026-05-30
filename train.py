import os
import zipfile
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models

# DATASET ZIP

zip_file = "archive.zip"
extract_folder = "archive"

# EXTRACT DATASET

if not os.path.exists(extract_folder):
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        zip_ref.extractall(extract_folder)
    print("Extraction completed.")
else:
    print("Dataset already extracted.")

# FIND DATASET FOLDER

dataset_path = None
for root, dirs, files in os.walk(extract_folder):
    if len(dirs) >= 4:
        dataset_path = root
        break

if dataset_path is None:
    print("Dataset structure not found!")
    exit()

print("Using dataset folder:", dataset_path)

############################################
# TRAIN MODEL
############################################

IMG_SIZE = 128
BATCH_SIZE = 32

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

############################################
# CNN MODEL
############################################

model = models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(IMG_SIZE,IMG_SIZE,3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128,(3,3),activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128,activation='relu'),
    layers.Dropout(0.5),

    layers.Dense(train_data.num_classes,activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

############################################
# TRAIN
############################################

print("Training model...")
model.fit(train_data, validation_data=val_data, epochs=10)

############################################
# SAVE MODEL
############################################

model.save("archive_model.keras")

print("Model saved successfully.")
