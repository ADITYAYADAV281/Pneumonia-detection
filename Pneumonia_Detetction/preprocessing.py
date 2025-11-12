import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.utils import to_categorical

# ----------------------------
# Step 1: Dataset Paths
# ----------------------------
base_dir = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(base_dir, "train")
test_dir  = os.path.join(base_dir, "test")
val_dir   = os.path.join(base_dir, "val")

# ----------------------------
# Step 2: Preprocessing Function with Saving
# ----------------------------
IMG_SIZE = 150  # Resize to 150x150

def preprocess_and_save(data_dir, save_dir):
    images = []
    labels = []
    
    for label, category in enumerate(["NORMAL", "PNEUMONIA"]):
        path = os.path.join(data_dir, category)
        save_path = os.path.join(save_dir, category)  # new folder for preprocessed
        os.makedirs(save_path, exist_ok=True)         # create folder if not exists
        
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)   # grayscale
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))        # resize
                img_norm = img / 255.0                             # normalize

                # Save processed image as PNG
                new_name = os.path.splitext(img_name)[0] + "_processed.png"
                cv2.imwrite(os.path.join(save_path, new_name), (img_norm * 255).astype("uint8"))

                images.append(img_norm)
                labels.append(label)
            except Exception as e:
                print("Skipping:", img_name, "Error:", e)
                continue
    
    return np.array(images), np.array(labels)

# ----------------------------
# Step 3: Define Preprocessed Save Folders
# ----------------------------
train_pre_dir = os.path.join(base_dir, "train_preprocessed")
test_pre_dir  = os.path.join(base_dir, "test_preprocessed")
val_pre_dir   = os.path.join(base_dir, "val_preprocessed")

# ----------------------------
# Step 4: Run Preprocessing & Save
# ----------------------------
x_train, y_train = preprocess_and_save(train_dir, train_pre_dir)
x_test, y_test   = preprocess_and_save(test_dir, test_pre_dir)
x_val, y_val     = preprocess_and_save(val_dir, val_pre_dir)

# ----------------------------
# Step 5: Reshape + One-Hot Encode
# ----------------------------
x_train = x_train.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
x_test  = x_test.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
x_val   = x_val.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

y_train = to_categorical(y_train, num_classes=2)
y_test  = to_categorical(y_test, num_classes=2)
y_val   = to_categorical(y_val, num_classes=2)

print("✅ Preprocessing Done!")
print("Training data shape:", x_train.shape, y_train.shape)
