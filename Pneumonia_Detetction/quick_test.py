"""
Quick test script to verify installation and load a sample image
"""
import os
import sys
import numpy as np
import cv2
import tensorflow as tf

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')

print("Checking installation and environment...")
print("="*60)

# Check versions
print("Installed Versions:")
print(f"   Python: {sys.version.split()[0]}")
print(f"   TensorFlow: {tf.__version__}")
print(f"   OpenCV: {cv2.__version__}")
print(f"   NumPy: {np.__version__}")

# Check CUDA (if GPU available)
print("\nHardware:")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"   [OK] GPU Available: {len(gpus)} GPU(s)")
    for i, gpu in enumerate(gpus):
        print(f"      GPU {i}: {gpu}")
else:
    print("   [!] GPU not available, using CPU")

# Check dataset structure
print("\nChecking dataset structure...")
base_dir = os.path.dirname(os.path.abspath(__file__))

folders = ['train', 'test', 'val']
found_all = True
for folder in folders:
    folder_path = os.path.join(base_dir, folder)
    if os.path.exists(folder_path):
        normal = os.path.join(folder_path, 'NORMAL')
        pneumonia = os.path.join(folder_path, 'PNEUMONIA')
        normal_count = len(os.listdir(normal)) if os.path.exists(normal) else 0
        pneumonia_count = len(os.listdir(pneumonia)) if os.path.exists(pneumonia) else 0
        print(f"   [OK] {folder}/ - NORMAL: {normal_count}, PNEUMONIA: {pneumonia_count}")
    else:
        print(f"   [X] {folder}/ - Not found!")
        found_all = False

# Check model files
print("\nChecking trained models...")
models = [
    'best_model_mobilenet.h5',
    'final_model_mobilenet.h5',
    'hog_svm_model.joblib'
]
for model in models:
    model_path = os.path.join(base_dir, model)
    if os.path.exists(model_path):
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"   [OK] {model} - {size_mb:.2f} MB")
    else:
        print(f"   [!] {model} - Not found (run training first)")

# Try loading a sample image
print("\nTesting image loading...")
try:
    test_dir = os.path.join(base_dir, 'test')
    if os.path.exists(test_dir):
        normal_dir = os.path.join(test_dir, 'NORMAL')
        pneumonia_dir = os.path.join(test_dir, 'PNEUMONIA')
        
        if os.path.exists(normal_dir) and os.path.exists(pneumonia_dir):
            normal_files = os.listdir(normal_dir)
            pneumonia_files = os.listdir(pneumonia_dir)
            
            if normal_files and pneumonia_files:
                normal_img = cv2.imread(os.path.join(normal_dir, normal_files[0]))
                pneumonia_img = cv2.imread(os.path.join(pneumonia_dir, pneumonia_files[0]))
                
                if normal_img is not None and pneumonia_img is not None:
                    print(f"   [OK] Successfully loaded sample images")
                    print(f"      NORMAL image shape: {normal_img.shape}")
                    print(f"      PNEUMONIA image shape: {pneumonia_img.shape}")
                else:
                    print("   [X] Failed to load sample images")
            else:
                print("   [!] No images found in test directories")
        else:
            print("   [!] Test directories not found")
    else:
        print("   [!] Test directory not found")
except Exception as e:
    print(f"   [X] Error loading images: {e}")

print("\n" + "="*60)
print("[OK] Environment check complete!")
print("="*60)

if found_all:
    print("\nYour installation looks good!")
    print("You can now run:")
    print("   python train_cnn.py      - Train the CNN model")
    print("   python evaluate_model.py - Evaluate trained models")
    print("   python predict_image.py  - Predict on new images")
else:
    print("\n[!] Please ensure all dataset folders are present")

