"""
Check class mapping to verify model label interpretation
"""
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

base_dir = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = 224

print("="*60)
print("CHECKING CLASS MAPPING")
print("="*60)

# Create generator to see class indices
test_dir = os.path.join(base_dir, "test")
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=1,
    class_mode='binary',
    shuffle=False
)

print(f"\nClass Indices: {test_generator.class_indices}")
print(f"\nInterpretation:")
print(f"  - {list(test_generator.class_indices.keys())[0]}: Label 0")
print(f"  - {list(test_generator.class_indices.keys())[1]}: Label 1")

print(f"\nIn binary classification:")
print(f"  - Label 0 = {list(test_generator.class_indices.keys())[0]}")
print(f"  - Label 1 = {list(test_generator.class_indices.keys())[1]}")

print(f"\nModel Output Meaning:")
print(f"  - Output close to 0.0 = {list(test_generator.class_indices.keys())[0]}")
print(f"  - Output close to 1.0 = {list(test_generator.class_indices.keys())[1]}")

print(f"\nCurrent Logic:")
if list(test_generator.class_indices.keys())[0] == 'NORMAL':
    print("  - Model outputs LOW (<0.5) for NORMAL ✓")
    print("  - Model outputs HIGH (>0.5) for PNEUMONIA ✓")
    print("  - Logic is CORRECT!")
else:
    print("  - Model outputs LOW (<0.5) for PNEUMONIA")
    print("  - Model outputs HIGH (>0.5) for NORMAL")
    print("  - Logic needs to be INVERTED!")

