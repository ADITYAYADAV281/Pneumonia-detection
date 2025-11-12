"""
Fix prediction logic - Handle potential inverted model outputs
This script will test and fix the prediction logic if the model is inverted
"""
import os
import sys
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

IMG_SIZE = 224
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'best_model_mobilenet.h5')

def preprocess_image(image_path):
    """Preprocess image"""
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict_with_debug(model, image_path, inverted=False):
    """Predict with detailed debugging"""
    img = preprocess_image(image_path)
    raw_output = model.predict(img, verbose=0)[0][0]
    
    # Try both interpretations
    if inverted:
        pneumonia_prob = 1 - raw_output
        normal_prob = raw_output
    else:
        pneumonia_prob = raw_output
        normal_prob = 1 - raw_output
    
    return {
        'raw_output': raw_output,
        'pneumonia_prob': pneumonia_prob,
        'normal_prob': normal_prob,
        'inverted': inverted
    }

# Load model
model = keras.models.load_model(model_path)

# Test with known images
test_normal = os.path.join(base_dir, 'test', 'NORMAL')
test_pneumonia = os.path.join(base_dir, 'test', 'PNEUMONIA')

import glob
normal_images = glob.glob(os.path.join(test_normal, '*.jpeg'))[:5]
pneumonia_images = glob.glob(os.path.join(test_pneumonia, '*.jpeg'))[:5]

print("="*70)
print("TESTING PREDICTION LOGIC - FINDING CORRECT INTERPRETATION")
print("="*70)

print("\nTesting NORMAL images (should output LOW for pneumonia):")
normal_outputs = []
for img_path in normal_images[:3]:
    result = predict_with_debug(model, img_path, inverted=False)
    normal_outputs.append(result['raw_output'])
    print(f"  {os.path.basename(img_path)}: Raw={result['raw_output']:.4f}, Pneumonia={result['pneumonia_prob']:.4f}, Normal={result['normal_prob']:.4f}")

print("\nTesting PNEUMONIA images (should output HIGH for pneumonia):")
pneumonia_outputs = []
for img_path in pneumonia_images[:3]:
    result = predict_with_debug(model, img_path, inverted=False)
    pneumonia_outputs.append(result['raw_output'])
    print(f"  {os.path.basename(img_path)}: Raw={result['raw_output']:.4f}, Pneumonia={result['pneumonia_prob']:.4f}, Normal={result['normal_prob']:.4f}")

# Analysis
avg_normal = np.mean(normal_outputs)
avg_pneumonia = np.mean(pneumonia_outputs)

print("\n" + "="*70)
print("ANALYSIS")
print("="*70)
print(f"Average output for NORMAL images: {avg_normal:.4f}")
print(f"Average output for PNEUMONIA images: {avg_pneumonia:.4f}")

if avg_normal < 0.5 and avg_pneumonia > 0.5:
    print("\n✓ Model is CORRECT:")
    print("  - Normal images output LOW (<0.5) ✓")
    print("  - Pneumonia images output HIGH (>0.5) ✓")
    print("  - Current logic is CORRECT")
    print("\nIf still getting wrong predictions:")
    print("  1. Check image preprocessing matches training")
    print("  2. Try raising threshold even higher (0.75 or 0.8)")
    print("  3. External images might have different characteristics")
elif avg_normal > 0.5 and avg_pneumonia < 0.5:
    print("\n✗ Model appears INVERTED:")
    print("  - Normal images output HIGH (>0.5)")
    print("  - Pneumonia images output LOW (<0.5)")
    print("  - Need to INVERT the logic!")
    print("\nSOLUTION: Use 1 - prediction_prob for pneumonia")
else:
    print("\n⚠️  Uncertain - Model outputs are ambiguous")
    print("  - Normal avg:", avg_normal)
    print("  - Pneumonia avg:", avg_pneumonia)
    print("  - Difference:", abs(avg_normal - avg_pneumonia))

print("\n" + "="*70)

