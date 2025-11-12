"""
Diagnostic script to test model label mapping
Tests a known normal image to check if model predictions are correct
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

# Configuration
IMG_SIZE = 224
base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'best_model_mobilenet.h5')

if not os.path.exists(model_path):
    model_path = os.path.join(base_dir, 'final_model_mobilenet.h5')

def preprocess_image(image_path):
    """Preprocess image for prediction"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    
    return img

def test_model():
    """Test model with known normal images"""
    print("="*60)
    print("MODEL LABEL DIAGNOSTIC TEST")
    print("="*60)
    
    # Load model
    print(f"\nLoading model from: {model_path}")
    model = keras.models.load_model(model_path)
    print("✅ Model loaded!")
    
    # Test with known NORMAL images
    test_dir = os.path.join(base_dir, 'test', 'NORMAL')
    
    if not os.path.exists(test_dir):
        print(f"\n❌ Test directory not found: {test_dir}")
        print("Testing with available normal images...")
        
        # Try to find any image
        import glob
        test_images = glob.glob(os.path.join(base_dir, 'test', 'NORMAL', '*.jpeg'))
        if not test_images:
            test_images = glob.glob(os.path.join(base_dir, 'test', 'NORMAL', '*.jpg'))
        if not test_images:
            test_images = glob.glob(os.path.join(base_dir, 'test', 'NORMAL', '*.png'))
    else:
        import glob
        test_images = glob.glob(os.path.join(test_dir, '*.jpeg'))[:3]
        if not test_images:
            test_images = glob.glob(os.path.join(test_dir, '*.jpg'))[:3]
        if not test_images:
            test_images = glob.glob(os.path.join(test_dir, '*.png'))[:3]
    
    if not test_images:
        print("\n❌ No test images found. Please provide an image path.")
        return
    
    print(f"\nTesting with {len(test_images)} known NORMAL image(s)...")
    print("="*60)
    
    for img_path in test_images:
        try:
            print(f"\n📁 Image: {os.path.basename(img_path)}")
            
            # Preprocess
            img = preprocess_image(img_path)
            
            # Predict
            prediction_prob = model.predict(img, verbose=0)[0][0]
            
            print(f"   Raw output: {prediction_prob:.6f}")
            print(f"   Interpretation if >0.5 = PNEUMONIA: {'PNEUMONIA' if prediction_prob > 0.5 else 'NORMAL'}")
            print(f"   Interpretation if <0.5 = PNEUMONIA: {'PNEUMONIA' if prediction_prob < 0.5 else 'NORMAL'}")
            
            # Current logic
            current_class = "PNEUMONIA" if prediction_prob > 0.5 else "NORMAL"
            print(f"   Current prediction: {current_class}")
            print(f"   Expected: NORMAL (this is a normal image!)")
            
            if current_class == "PNEUMONIA":
                print(f"   ⚠️  PROBLEM DETECTED: Normal image classified as PNEUMONIA!")
                print(f"   💡 Solution: Model output might be inverted.")
                print(f"   🔧 Fix: Use 1 - prediction_prob or swap labels")
            
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    print("\n" + "="*60)
    print("DIAGNOSIS COMPLETE")
    print("="*60)
    
    print("\n💡 Interpretation:")
    print("   - If all NORMAL images output > 0.5: Model is INVERTED")
    print("   - If all NORMAL images output < 0.5: Model is CORRECT")
    print("   - Fix: Invert prediction logic if model is inverted")

if __name__ == "__main__":
    test_model()

