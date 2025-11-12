"""
Threshold Analysis - Find optimal threshold for pneumonia detection
"""
import os
import sys
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
import glob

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

# Load model
print("Loading model...")
model = keras.models.load_model(model_path)

# Get test images
test_normal_dir = os.path.join(base_dir, 'test', 'NORMAL')
test_pneumonia_dir = os.path.join(base_dir, 'test', 'PNEUMONIA')

normal_images = glob.glob(os.path.join(test_normal_dir, '*.jpeg'))[:50]
pneumonia_images = glob.glob(os.path.join(test_pneumonia_dir, '*.jpeg'))[:50]

print(f"\nTesting with {len(normal_images)} normal and {len(pneumonia_images)} pneumonia images...")

# Get predictions
normal_outputs = []
pneumonia_outputs = []

for img_path in normal_images:
    try:
        img = preprocess_image(img_path)
        output = model.predict(img, verbose=0)[0][0]
        normal_outputs.append(output)
    except:
        pass

for img_path in pneumonia_images:
    try:
        img = preprocess_image(img_path)
        output = model.predict(img, verbose=0)[0][0]
        pneumonia_outputs.append(output)
    except:
        pass

normal_outputs = np.array(normal_outputs)
pneumonia_outputs = np.array(pneumonia_outputs)

print(f"\n{'='*70}")
print("THRESHOLD ANALYSIS")
print('='*70)

print(f"\nNormal Images Statistics:")
print(f"  Count: {len(normal_outputs)}")
print(f"  Mean: {np.mean(normal_outputs):.4f} ({np.mean(normal_outputs)*100:.2f}%)")
print(f"  Median: {np.median(normal_outputs):.4f} ({np.median(normal_outputs)*100:.2f}%)")
print(f"  Min: {np.min(normal_outputs):.4f} ({np.min(normal_outputs)*100:.2f}%)")
print(f"  Max: {np.max(normal_outputs):.4f} ({np.max(normal_outputs)*100:.2f}%)")
print(f"  95th percentile: {np.percentile(normal_outputs, 95):.4f} ({np.percentile(normal_outputs, 95)*100:.2f}%)")

print(f"\nPneumonia Images Statistics:")
print(f"  Count: {len(pneumonia_outputs)}")
print(f"  Mean: {np.mean(pneumonia_outputs):.4f} ({np.mean(pneumonia_outputs)*100:.2f}%)")
print(f"  Median: {np.median(pneumonia_outputs):.4f} ({np.median(pneumonia_outputs)*100:.2f}%)")
print(f"  Min: {np.min(pneumonia_outputs):.4f} ({np.min(pneumonia_outputs)*100:.2f}%)")
print(f"  Max: {np.max(pneumonia_outputs):.4f} ({np.max(pneumonia_outputs)*100:.2f}%)")
print(f"  5th percentile: {np.percentile(pneumonia_outputs, 5):.4f} ({np.percentile(pneumonia_outputs, 5)*100:.2f}%)")

# Test different thresholds
print(f"\n{'='*70}")
print("THRESHOLD PERFORMANCE ANALYSIS")
print('='*70)

thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
results = []

for threshold in thresholds:
    # False positives (normal classified as pneumonia)
    false_positives = np.sum(normal_outputs >= threshold)
    fp_rate = false_positives / len(normal_outputs) * 100
    
    # False negatives (pneumonia classified as normal)
    false_negatives = np.sum(pneumonia_outputs < threshold)
    fn_rate = false_negatives / len(pneumonia_outputs) * 100
    
    # True positives (pneumonia correctly identified)
    true_positives = np.sum(pneumonia_outputs >= threshold)
    tp_rate = true_positives / len(pneumonia_outputs) * 100
    
    # True negatives (normal correctly identified)
    true_negatives = np.sum(normal_outputs < threshold)
    tn_rate = true_negatives / len(normal_outputs) * 100
    
    # Accuracy
    accuracy = (true_positives + true_negatives) / (len(normal_outputs) + len(pneumonia_outputs)) * 100
    
    results.append({
        'threshold': threshold,
        'fp_rate': fp_rate,
        'fn_rate': fn_rate,
        'tp_rate': tp_rate,
        'tn_rate': tn_rate,
        'accuracy': accuracy
    })

print(f"\n{'Threshold':<12} {'False +':<10} {'False -':<10} {'True +':<10} {'True -':<10} {'Accuracy':<10}")
print('-'*70)
for r in results:
    print(f"{r['threshold']:<12.2f} {r['fp_rate']:<10.2f}% {r['fn_rate']:<10.2f}% {r['tp_rate']:<10.2f}% {r['tn_rate']:<10.2f}% {r['accuracy']:<10.2f}%")

print(f"\n{'='*70}")
print("RECOMMENDATIONS")
print('='*70)

# Find best threshold
# Priority: Minimize false positives (medical screening)
best_balanced = None
best_low_fp = None
best_balanced_score = 0
best_low_fp_score = 0

for r in results:
    # Balanced: minimize both false positives and false negatives
    balanced_score = 100 - (r['fp_rate'] + r['fn_rate'])
    if balanced_score > best_balanced_score:
        best_balanced_score = balanced_score
        best_balanced = r
    
    # Low FP: prioritize reducing false positives
    if r['fp_rate'] < 5.0 and r['tp_rate'] > 80:
        if r['accuracy'] > best_low_fp_score:
            best_low_fp_score = r['accuracy']
            best_low_fp = r

print("\n📊 For Medical Screening (Minimize False Positives):")
if best_low_fp:
    print(f"   Recommended: {best_low_fp['threshold']:.2f}")
    print(f"   False Positive Rate: {best_low_fp['fp_rate']:.2f}%")
    print(f"   False Negative Rate: {best_low_fp['fn_rate']:.2f}%")
    print(f"   Overall Accuracy: {best_low_fp['accuracy']:.2f}%")
else:
    # Find threshold with FP < 10%
    for r in results:
        if r['fp_rate'] < 10:
            print(f"   Recommended: {r['threshold']:.2f}")
            print(f"   False Positive Rate: {r['fp_rate']:.2f}%")
            print(f"   False Negative Rate: {r['fn_rate']:.2f}%")
            print(f"   Overall Accuracy: {r['accuracy']:.2f}%")
            break

print("\n⚖️  Balanced Approach (Best Overall Accuracy):")
if best_balanced:
    print(f"   Recommended: {best_balanced['threshold']:.2f}")
    print(f"   False Positive Rate: {best_balanced['fp_rate']:.2f}%")
    print(f"   False Negative Rate: {best_balanced['fn_rate']:.2f}%")
    print(f"   Overall Accuracy: {best_balanced['accuracy']:.2f}%")

# Find where normal max and pneumonia min overlap
normal_max = np.max(normal_outputs)
pneumonia_min = np.min(pneumonia_outputs)

print(f"\n🔍 Data Analysis:")
print(f"   Highest Normal Output: {normal_max:.4f} ({normal_max*100:.2f}%)")
print(f"   Lowest Pneumonia Output: {pneumonia_min:.4f} ({pneumonia_min*100:.2f}%)")
if normal_max < pneumonia_min:
    print(f"   ✓ Clean separation - no overlap")
    print(f"   ✓ Safe threshold: {(normal_max + pneumonia_min) / 2:.4f}")
else:
    print(f"   ⚠️  Overlap exists between {(normal_max + pneumonia_min) / 2:.4f}")
    print(f"   ⚠️  Need threshold > {normal_max:.4f} to avoid false positives")

print(f"\n💡 My Recommendation:")
if normal_max < 0.5 and pneumonia_min > 0.5:
    recommended = max(0.6, pneumonia_min - 0.1)
    print(f"   Threshold: {recommended:.2f} ({recommended*100:.0f}%)")
    print(f"   Rationale: Above normal range, catches most pneumonia cases")
elif normal_max < 0.65:
    recommended = 0.65
    print(f"   Threshold: 0.65 (65%)")
    print(f"   Rationale: Balanced approach - minimizes false positives while catching pneumonia")
else:
    recommended = normal_max + 0.05
    print(f"   Threshold: {recommended:.2f} ({recommended*100:.0f}%)")
    print(f"   Rationale: Just above normal maximum to avoid false positives")

print(f"\n{'='*70}")

