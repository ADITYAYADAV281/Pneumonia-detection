"""
Model Evaluation and Detailed Metrics
"""
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_curve, auc, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ----------------------------
# Configuration
# ----------------------------
IMG_SIZE = 224
BATCH_SIZE = 32
base_dir = os.path.dirname(os.path.abspath(__file__))

# Load test data
test_dir = os.path.join(base_dir, "test")
test_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# Load the best model
model_path = os.path.join(base_dir, 'best_model_mobilenet.h5')
if not os.path.exists(model_path):
    model_path = os.path.join(base_dir, 'final_model_mobilenet.h5')

print(f"Loading model from: {model_path}")
model = keras.models.load_model(model_path)

# ----------------------------
# Evaluate Model
# ----------------------------
print("📊 Evaluating model...")
test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)
print(f"✅ Test Accuracy: {test_accuracy:.4f}")
print(f"✅ Test Loss: {test_loss:.4f}")

# ----------------------------
# Predictions
# ----------------------------
test_generator.reset()
y_pred_probs = model.predict(test_generator)
y_pred = (y_pred_probs > 0.5).astype(int).flatten()
y_true = test_generator.classes

# ----------------------------
# Classification Report
# ----------------------------
print("\n" + "="*60)
print("📋 CLASSIFICATION REPORT")
print("="*60)
print(classification_report(
    y_true, y_pred, 
    target_names=['NORMAL', 'PNEUMONIA'],
    digits=4
))

# ----------------------------
# Confusion Matrix
# ----------------------------
cm = confusion_matrix(y_true, y_pred)
print("\n" + "="*60)
print("📋 CONFUSION MATRIX")
print("="*60)
print(cm)
print(f"\nTrue Negatives: {cm[0][0]}")
print(f"False Positives: {cm[0][1]}")
print(f"False Negatives: {cm[1][0]}")
print(f"True Positives: {cm[1][1]}")

# Calculate metrics
tn, fp, fn, tp = cm.ravel()
sensitivity = tp / (tp + fn)
specificity = tn / (tn + fp)
precision = tp / (tp + fp)
f1_score = 2 * (precision * sensitivity) / (precision + sensitivity)

print(f"\n📈 Additional Metrics:")
print(f"   Sensitivity (Recall): {sensitivity:.4f}")
print(f"   Specificity: {specificity:.4f}")
print(f"   Precision: {precision:.4f}")
print(f"   F1-Score: {f1_score:.4f}")

# ----------------------------
# ROC Curve
# ----------------------------
roc_auc = roc_auc_score(y_true, y_pred_probs)
fpr, tpr, thresholds = roc_curve(y_true, y_pred_probs)

plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(True)
plt.savefig(os.path.join(base_dir, 'roc_curve.png'), dpi=300)
print("\n✅ ROC curve saved as 'roc_curve.png'")
plt.show()

# ----------------------------
# Confusion Matrix Heatmap
# ----------------------------
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['NORMAL', 'PNEUMONIA'],
            yticklabels=['NORMAL', 'PNEUMONIA'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig(os.path.join(base_dir, 'confusion_matrix.png'), dpi=300)
print("✅ Confusion matrix heatmap saved as 'confusion_matrix.png'")
plt.show()

# ----------------------------
# Prediction Distribution
# ----------------------------
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(y_pred_probs[y_true==0], bins=50, alpha=0.5, label='NORMAL', color='green')
plt.hist(y_pred_probs[y_true==1], bins=50, alpha=0.5, label='PNEUMONIA', color='red')
plt.xlabel('Predicted Probability')
plt.ylabel('Frequency')
plt.title('Prediction Probability Distribution')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.scatter(y_true, y_pred_probs, alpha=0.5)
plt.xlabel('True Label')
plt.ylabel('Predicted Probability')
plt.title('Prediction Scatter Plot')
plt.xticks([0, 1], ['NORMAL', 'PNEUMONIA'])
plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(base_dir, 'prediction_distribution.png'), dpi=300)
print("✅ Prediction distribution plots saved as 'prediction_distribution.png'")
plt.show()

print("\n🎉 Evaluation complete!")
print("="*60)

