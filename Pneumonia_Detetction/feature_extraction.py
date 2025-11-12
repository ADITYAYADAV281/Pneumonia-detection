import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib

# -------------------------
# 0) Paths
# -------------------------
base_path = os.path.dirname(os.path.abspath(__file__))
train_dir = os.path.join(base_path, "train_preprocessed")
test_dir  = os.path.join(base_path, "test_preprocessed")

# -------------------------
# 1) HOG Feature Extraction
# -------------------------
def extract_hog_features(folder):
    features = []
    labels = []
    for category in ["NORMAL","PNEUMONIA"]:
        cat_path = os.path.join(folder, category)
        for img_name in os.listdir(cat_path):
            try:
                img = cv2.imread(os.path.join(cat_path, img_name), cv2.IMREAD_GRAYSCALE)
                img = cv2.resize(img, (150,150))
                hog_feat, _ = hog(img, orientations=9, pixels_per_cell=(8,8),
                                  cells_per_block=(2,2), block_norm='L2-Hys', visualize=True)
                features.append(hog_feat)
                labels.append(0 if category=="NORMAL" else 1)
            except:
                continue
    return np.array(features), np.array(labels)

print("🔹 Extracting HOG features for training data...")
X_train, y_train = extract_hog_features(train_dir)
print("🔹 Extracting HOG features for test data...")
X_test, y_test   = extract_hog_features(test_dir)

print("✅ Feature shapes:", X_train.shape, X_test.shape)

# Save features for later use
np.save(os.path.join(base_path, "train_features.npy"), X_train)
np.save(os.path.join(base_path, "train_labels.npy"), y_train)
np.save(os.path.join(base_path, "test_features.npy"), X_test)
np.save(os.path.join(base_path, "test_labels.npy"), y_test)
print("✅ Features saved to .npy files")

# -------------------------
# 2) Scale Features
# -------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# -------------------------
# 3) Train SVM Classifier
# -------------------------
print("🔹 Training SVM classifier...")
svm = SVC(kernel='rbf', probability=True)
svm.fit(X_train_scaled, y_train)

# -------------------------
# 4) Evaluate
# -------------------------
y_pred = svm.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print("🎯 Test Accuracy (HOG + SVM):", acc)

# -------------------------
# 5) Save Model
# -------------------------
joblib.dump({"scaler":scaler, "svm":svm}, os.path.join(base_path, "hog_svm_model.joblib"))
print("✅ Model saved: hog_svm_model.joblib")
