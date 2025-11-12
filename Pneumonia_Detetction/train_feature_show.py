import os
import numpy as np

# Get base directory
base_dir = os.path.dirname(os.path.abspath(__file__))

# Load the .npy file
features_file = os.path.join(base_dir, "train_features.npy")
if os.path.exists(features_file):
    features = np.load(features_file)
    
    # Check shape
    print("Shape of features:", features.shape)
    
    # See first 20 values of first image
    print("\nFirst 20 HOG feature values of first image:")
    print(features[0][:20])
    
    # Statistical summary
    print("\nFeature statistics:")
    print(f"   Mean: {features.mean():.4f}")
    print(f"   Std: {features.std():.4f}")
    print(f"   Min: {features.min():.4f}")
    print(f"   Max: {features.max():.4f}")
else:
    print(f"❌ File not found: {features_file}")
    print("Please run 'feature_extraction.py' first to generate features.")
