"""
Visualize sample images from the dataset
"""
import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Get base directory
base_dir = os.path.dirname(os.path.abspath(__file__))

def visualize_samples(data_dir, title="Sample Images", num_samples=8):
    """Visualize sample images from a directory"""
    normal_dir = os.path.join(data_dir, "NORMAL")
    pneumonia_dir = os.path.join(data_dir, "PNEUMONIA")
    
    # Get sample images
    normal_files = list(Path(normal_dir).glob("*.jpeg"))[:num_samples//2]
    pneumonia_files = list(Path(pneumonia_dir).glob("*.jpeg"))[:num_samples//2]
    
    fig, axes = plt.subplots(2, num_samples//2, figsize=(16, 8))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # Plot NORMAL images
    for i, img_path in enumerate(normal_files):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[0, i].imshow(img, cmap='gray')
        axes[0, i].set_title('NORMAL', color='green', fontweight='bold')
        axes[0, i].axis('off')
    
    # Plot PNEUMONIA images
    for i, img_path in enumerate(pneumonia_files):
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[1, i].imshow(img, cmap='gray')
        axes[1, i].set_title('PNEUMONIA', color='red', fontweight='bold')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(base_dir, f'{title.lower().replace(" ", "_")}.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    
    plt.show()

def compare_preprocessing(original_dir, preprocessed_dir, title="Preprocessing Comparison"):
    """Compare original and preprocessed images"""
    normal_dir_orig = os.path.join(original_dir, "NORMAL")
    normal_dir_prep = os.path.join(preprocessed_dir, "NORMAL")
    
    # Get sample files
    normal_files = list(Path(normal_dir_orig).glob("*.jpeg"))[:4]
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    for i, img_path in enumerate(normal_files):
        # Original image
        img_orig = cv2.imread(str(img_path))
        img_orig = cv2.cvtColor(img_orig, cv2.COLOR_BGR2RGB)
        axes[0, i].imshow(img_orig)
        axes[0, i].set_title(f'Original {i+1}', fontweight='bold')
        axes[0, i].axis('off')
        
        # Preprocessed image
        prep_path = os.path.join(normal_dir_prep, 
                                os.path.splitext(img_path.name)[0] + "_processed.png")
        if os.path.exists(prep_path):
            img_prep = cv2.imread(prep_path, cv2.IMREAD_GRAYSCALE)
            axes[1, i].imshow(img_prep, cmap='gray')
            axes[1, i].set_title(f'Preprocessed {i+1}', fontweight='bold')
            axes[1, i].axis('off')
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(base_dir, 'preprocessing_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_path}")
    
    plt.show()

# Main execution
if __name__ == "__main__":
    print("Visualizing dataset samples...")
    print("="*60)
    
    # Visualize training samples
    train_dir = os.path.join(base_dir, "train")
    if os.path.exists(train_dir):
        visualize_samples(train_dir, "Training Samples", num_samples=8)
    
    # Visualize test samples
    test_dir = os.path.join(base_dir, "test")
    if os.path.exists(test_dir):
        visualize_samples(test_dir, "Test Samples", num_samples=8)
    
    # Compare preprocessing
    train_prep_dir = os.path.join(base_dir, "train_preprocessed")
    if os.path.exists(train_dir) and os.path.exists(train_prep_dir):
        compare_preprocessing(train_dir, train_prep_dir)
    
    print("="*60)
    print("✅ Visualization complete!")

