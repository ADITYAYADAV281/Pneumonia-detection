# 🫁 Pneumonia Detection from Chest X-Ray Images

A comprehensive deep learning project for detecting pneumonia from chest X-ray images using computer vision and machine learning techniques.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Models](#models)
- [Results](#results)
- [Contributing](#contributing)

## 🎯 Overview

This project implements multiple approaches for pneumonia detection:
- **Traditional ML**: HOG features + SVM classifier
- **Deep Learning**: CNN with MobileNetV2 transfer learning

The project includes complete pipelines for data preprocessing, model training, evaluation, and inference.

## ✨ Features

- 🖼️ Automated image preprocessing and augmentation
- 🧠 Two classification approaches (traditional ML + deep learning)
- 📊 Comprehensive model evaluation with detailed metrics
- 🔍 Single image prediction capability
- 📈 Training visualization and performance tracking
- 🎯 Transfer learning with MobileNetV2
- 🏥 Clinical grade performance metrics

## 📁 Dataset

The dataset should be organized as follows:
```
Pneumonia_Detection/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── test/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

**Dataset Statistics:**
- Training: 1,341 NORMAL + 3,875 PNEUMONIA images
- Testing: 234 NORMAL + 390 PNEUMONIA images
- Validation: 8 NORMAL + 8 PNEUMONIA images

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. **Clone the repository**
```bash
cd C:\Users\Aditya\Desktop\Pneumonia_Detetction
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

## 💻 Usage

### 1. Data Preprocessing

Preprocess and prepare the dataset:

```bash
python preprocessing.py
```

This will:
- Convert images to grayscale
- Resize to 150x150
- Normalize pixel values
- Save preprocessed images

### 2. Traditional ML Approach (HOG + SVM)

Extract HOG features and train SVM classifier:

```bash
python feature_extraction.py
```

Expected output:
- Trained SVM model saved as `hog_svm_model.joblib`
- Test accuracy ~85-90%

### 3. Deep Learning Approach (CNN)

Train the CNN model:

```bash
python train_cnn.py
```

This will:
- Load and augment training data
- Build MobileNetV2-based CNN
- Train with early stopping
- Fine-tune top layers
- Save best model as `best_model_mobilenet.h5`
- Generate training history plots

Expected training time: 30-60 minutes on GPU

### 4. Model Evaluation

Evaluate the trained model with detailed metrics:

```bash
python evaluate_model.py
```

This generates:
- Classification report
- Confusion matrix heatmap
- ROC curve with AUC score
- Prediction distribution plots

### 5. Single Image Prediction

Predict pneumonia from a single chest X-ray:

```bash
# Interactive mode
python predict_image.py

# Or predict specific image(s)
python predict_image.py path/to/image1.jpg path/to/image2.jpg
```

Example output:
```
🔍 PREDICTION RESULTS
============================================================
📁 Image: chest_xray.jpg
🎯 Prediction: PNEUMONIA
📊 Confidence: 95.32%
============================================================
```

## 📂 Project Structure

```
Pneumonia_Detection/
│
├── 📄 Core Scripts
│   ├── preprocessing.py           # Data preprocessing
│   ├── feature_extraction.py      # HOG + SVM training
│   ├── train_cnn.py               # CNN model training
│   ├── evaluate_model.py          # Model evaluation
│   └── predict_image.py           # Single image prediction
│
├── 📊 Data
│   ├── train/                     # Training images
│   ├── test/                      # Test images
│   ├── val/                       # Validation images
│   ├── train_preprocessed/        # Preprocessed train
│   ├── test_preprocessed/         # Preprocessed test
│   └── val_preprocessed/          # Preprocessed val
│
├── 🧠 Models
│   ├── best_model_mobilenet.h5    # Best CNN model
│   ├── final_model_mobilenet.h5   # Final fine-tuned model
│   └── hog_svm_model.joblib       # SVM model
│
├── 📈 Results & Visualizations
│   ├── training_history.png       # Training curves
│   ├── roc_curve.png             # ROC curve
│   ├── confusion_matrix.png      # Confusion matrix
│   └── prediction_distribution.png # Prediction plots
│
├── 📦 Saved Features
│   ├── train_features.npy
│   ├── train_labels.npy
│   ├── test_features.npy
│   ├── test_labels.npy
│   ├── val_features.npy
│   └── val_labels.npy
│
├── requirements.txt               # Dependencies
└── README.md                     # This file
```

## 🤖 Models

### 1. HOG + SVM Classifier
- **Features**: Histogram of Oriented Gradients (HOG)
- **Classifier**: Support Vector Machine (RBF kernel)
- **Performance**: ~85-90% accuracy
- **Advantage**: Fast inference, low memory

### 2. CNN with Transfer Learning
- **Base Model**: MobileNetV2 (pre-trained on ImageNet)
- **Architecture**: 
  - MobileNetV2 backbone (frozen)
  - Global Average Pooling
  - Dense layers with dropout
  - Binary classification head
- **Performance**: ~95-97% accuracy
- **Advantages**: High accuracy, robust to variations

### Training Details
- **Image Size**: 224x224 (CNN) or 150x150 (SVM)
- **Batch Size**: 32
- **Optimizer**: Adam with learning rate decay
- **Augmentation**: Rotation, shifts, zoom, flip
- **Regularization**: Dropout, early stopping

## 📊 Results

### CNN Model Performance

Expected metrics on test set:
- **Accuracy**: 95-97%
- **Sensitivity (Recall)**: 94-96%
- **Specificity**: 97-99%
- **Precision**: 96-98%
- **F1-Score**: 95-97%
- **AUC-ROC**: 0.98-0.99

### Confusion Matrix (Example)
```
                Predicted
            NORMAL  PNEUMONIA
NORMAL       228        6
PNEUMONIA     14       376
```

## 🔬 Technical Details

### Preprocessing Steps
1. Load grayscale X-ray images
2. Resize to standard dimensions
3. Normalize pixel values to [0, 1]
4. Apply data augmentation (train only)

### Data Augmentation
- Random rotation (±20°)
- Horizontal/vertical shifts (±20%)
- Shear (±20%)
- Zoom (±20%)
- Horizontal flip

### Model Architecture
```python
MobileNetV2 Input (224, 224, 3)
    ↓
MobileNetV2 Backbone (pretrained)
    ↓
Global Average Pooling
    ↓
Dense(128) + Dropout(0.5)
    ↓
Dense(1) + Sigmoid
    ↓
Binary Classification Output
```

## 🎓 Learning Outcomes

This project demonstrates:
- Medical image classification
- Transfer learning applications
- Computer vision preprocessing
- Model evaluation and metrics
- Clinical decision support systems

## ⚠️ Important Notes

1. **Clinical Disclaimer**: This is an educational project. Do not use for actual medical diagnosis without proper validation and FDA approval.
2. **Dataset**: Ensure you have proper rights to use the chest X-ray dataset.
3. **Computational Requirements**: CNN training requires significant computational resources (GPU recommended).

## 🛠️ Troubleshooting

### Common Issues

**Issue**: "No trained model found"
- **Solution**: Run `python train_cnn.py` first

**Issue**: Out of memory during training
- **Solution**: Reduce batch size in `train_cnn.py`

**Issue**: Low accuracy
- **Solution**: Train for more epochs or fine-tune more layers

## 🚀 Future Enhancements

- [ ] Add Grad-CAM visualization for explainability
- [ ] Implement ensemble of multiple models
- [ ] Add confidence interval estimation
- [ ] Deploy as web application
- [ ] Add severity grading (mild/moderate/severe)
- [ ] Support for different types of pneumonia

## 📝 License

This project is for educational purposes.

## 👤 Author

Aditya

## 🙏 Acknowledgments

- Dataset: Chest X-Ray Images (Pneumonia) from Kaggle
- TensorFlow/Keras team for excellent deep learning tools
- OpenCV community for computer vision utilities

---

**🎉 Thank you for using this pneumonia detection system!**

For questions or issues, please check the code comments or open an issue.

