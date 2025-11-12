"""
Single Image Prediction Script
"""
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import cv2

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
base_dir = os.path.dirname(os.path.abspath(__file__))

# Load the model
model_path = os.path.join(base_dir, 'best_model_mobilenet.h5')
if not os.path.exists(model_path):
    model_path = os.path.join(base_dir, 'final_model_mobilenet.h5')

if not os.path.exists(model_path):
    print("❌ Error: No trained model found!")
    print("Please run 'train_cnn.py' first to train the model.")
    exit(1)

print(f"📂 Loading model from: {model_path}")
model = keras.models.load_model(model_path)
print("✅ Model loaded successfully!")

# ----------------------------
# Preprocessing Function
# ----------------------------
def preprocess_image(image_path):
    """
    Preprocess a single image for prediction
    Args:
        image_path: Path to the image file
    Returns:
        Preprocessed image array
    """
    try:
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to model input size
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        
        # Normalize
        img = img.astype(np.float32) / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img
    except Exception as e:
        print(f"❌ Error preprocessing image: {e}")
        return None

# ----------------------------
# Prediction Function
# ----------------------------
def predict(image_path, show_image=True):
    """
    Predict pneumonia from a chest X-ray image
    Args:
        image_path: Path to the image file
        show_image: Whether to display the image
    Returns:
        Prediction result dictionary
    """
    # Preprocess image
    img = preprocess_image(image_path)
    if img is None:
        return None
    
    # Make prediction
    prediction_prob = model.predict(img, verbose=0)[0][0]
    
    # Optimal threshold (0.65) based on analysis
    # Balances false positives (4%) with pneumonia detection (86%)
    PNEUMONIA_THRESHOLD = 0.65  # Optimal: 4% false positives, 91% accuracy
    NORMAL_THRESHOLD = 0.35  # 65% normal confidence
    
    pneumonia_prob = float(prediction_prob)
    normal_prob = float(1 - prediction_prob)
    
    # Determine class with higher threshold for pneumonia
    if pneumonia_prob >= PNEUMONIA_THRESHOLD:
        prediction_class = "PNEUMONIA"
        confidence = pneumonia_prob
        certainty = "HIGH"
    elif normal_prob >= (1 - NORMAL_THRESHOLD):  # pneumonia_prob <= NORMAL_THRESHOLD
        prediction_class = "NORMAL"
        confidence = normal_prob
        certainty = "HIGH"
    else:
        # Uncertain region
        if pneumonia_prob > normal_prob:
            prediction_class = "PNEUMONIA"
            confidence = pneumonia_prob
            certainty = "MODERATE"
        else:
            prediction_class = "NORMAL"
            confidence = normal_prob
            certainty = "MODERATE"
    
    result = {
        "class": prediction_class,
        "confidence": confidence,
        "raw_probability": prediction_prob,
        "pneumonia_prob": pneumonia_prob,
        "normal_prob": normal_prob,
        "certainty": certainty
    }
    
    # Display results
    print("\n" + "="*60)
    print("🔍 PREDICTION RESULTS")
    print("="*60)
    print(f"📁 Image: {os.path.basename(image_path)}")
    print(f"🎯 Prediction: {prediction_class}")
    print(f"📊 Confidence: {confidence:.2%}")
    print(f"📈 Certainty Level: {certainty}")
    print(f"\n📋 Detailed Probabilities:")
    print(f"   • Pneumonia: {pneumonia_prob:.2%}")
    print(f"   • Normal: {normal_prob:.2%}")
    print(f"   • Raw Model Output: {prediction_prob:.4f}")
    if certainty == "MODERATE":
        print(f"\n⚠️  WARNING: Low confidence prediction. Please consult a medical professional.")
    print("="*60)
    
    # Display image (optional)
    if show_image:
        try:
            from PIL import Image
            img_display = Image.open(image_path)
            plt.figure(figsize=(8, 8))
            plt.imshow(img_display, cmap='gray')
            plt.title(f"Prediction: {prediction_class}\nConfidence: {confidence:.2%}")
            plt.axis('off')
            plt.show()
        except:
            pass
    
    return result

# ----------------------------
# Main Prediction Loop
# ----------------------------
def main():
    """Main function to handle command line predictions"""
    import sys
    
    if len(sys.argv) > 1:
        # Predict specific image(s)
        for image_path in sys.argv[1:]:
            if os.path.exists(image_path):
                result = predict(image_path)
                if result:
                    print(f"\n✅ Result: {result['class']} ({result['confidence']:.2%})")
            else:
                print(f"❌ Error: Image not found: {image_path}")
    else:
        # Interactive mode
        print("\n🔍 Pneumonia Detection - Image Predictor")
        print("="*60)
        print("Enter image path(s) to predict (or 'quit' to exit)")
        print("You can also drag and drop images into the terminal")
        print("="*60)
        
        while True:
            try:
                user_input = input("\n📁 Enter image path (or 'quit'): ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                # Handle multiple paths
                image_paths = user_input.split()
                
                for image_path in image_paths:
                    # Remove quotes if present
                    image_path = image_path.strip('"').strip("'")
                    
                    if os.path.exists(image_path):
                        predict(image_path, show_image=True)
                    else:
                        print(f"❌ Error: Image not found: {image_path}")
            
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    main()

