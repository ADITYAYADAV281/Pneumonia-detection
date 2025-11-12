"""
Flask Web Application for Pneumonia Detection
Web-based interface for chest X-ray analysis
"""
import os
import sys
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from PIL import Image
import io
import base64
from datetime import datetime

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# Configuration
IMG_SIZE = 224
base_dir = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(base_dir, 'uploads')
RESULTS_FOLDER = os.path.join(base_dir, 'results')

# Create directories if they don't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# Allowed extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}

# Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['SECRET_KEY'] = 'pneumonia-detection-secret-key'

# Load model
model_path = os.path.join(base_dir, 'best_model_mobilenet.h5')
if not os.path.exists(model_path):
    model_path = os.path.join(base_dir, 'final_model_mobilenet.h5')

model = None

def load_model():
    """Load the trained CNN model"""
    global model
    try:
        if not os.path.exists(model_path):
            raise FileNotFoundError("No trained model found! Please run 'train_cnn.py' first.")
        model = keras.models.load_model(model_path)
        print("Model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        return False

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """Preprocess image for prediction"""
    try:
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        
        return img
    except Exception as e:
        raise Exception(f"Error preprocessing image: {str(e)}")

def predict_image(image_path):
    """Predict pneumonia from image"""
    try:
        img = preprocess_image(image_path)
        prediction_prob = model.predict(img, verbose=0)[0][0]
        
        # Optimal threshold (0.65) based on analysis
        # Balances false positives (4%) with pneumonia detection (86%)
        # Recommended for medical screening applications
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
            # Uncertain region - classify based on which is higher but flag as uncertain
            if pneumonia_prob > normal_prob:
                prediction_class = "PNEUMONIA"
                confidence = pneumonia_prob
                certainty = "MODERATE"
            else:
                prediction_class = "NORMAL"
                confidence = normal_prob
                certainty = "MODERATE"
        
        return {
            'class': prediction_class,
            'confidence': float(confidence),
            'pneumonia_prob': pneumonia_prob,
            'normal_prob': normal_prob,
            'certainty': certainty,
            'threshold_used': PNEUMONIA_THRESHOLD,
            'raw_output': float(prediction_prob),  # Add raw output for debugging
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    except Exception as e:
        raise Exception(f"Prediction failed: {str(e)}")

def encode_image_to_base64(image_path):
    """Encode image to base64 for display"""
    try:
        img = Image.open(image_path)
        # Resize for display (max 500px)
        max_size = 500
        width, height = img.size
        if width > height:
            new_width = max_size
            new_height = int(height * (max_size / width))
        else:
            new_height = max_size
            new_width = int(width * (max_size / height))
        
        img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/png;base64,{img_str}"
    except Exception as e:
        return None

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for prediction"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, BMP, TIFF'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        result = predict_image(filepath)
        
        # Encode image for display
        image_base64 = encode_image_to_base64(filepath)
        
        return jsonify({
            'success': True,
            'result': result,
            'image': image_base64,
            'filename': filename
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch-predict', methods=['POST'])
def api_batch_predict():
    """API endpoint for batch prediction"""
    try:
        if 'files' not in request.files:
            return jsonify({'error': 'No files provided'}), 400
        
        files = request.files.getlist('files')
        
        if not files:
            return jsonify({'error': 'No files selected'}), 400
        
        results = []
        
        for file in files:
            if file.filename == '':
                continue
            
            if not allowed_file(file.filename):
                continue
            
            # Save uploaded file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            try:
                # Make prediction
                result = predict_image(filepath)
                result['filename'] = filename
                results.append(result)
            except Exception as e:
                results.append({
                    'filename': filename,
                    'error': str(e)
                })
        
        return jsonify({
            'success': True,
            'count': len(results),
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def api_health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    })

@app.route('/results/<filename>')
def results_file(filename):
    """Serve result files"""
    return send_from_directory(RESULTS_FOLDER, filename)

if __name__ == '__main__':
    # Load model on startup
    if load_model():
        print("\n" + "="*60)
        print("🫁 Pneumonia Detection Web Application")
        print("="*60)
        print(f"✅ Model loaded successfully!")
        print(f"🌐 Server starting on http://127.0.0.1:5000")
        print(f"📁 Upload folder: {UPLOAD_FOLDER}")
        print("="*60 + "\n")
        
        app.run(debug=True, host='127.0.0.1', port=5000)
    else:
        print("❌ Failed to load model. Exiting...")
        sys.exit(1)

