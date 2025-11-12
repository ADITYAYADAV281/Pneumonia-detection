# 🚀 Quick Start Guide - How to Run the Project

## 📍 Where to Run Commands

**Location:** Open Command Prompt or PowerShell in this directory:
```
C:\Users\Aditya\Desktop\Pneumonia_Detetction
```

---

## 🎯 Option 1: Web Application (Recommended)

### Step 1: Navigate to Project Directory
```bash
cd C:\Users\Aditya\Desktop\Pneumonia_Detetction
```

### Step 2: Run Web Application
```bash
python app.py
```

### Step 3: Open Browser
Open your web browser and go to:
```
http://127.0.0.1:5000
```
or
```
http://localhost:5000
```

**Features:**
- ✅ Drag & drop image upload
- ✅ Real-time analysis
- ✅ Batch processing
- ✅ Interactive interface

**To Stop:** Press `Ctrl+C` in the terminal

---

## 🖥️ Option 2: Desktop GUI Application

### Run Command:
```bash
python gui_app.py
```

**Features:**
- ✅ Drag & drop support
- ✅ Progress bar
- ✅ Confidence meter
- ✅ Prediction history

**To Stop:** Close the GUI window

---

## ⌨️ Option 3: Command-Line Tool

### Single Image Prediction:
```bash
python predict_image.py "path/to/image.jpg"
```

### Example:
```bash
python predict_image.py test/NORMAL/IM-0001-0001.jpeg
```

### Multiple Images:
```bash
python predict_image.py image1.jpg image2.jpg image3.jpg
```

### Interactive Mode:
```bash
python predict_image.py
```
Then enter image paths when prompted.

---

## 📦 Option 4: Batch Processing

### Command-Line Batch Processing:
```bash
python batch_process.py test/NORMAL/ --output-csv results.csv
```

### With JSON Output:
```bash
python batch_process.py test/ --output-json results.json
```

### Custom Extensions:
```bash
python batch_process.py test/ --extensions jpg png jpeg --output-csv results.csv
```

---

## 🔍 Option 5: Model Evaluation

### Run Full Evaluation:
```bash
python evaluate_model.py
```

**This will:**
- Process all test images (624 images)
- Generate confusion matrix
- Create ROC curve
- Show detailed metrics

**Estimated Time:** 10-15 minutes on CPU

---

## 🧪 Option 6: Quick Test

### Check Installation:
```bash
python quick_test.py
```

**This will:**
- Check all dependencies
- Verify model files
- Test image loading
- Show system information

---

## 📋 Quick Reference Commands

| Task | Command |
|------|---------|
| **Web App** | `python app.py` |
| **Desktop GUI** | `python gui_app.py` |
| **Single Image** | `python predict_image.py image.jpg` |
| **Batch Process** | `python batch_process.py folder/ --output-csv results.csv` |
| **Evaluate Model** | `python evaluate_model.py` |
| **Test Setup** | `python quick_test.py` |

---

## 🎯 Recommended Workflow

### For First Time Use:
1. Test installation:
   ```bash
   python quick_test.py
   ```

2. Run web application:
   ```bash
   python app.py
   ```

3. Open browser:
   ```
   http://localhost:5000
   ```

4. Upload and test an image!

---

## ⚙️ Prerequisites

Make sure you have:
- ✅ Python 3.8+ installed
- ✅ All dependencies installed:
  ```bash
  pip install -r requirements.txt
  ```
- ✅ Model file: `best_model_mobilenet.h5` exists

---

## 🔧 Troubleshooting

### Issue: "Module not found"
**Solution:** Install dependencies
```bash
pip install -r requirements.txt
```

### Issue: "Model not found"
**Solution:** Train the model first
```bash
python train_cnn.py
```

### Issue: Port already in use (Web app)
**Solution:** Change port in `app.py` or stop other instance
```python
app.run(debug=True, host='127.0.0.1', port=5001)  # Use different port
```

---

## 📝 Summary

**Easiest Way to Run:**
1. Open terminal in project folder
2. Type: `python app.py`
3. Open browser: `http://localhost:5000`
4. Upload image and analyze!

**That's it!** 🎉

