# 🌐 Web Application & Batch Processing

## ✨ New Components Created

### 1. **Flask Web Application** (`app.py`)
A complete web-based interface for pneumonia detection!

**Features:**
- RESTful API endpoints
- Image upload handling
- Real-time prediction
- Batch processing API
- Health check endpoint

**API Endpoints:**
- `GET /` - Main web interface
- `POST /api/predict` - Single image prediction
- `POST /api/batch-predict` - Batch image processing
- `GET /api/health` - Server health check

### 2. **Web Interface** (`templates/index.html`)
Modern, responsive web interface with:

**Interactive Features:**
- ✨ Drag & drop image upload
- 📊 Real-time progress bar
- 🎯 Interactive confidence meter
- 📈 Visual statistics display
- 🔄 Batch processing support
- 📱 Mobile-responsive design
- 🎨 Modern gradient UI

### 3. **Batch Processing Script** (`batch_process.py`)
Command-line tool for processing multiple images:

**Usage:**
```bash
python batch_process.py <input_directory> [options]

Options:
  --output-csv FILE    Save results to CSV
  --output-json FILE  Save results to JSON
  --extensions LIST   File extensions to process
```

**Example:**
```bash
python batch_process.py test/ --output-csv results.csv
```

---

## 🚀 Quick Start Guide

### Step 1: Install Dependencies
```bash
pip install flask werkzeug
```

OR install all requirements:
```bash
pip install -r requirements.txt
```

### Step 2: Run Web Application
```bash
python app.py
```

OR double-click `run_web_app.bat`

### Step 3: Open in Browser
Navigate to: **http://127.0.0.1:5000**

### Step 4: Upload and Analyze
1. Drag & drop or select an X-ray image
2. Click "Analyze Image"
3. View results with confidence meter

---

## 📋 Web Application Features

### Single Image Analysis
1. **Upload Image**
   - Drag & drop onto the upload area
   - OR click "Select Image" button
   - Supports: JPG, JPEG, PNG, BMP, TIFF

2. **Real-Time Analysis**
   - Progress bar shows analysis status
   - Non-blocking processing
   - Smooth animations

3. **Results Display**
   - Diagnosis (NORMAL/PNEUMONIA)
   - Interactive confidence meter
   - Probability breakdown
   - Visual statistics

### Batch Processing
1. **Select Multiple Images**
   - Click "Select Multiple Images"
   - Choose multiple files

2. **Process All**
   - Click "Analyze All Images"
   - View batch results
   - Summary statistics

---

## 🔧 API Usage Examples

### Single Image Prediction
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -F "file=@path/to/image.jpg"
```

### Batch Prediction
```bash
curl -X POST http://127.0.0.1:5000/api/batch-predict \
  -F "files=@image1.jpg" \
  -F "files=@image2.jpg" \
  -F "files=@image3.jpg"
```

### Health Check
```bash
curl http://127.0.0.1:5000/api/health
```

---

## 📊 Batch Processing Features

### Command-Line Interface
```bash
# Basic usage
python batch_process.py test/

# With CSV output
python batch_process.py test/ --output-csv results.csv

# With JSON output
python batch_process.py test/ --output-json results.json

# Custom extensions
python batch_process.py test/ --extensions jpg png bmp
```

### Output Formats

**CSV Output:**
```csv
filename,path,class,confidence,pneumonia_prob,normal_prob,timestamp
image1.jpg,path/to/image1.jpg,NORMAL,0.76,0.24,0.76,2024-01-01 12:00:00
```

**JSON Output:**
```json
[
  {
    "filename": "image1.jpg",
    "class": "NORMAL",
    "confidence": 0.76,
    "pneumonia_prob": 0.24,
    "normal_prob": 0.76,
    "timestamp": "2024-01-01 12:00:00"
  }
]
```

---

## 🎨 Web Interface Design

### Layout
- **Header**: Title and description
- **Left Panel**: Image upload and controls
- **Right Panel**: Results display
- **Batch Section**: Multiple image processing
- **Footer**: Medical disclaimer

### Color Scheme
- Primary: Purple gradient (#667eea to #764ba2)
- Success: Green (#27ae60)
- Warning: Red (#e74c3c)
- Neutral: Gray (#7f8c8d)

### Responsive Design
- Works on desktop, tablet, and mobile
- Adaptive grid layout
- Touch-friendly controls

---

## 📁 Project Structure

```
Pneumonia_Detection/
├── app.py                 # Flask web application
├── templates/
│   └── index.html         # Web interface
├── uploads/               # Uploaded images (auto-created)
├── results/               # Analysis results (auto-created)
├── batch_process.py       # Batch processing script
├── run_web_app.bat       # Quick start script
└── requirements.txt       # Dependencies (updated)
```

---

## ⚡ Performance Features

### Non-Blocking Operations
- Image processing in background
- UI remains responsive
- Progress updates in real-time

### Efficient Processing
- Optimized image preprocessing
- Batch processing support
- Automatic file management

### Error Handling
- Graceful error messages
- File validation
- Model loading checks

---

## 🔒 Security Features

### File Upload Security
- File type validation
- Secure filename handling
- Size limits (16MB max)
- Extension whitelist

### Server Configuration
- Secret key for sessions
- Error handling
- Input sanitization

---

## 📝 Usage Examples

### Example 1: Single Image Analysis
1. Open http://127.0.0.1:5000
2. Drag image to upload area
3. Click "Analyze Image"
4. View results

### Example 2: Batch Processing via Web
1. Open web interface
2. Scroll to "Batch Processing" section
3. Select multiple images
4. Click "Analyze All Images"
5. View batch results

### Example 3: Command-Line Batch Processing
```bash
python batch_process.py test/NORMAL/ --output-csv normal_results.csv
python batch_process.py test/PNEUMONIA/ --output-csv pneumonia_results.csv
```

---

## 🎯 Comparison: Desktop GUI vs Web Application

| Feature | Desktop GUI | Web Application |
|---------|------------|-----------------|
| Platform | Windows/Mac/Linux | Any with browser |
| Installation | Python + Tkinter | Python + Flask |
| Access | Local only | Local/Network |
| Batch Processing | Limited | Full support |
| API Access | No | Yes |
| Mobile Support | Limited | Full responsive |
| Deployment | Desktop install | Web server |

---

## 🚀 Deployment Options

### Local Development
```bash
python app.py
```
Access: http://127.0.0.1:5000

### Production Deployment
```bash
# Using Gunicorn
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app

# Or using Waitress (Windows-friendly)
pip install waitress
waitress-serve --port=5000 app:app
```

### Docker Deployment
```dockerfile
FROM python:3.10
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

---

## 📊 Summary

✅ **Web Application**: Complete Flask web interface
✅ **Batch Processing**: Command-line and web support
✅ **API Endpoints**: RESTful API for integration
✅ **Modern UI**: Responsive, interactive design
✅ **Easy Deployment**: Ready for production

---

**🎉 Your pneumonia detection system now has THREE interfaces:**
1. **Desktop GUI** (`gui_app.py`) - Interactive desktop app
2. **Web Application** (`app.py`) - Browser-based interface
3. **Command-Line** (`predict_image.py`, `batch_process.py`) - Scripting

**Choose the interface that best fits your needs!** 🚀

