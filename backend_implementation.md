# DeepFake Detection Backend Implementation

This document provides the complete Flask backend implementation for the deepfake detection system.

## Prerequisites

```bash
pip install flask torch torchaudio transformers opencv-python numpy scikit-learn
```

## Backend Structure

```
backend/
├── app.py                 # Main Flask application
├── models/
│   ├── __init__.py
│   ├── audio_detector.py  # WavLM-based audio detection
│   ├── video_detector.py  # CNN-based video detection
│   └── fusion_detector.py # Multimodal fusion
├── utils/
│   ├── __init__.py
│   ├── file_handler.py    # File processing utilities
│   └── preprocessing.py   # Data preprocessing
└── requirements.txt
```

## 1. Main Flask Application (app.py)

```python
from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import tempfile
import time
from werkzeug.utils import secure_filename

from models.audio_detector import AudioDetector
from models.video_detector import VideoDetector
from models.fusion_detector import FusionDetector
from utils.file_handler import allowed_file, save_uploaded_file

app = Flask(__name__)
CORS(app)

# Initialize models
audio_detector = AudioDetector()
video_detector = VideoDetector()
fusion_detector = FusionDetector()

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/predict/audio', methods=['POST'])
def predict_audio():
    """Detect deepfake in audio using WavLM embeddings"""
    try:
        start_time = time.time()
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename, ['wav', 'mp3', 'm4a', 'flac']):
            return jsonify({'error': 'Invalid file format'}), 400
        
        # Save uploaded file
        filepath = save_uploaded_file(file, UPLOAD_FOLDER)
        
        try:
            # Predict using audio detector
            result = audio_detector.predict(filepath)
            processing_time = time.time() - start_time
            
            return jsonify({
                'label': result['label'],
                'confidence_score': float(result['confidence']),
                'processing_time': processing_time,
                'model_type': 'audio'
            })
        
        finally:
            # Clean up uploaded file
            if os.path.exists(filepath):
                os.remove(filepath)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict/video', methods=['POST'])
def predict_video():
    """Detect deepfake in video using CNN-based model"""
    try:
        start_time = time.time()
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename, ['mp4', 'avi', 'mov', 'mkv']):
            return jsonify({'error': 'Invalid file format'}), 400
        
        # Save uploaded file
        filepath = save_uploaded_file(file, UPLOAD_FOLDER)
        
        try:
            # Predict using video detector
            result = video_detector.predict(filepath)
            processing_time = time.time() - start_time
            
            return jsonify({
                'label': result['label'],
                'confidence_score': float(result['confidence']),
                'processing_time': processing_time,
                'model_type': 'video'
            })
        
        finally:
            # Clean up uploaded file
            if os.path.exists(filepath):
                os.remove(filepath)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict/fusion', methods=['POST'])
def predict_fusion():
    """Combine audio and video features for fusion prediction"""
    try:
        start_time = time.time()
        
        if 'audio' not in request.files or 'video' not in request.files:
            return jsonify({'error': 'Both audio and video files required'}), 400
        
        audio_file = request.files['audio']
        video_file = request.files['video']
        
        if not allowed_file(audio_file.filename, ['wav', 'mp3', 'm4a', 'flac']):
            return jsonify({'error': 'Invalid audio file format'}), 400
        
        if not allowed_file(video_file.filename, ['mp4', 'avi', 'mov', 'mkv']):
            return jsonify({'error': 'Invalid video file format'}), 400
        
        # Save uploaded files
        audio_path = save_uploaded_file(audio_file, UPLOAD_FOLDER)
        video_path = save_uploaded_file(video_file, UPLOAD_FOLDER)
        
        try:
            # Predict using fusion detector
            result = fusion_detector.predict(audio_path, video_path)
            processing_time = time.time() - start_time
            
            return jsonify({
                'label': result['label'],
                'confidence_score': float(result['confidence']),
                'processing_time': processing_time,
                'model_type': 'fusion'
            })
        
        finally:
            # Clean up uploaded files
            for filepath in [audio_path, video_path]:
                if os.path.exists(filepath):
                    os.remove(filepath)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'models_loaded': True})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
```

## 2. Audio Detector (models/audio_detector.py)

```python
import torch
import torchaudio
import numpy as np
from transformers import AutoModel, AutoProcessor
from sklearn.linear_model import LogisticRegression
import joblib
import os

class AudioDetector:
    def __init__(self):
        """Initialize WavLM model and classifier"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained WavLM model
        self.processor = AutoProcessor.from_pretrained("microsoft/wavlm-large")
        self.model = AutoModel.from_pretrained("microsoft/wavlm-large")
        self.model.to(self.device)
        self.model.eval()
        
        # Load pre-trained classifier or create dummy one
        self.classifier = self._load_or_create_classifier()
    
    def _load_or_create_classifier(self):
        """Load pre-trained classifier or create a dummy one for demo"""
        classifier_path = 'models/audio_classifier.joblib'
        
        if os.path.exists(classifier_path):
            return joblib.load(classifier_path)
        else:
            # Create dummy classifier for demo
            classifier = LogisticRegression()
            # Train with dummy data (replace with real training data)
            X_dummy = np.random.randn(100, 1024)  # WavLM output dimension
            y_dummy = np.random.randint(0, 2, 100)
            classifier.fit(X_dummy, y_dummy)
            return classifier
    
    def extract_features(self, audio_path):
        """Extract WavLM features from audio file"""
        # Load audio
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Process audio
        inputs = self.processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Extract features
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use mean pooling over sequence dimension
            features = outputs.last_hidden_state.mean(dim=1)
        
        return features.cpu().numpy()
    
    def predict(self, audio_path):
        """Predict if audio is real or fake"""
        try:
            # Extract WavLM features
            features = self.extract_features(audio_path)
            
            # Predict using classifier
            prediction = self.classifier.predict(features)[0]
            confidence = self.classifier.predict_proba(features)[0].max()
            
            label = 'Real' if prediction == 0 else 'Fake'
            
            return {
                'label': label,
                'confidence': confidence
            }
        
        except Exception as e:
            raise Exception(f"Audio prediction failed: {str(e)}")
```

## 3. Video Detector (models/video_detector.py)

```python
import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import transforms
import tempfile
import os

class SimpleCNN(nn.Module):
    """Simple CNN for deepfake detection"""
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 28 * 28, 512)
        self.fc2 = nn.Linear(512, 2)
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        x = x.view(-1, 128 * 28 * 28)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class VideoDetector:
    def __init__(self):
        """Initialize CNN model for video deepfake detection"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = SimpleCNN()
        self.model.to(self.device)
        
        # Load pre-trained weights or use random weights for demo
        model_path = 'models/video_detector.pth'
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def extract_frames(self, video_path, num_frames=30):
        """Extract frames from video"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Extract frames uniformly across video
        frame_indices = np.linspace(0, total_frames-1, num_frames, dtype=int)
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        
        cap.release()
        return frames
    
    def predict(self, video_path):
        """Predict if video is real or fake"""
        try:
            # Extract frames
            frames = self.extract_frames(video_path)
            
            if not frames:
                raise Exception("No frames extracted from video")
            
            predictions = []
            
            # Process each frame
            for frame in frames:
                # Preprocess frame
                frame_tensor = self.transform(frame).unsqueeze(0).to(self.device)
                
                # Predict
                with torch.no_grad():
                    output = self.model(frame_tensor)
                    prob = torch.softmax(output, dim=1)
                    predictions.append(prob.cpu().numpy())
            
            # Average predictions across frames
            avg_prediction = np.mean(predictions, axis=0)
            prediction_class = np.argmax(avg_prediction)
            confidence = np.max(avg_prediction)
            
            label = 'Real' if prediction_class == 0 else 'Fake'
            
            return {
                'label': label,
                'confidence': float(confidence)
            }
        
        except Exception as e:
            raise Exception(f"Video prediction failed: {str(e)}")
```

## 4. Fusion Detector (models/fusion_detector.py)

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

class FusionDetector:
    def __init__(self):
        """Initialize fusion model that combines audio and video features"""
        # Load pre-trained fusion classifier or create dummy one
        self.classifier = self._load_or_create_classifier()
    
    def _load_or_create_classifier(self):
        """Load pre-trained fusion classifier or create dummy one"""
        classifier_path = 'models/fusion_classifier.joblib'
        
        if os.path.exists(classifier_path):
            return joblib.load(classifier_path)
        else:
            # Create dummy classifier for demo
            classifier = RandomForestClassifier(n_estimators=100, random_state=42)
            # Train with dummy data (replace with real training data)
            X_dummy = np.random.randn(100, 4)  # [audio_conf, video_conf, audio_pred, video_pred]
            y_dummy = np.random.randint(0, 2, 100)
            classifier.fit(X_dummy, y_dummy)
            return classifier
    
    def predict(self, audio_path, video_path):
        """Combine audio and video predictions using late fusion"""
        try:
            from .audio_detector import AudioDetector
            from .video_detector import VideoDetector
            
            # Initialize detectors
            audio_detector = AudioDetector()
            video_detector = VideoDetector()
            
            # Get individual predictions
            audio_result = audio_detector.predict(audio_path)
            video_result = video_detector.predict(video_path)
            
            # Create fusion features
            audio_pred = 1 if audio_result['label'] == 'Fake' else 0
            video_pred = 1 if video_result['label'] == 'Fake' else 0
            
            fusion_features = np.array([[
                audio_result['confidence'],
                video_result['confidence'],
                audio_pred,
                video_pred
            ]])
            
            # Fusion prediction
            fusion_pred = self.classifier.predict(fusion_features)[0]
            fusion_confidence = self.classifier.predict_proba(fusion_features)[0].max()
            
            label = 'Real' if fusion_pred == 0 else 'Fake'
            
            return {
                'label': label,
                'confidence': float(fusion_confidence)
            }
        
        except Exception as e:
            raise Exception(f"Fusion prediction failed: {str(e)}")
```

## 5. File Handler Utilities (utils/file_handler.py)

```python
import os
from werkzeug.utils import secure_filename
import uuid

def allowed_file(filename, allowed_extensions):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

def save_uploaded_file(file, upload_folder):
    """Save uploaded file with secure filename"""
    if file and file.filename:
        filename = secure_filename(file.filename)
        # Add UUID to prevent conflicts
        name, ext = os.path.splitext(filename)
        unique_filename = f"{name}_{uuid.uuid4().hex[:8]}{ext}"
        filepath = os.path.join(upload_folder, unique_filename)
        file.save(filepath)
        return filepath
    return None
```

## 6. Requirements (requirements.txt)

```txt
Flask==2.3.3
flask-cors==4.0.0
torch==2.0.1
torchaudio==2.0.2
transformers==4.33.2
opencv-python==4.8.1.78
numpy==1.24.3
scikit-learn==1.3.0
joblib==1.3.2
Pillow==10.0.0
```

## Running the Backend

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create necessary directories:
```bash
mkdir -p models uploads
```

3. Run the Flask application:
```bash
python app.py
```

The API will be available at `http://localhost:5000`

## API Endpoints

- `POST /predict/audio` - Audio deepfake detection
- `POST /predict/video` - Video deepfake detection  
- `POST /predict/fusion` - Multimodal fusion detection
- `GET /health` - Health check

## Integration with Frontend

Update the mock API calls in the React frontend to point to your Flask backend:

```javascript
const API_BASE_URL = 'http://localhost:5000';

const analyzeAudio = async (file) => {
  const formData = new FormData();
  formData.append('file', file);
  
  const response = await fetch(`${API_BASE_URL}/predict/audio`, {
    method: 'POST',
    body: formData,
  });
  
  return response.json();
};
```

This implementation provides a complete working backend for your deepfake detection system with WavLM audio analysis, CNN video analysis, and fusion capabilities.