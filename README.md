# Multimodal Deepfake Detection

A full-stack application for detecting deepfake content in audio and video using AI models.

## Quick Start

### Prerequisites
- Python 3.8+
- Node.js 16+
- Pretrained models (see Model Setup below)

### Installation

1. **Backend Setup**
```bash
cd backend
pip install -r requirements.txt
```

2. **Frontend Setup**
```bash
npm install
```

3. **Model Setup**

The project requires pretrained models. Create the following directory structure and download the models:

```
deepfake-fusion-detect/
├── models/
│   ├── FakeFormer/
│   │   ├── FakeFormer-main/          # Download FakeFormer repository
│   │   └── *.pth                     # Download FakeFormer model checkpoints
│   ├── AASIST/
│   │   └── aasist-main/              # Download AASIST repository
│   └── SyncNet/
│       └── syncnet_python-master/    # Download SyncNet repository
```

**Option 1: Use Relative Paths (Recommended for GitHub users)**
- Place models in the `models/` directory as shown above
- The code will automatically detect and use these paths

**Option 2: Use Environment Variables**
```bash
# Windows
set FAKEFORMER_REPO_PATH=C:\path\to\FakeFormer-main
set FAKEFORMER_MODEL_PATH=C:\path\to\model.pth
set AASIST_ROOT=C:\path\to\aasist-main
set SYNCNET_REPO_PATH=C:\path\to\syncnet_python-master

# Linux/Mac
export FAKEFORMER_REPO_PATH=/path/to/FakeFormer-main
export FAKEFORMER_MODEL_PATH=/path/to/model.pth
export AASIST_ROOT=/path/to/aasist-main
export SYNCNET_REPO_PATH=/path/to/syncnet_python-master
```

**Model Download Links:**
- **FakeFormer**: [Download from official repository](https://github.com/yourusername/FakeFormer)
- **AASIST**: [Download from official repository](https://github.com/yourusername/AASIST)
- **SyncNet**: [Download from official repository](https://github.com/yourusername/syncnet_python-master)

### Running

1. **Start Backend** (Terminal 1)
```bash
cd backend
python app.py
```

2. **Start Frontend** (Terminal 2)
```bash
npm run dev
```

3. **Access Application**
```
http://localhost:8080
```

## Configuration

Set environment variables (optional, overrides relative paths):
```bash
# Model paths (optional if using relative structure)
FAKEFORMER_REPO_PATH=/path/to/FakeFormer-main
FAKEFORMER_MODEL_PATH=/path/to/model.pth
AASIST_ROOT=/path/to/aasist-main
SYNCNET_REPO_PATH=/path/to/syncnet_python-master
SYNCNET_MODEL_PATH=/path/to/syncnet_v2.model

# Other settings
SYNCNET_MIN_TRACK=25
PORT=5000
VITE_API_BASE_URL=http://localhost:5000
```

## API Endpoints

- `GET /health` - Health check
- `POST /predict/video` - Video detection
- `POST /predict/audio` - Audio detection
- `POST /predict/lipsync` - SyncNet lip synchronization detection only
- `POST /predict/fusion` - Combined detection

## Project Structure

```
├── backend/
│   ├── app.py              # Flask API server
│   ├── requirements.txt
│   ├── models/             # Audio, video, and fusion detectors
│   └── utils/              # File upload helpers
├── models/                 # Pretrained models (download separately)
│   ├── FakeFormer/
│   ├── AASIST/
│   └── SyncNet/
├── src/                    # React frontend
│   ├── components/
│   └── pages/
├── index.html
├── package.json
└── vite.config.ts
```

## Troubleshooting

- **"Failed to fetch"**: Start the backend first with `python app.py` in the `backend` folder.
- **Model errors**: Check `http://localhost:5000/health` for `audio_error` / `video_error` / `syncnet_error` and verify model paths.
- **SyncNet says dependency missing**: Run `pip install -r backend/requirements.txt` in the same Python environment used to start `backend/app.py`.
- **SyncNet cannot find a face track**: Use a video with a clear, front-facing talking face, or lower `SYNCNET_MIN_TRACK` for short clips.
