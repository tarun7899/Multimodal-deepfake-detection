# Multimodal Deepfake Detection

A full-stack application for detecting deepfake content in audio and video using AI models.

## Quick Start

### Prerequisites
- Python 3.8+
- Node.js 16+
- FakeFormer repository at `D:\pre trained models\fake_former\FakeFormer-main`
- FakeFormer model checkpoints at `D:\pre trained models\fake_former` (TopDownDetector_*.pth files)
- AASIST model at `D:\aasist-main\aasist-main`
- SyncNet repository at `D:\models\syncnet_python-master`
- SyncNet weights at `D:\models\syncnet_python-master\data\syncnet_v2.model`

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

Set environment variables (optional):
```bash
FAKEFORMER_REPO_PATH=D:\pre trained models\fake_former\FakeFormer-main
FAKEFORMER_MODEL_PATH=D:\pre trained models\fake_former\TopDownDetector_ViTSmall112_hm10_8SBI_Overlap100_MSE_AdamW_IN_5e5_FZ5_Batch32_200epochs_Drop0.2_Decay1e4_model_best.pth
AASIST_ROOT=D:\aasist-main\aasist-main
SYNCNET_REPO_PATH=D:\models\syncnet_python-master
SYNCNET_MODEL_PATH=D:\models\syncnet_python-master\data\syncnet_v2.model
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
