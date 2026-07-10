# Multimodal Deepfake Detection

A full-stack AI-powered web application for detecting deepfake content using **Audio Detection**, **Video Detection**, **Lip-Sync Detection**, and **Multimodal Fusion Detection**. The project combines multiple pretrained deep learning models to classify uploaded media as **Real** or **Fake** through an interactive React and Flask web interface.

---

# Features

- Audio Deepfake Detection
- Video Deepfake Detection
- Lip-Sync Detection
- Multimodal Fusion Detection
- Confidence Score Prediction
- Evaluation Report Generation
- React + Flask Web Interface
- REST API Support

---

# Technologies Used

## Frontend

- React
- TypeScript
- Vite
- Tailwind CSS

## Backend

- Python
- Flask
- OpenCV
- PyTorch
- TensorFlow

## AI Models

- FakeFormer
- AASIST
- SyncNet
- WavLM

---

# Prerequisites

Before running the project, install:

- Python 3.8 or above
- Node.js 16 or above
- Git

---

# Installation

## Step 1: Clone the Repository

```bash
git clone https://github.com/tarun7899/Multimodal-deepfake-detection.git
```

Go inside the project

```bash
cd Multimodal-deepfake-detection
```

---

## Step 2: Install Backend Dependencies

```bash
cd backend
pip install -r requirements.txt
```

---

## Step 3: Install Frontend Dependencies

Return to the project root and run:

```bash
npm install
```

---

# Pretrained Model Setup

This project requires pretrained deep learning models.

Since these model files exceed GitHub's file size limit, they are **not included** in this repository.

---

## Step 1: Download the Pretrained Models

Download all pretrained models from the following Google Drive folder:

**Google Drive**

```
PASTE YOUR GOOGLE DRIVE FOLDER LINK HERE
```

---

## Step 2: Extract the Downloaded Files

Extract the downloaded files into the **models** folder located in the project root.

Your folder structure **must** look exactly like this:

```
Multimodal-deepfake-detection/

├── backend/

├── models/
│
├── FakeFormer/
│   ├── FakeFormer-main/
│   └── (FakeFormer pretrained model files)

├── AASIST/
│   └── aasist-main/

└── SyncNet/
    └── syncnet_python-master/

├── src/

├── package.json

└── README.md
```

---

## Important

- Do **NOT** rename any folders.
- Keep the downloaded folder structure exactly as provided.
- The project uses **relative paths**, so **no code changes or path modifications are required**.
- Simply download the models and place them inside the **models** folder.

---

# Running the Application

## Start the Backend

Open a terminal.

```bash
cd backend
python app.py
```

---

## Start the Frontend

Open another terminal.

```bash
npm run dev
```

---

## Access the Application

Open your browser and visit:

```
http://localhost:8080
```

---

# API Endpoints

| Method | Endpoint | Description |
|---------|----------|-------------|
| GET | `/health` | Check backend health |
| POST | `/predict/audio` | Audio deepfake detection |
| POST | `/predict/video` | Video deepfake detection |
| POST | `/predict/lipsync` | Lip-sync detection |
| POST | `/predict/fusion` | Multimodal fusion detection |

---

# Project Structure

```
Multimodal-deepfake-detection/

├── backend/
│   ├── app.py
│   ├── requirements.txt
│   ├── models/
│   │   ├── audio_detector.py
│   │   ├── video_detector.py
│   │   ├── fusion_detector.py
│   │   └── syncnet_detector.py
│   │
│   ├── uploads/
│   ├── utils/
│   └── eval_reports/
│
├── models/
│   ├── FakeFormer/
│   ├── AASIST/
│   └── SyncNet/
│
├── src/
│
├── package.json
├── README.md
└── vite.config.ts
```

---

# Troubleshooting

### Backend not starting

Make sure all Python packages are installed.

```bash
pip install -r backend/requirements.txt
```

---

### Frontend not starting

Install Node dependencies.

```bash
npm install
```

---

### Model Not Found Error

Ensure that:

- The pretrained models have been downloaded.
- They are placed inside the **models** folder.
- The folder structure matches the one shown in this README.

---

### "Failed to Fetch"

Start the backend before launching the frontend.

Backend:

```bash
cd backend
python app.py
```

Frontend:

```bash
npm run dev
```

---

### SyncNet Face Track Error

Use a video that contains a clear, front-facing talking face.

---

# Screenshots

Add screenshots of your application here.

Example:

- Home Page
- Audio Detection
- Video Detection
- Fusion Detection
- Prediction Result
- Evaluation Report

---

# Future Improvements

- Real-time webcam detection
- Live microphone detection
- Batch file processing
- Cloud deployment
- Improved multimodal fusion accuracy

---

# Author

**Tarun**

Bachelor of Engineering

Information Science and Engineering

GitHub:

https://github.com/tarun7899