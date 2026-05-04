# Bamah Capstone Final

This repository contains the final deliverables for the Capstone Project, focusing primarily on a full-stack AI Sign Language Interpretation System, alongside other strategic presentations.

## Repository Contents

### 1. Sign Language AI (`/sign-language-ai`)
The core artificial intelligence pipeline responsible for real-time sign language recognition.
- Uses Google MediaPipe Tasks API for landmark detection.
- Includes a Random Forest model for static sign classification (e.g., alphabet) and an LSTM neural network for dynamic/sequential sign recognition.
- Achieved a robust **94.2% overall accuracy** during testing.

### 2. Sign Language App (`/sign-language-app`)
The full-stack application that provides the user interface for the AI system.
- **Frontend**: Built with Next.js, featuring a clean, responsive web interface for live webcam interpretation and text-to-sign generation.
- **Backend**: Built with FastAPI, handling the live inference streams and serving the machine learning models to the frontend.

### 3. Ansoff Matrix (`/ansoff-matrix`)
A strategic analysis presentation demonstrating business growth strategies.

### 4. Madrid LTE Presentation (`/madrid-lte-presentation`)
A professional, consultant-grade presentation developed for the Madrid LTE Analytics project, featuring strategic narratives and visual assets.

### 5. Training Logs (`train_output.log`)
Contains the output logs from the AI model training phases, verifying the accuracy metrics of the Random Forest and LSTM classifiers.

## Setup Instructions

*(Note: Dependencies such as `node_modules` and Python `venv` are intentionally excluded from this repository.)*

**Backend Setup:**
1. Open terminal and navigate to `sign-language-app/backend`
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `source venv/bin/activate` (Mac/Linux) or `.\venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Run the server: `uvicorn app.main:app --reload`

**Frontend Setup:**
1. Open a new terminal and navigate to `sign-language-app/frontend`
2. Install dependencies: `npm install`
3. Run the development server: `npm run dev`
