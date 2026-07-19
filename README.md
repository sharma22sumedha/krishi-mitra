# 🌱 KrishiMitra — AI Agriculture Platform

Full-stack crop recommendation app: React/Vite/Tailwind frontend + Python Flask ML backend.
Helping farmers choose the best crop based on soil nutrients and environmental conditions.
---

## 📁 Project Structure

```
krishimitra/
├── frontend/          ← React + Vite + Tailwind UI
├── backend/           ← Flask REST API + ML model
│   ├── app.py         ← Main Flask app
│   ├── train_model.py ← Train & generate .pkl files
│   ├── requirements.txt
│   └── models/        ← Place .pkl files here
├── README.md
├── setup.bat          ← One-time install
└── start_project.bat  ← Start both servers
```

---

## 🚀 Quick Start (Windows)

```
1. Extract the folder
2. Open in VS Code
3. Double-click setup.bat   (run once — installs everything)
4. Double-click start_project.bat   (starts both servers)
5. Browser opens at http://localhost:5173
```

---

## 🧠 ML Model Setup

**Option A — Use your own trained .pkl files:**
- Copy `smart_crop_model.pkl`, `label_encoder.pkl`, `soil_encoder.pkl` into `backend/models/`

**Option B — Train from scratch (recommended):**
```bash
cd backend
python train_model.py
```
This generates accurate model files from built-in agricultural data.

**Option C — No model needed:**
The backend includes a rule-based fallback engine that works even without .pkl files.

---

## 🔧 Manual Setup (if batch files don't work)

### Backend
```bash
cd backend
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
python train_model.py        # generate models (optional)
python app.py
```
Backend runs at: http://localhost:5000

### Frontend
```bash
cd frontend
npm install
npm run dev
```
Frontend runs at: http://localhost:5173

---

## 🌐 API Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| GET  | `/health` | Check backend status |
| POST | `/predict` | Get crop predictions |

### POST /predict

**Request body:**
```json
{
  "nitrogen": 50,
  "phosphorus": 45,
  "potassium": 40,
  "temperature": 25,
  "humidity": 65,
  "ph": 6.5,
  "rainfall": 120,
  "location": "Maharashtra, India"
}
```

**Response:**
```json
{
  "success": true,
  "predictions": [
    { "name": "Rice", "confidence": 91.5 },
    { "name": "Wheat", "confidence": 78.2 },
    { "name": "Maize", "confidence": 64.1 }
  ],
  "input": { ... }
}
```

---

## 🎨 Features

- **Splash / Login / Signup** — Auth flow with localStorage persistence
- **Dashboard** — Dynamic stats, weather widget, analytics charts
- **Crop Recommendation** — Sliders for NPK, climate params → ML prediction
- **Results** — Top 3 crops with confidence scores, fertilizer & pesticide guides
- **Weather Forecast** — Current & 7-day forecast
- **Soil Tips** — AI-powered soil health recommendations
- **Government Policies** — Agricultural scheme database
- **Community** — Farmer forum
- **History** — Past predictions log
- **Profile** — User settings

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React 18, Vite 6, Tailwind CSS 4, Framer Motion |
| UI Components | Radix UI, shadcn/ui, Lucide icons |
| Backend | Python Flask 3.1, Flask-CORS |
| ML | scikit-learn RandomForestClassifier |
| State | React Context + sessionStorage |

---
![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn)
![React](https://img.shields.io/badge/React-Frontend-blue?logo=react)

## 📝 Notes

- The frontend gracefully falls back to demo data if the backend is offline
- CORS is configured for `localhost:5173` and `localhost:3000`
- No database required — auth state uses localStorage
