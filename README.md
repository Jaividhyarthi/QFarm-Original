# Q-Farm: AI + Quantum Smart Crop Advisory System

Precision agriculture platform combining **machine learning** crop recommendations with **quantum-inspired optimization** for irrigation scheduling and fertilizer planning.

## Features

- **AI Crop Recommendation** — RandomForest model (94.8% accuracy) trained on 960 samples across 12 Indian crops
- **Soil Health Scoring** — NPK and pH analysis with visual gauges
- **Quantum Irrigation Optimizer** — 6-variable QUBO solved via QAOA (Qiskit) or Simulated Annealing
- **Fertilizer Mix Optimizer** — Budget-constrained NPK mix optimization using common Indian fertilizers
- **Context-Aware Advisory** — Condition-specific farming advice (pest risk, nutrient deficiency, heat stress)
- **Firebase Authentication** — Email/password auth with session management
- **TerraForm Pro Theme** — Dark green earth-tone professional UI

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Flask + Jinja2, DM Sans/DM Serif Display, Custom CSS |
| Backend | Python/Flask, Firebase Auth (REST API) |
| AI/ML | scikit-learn RandomForest, StandardScaler, LabelEncoder |
| Quantum | Qiskit QAOA (optional), Simulated Annealing (default) |
| Deployment | Railway, Gunicorn |

## Setup

### 1. Clone & Install

```bash
git clone https://github.com/Jaividhyarthi/Q-farm-Precision-farming.git
cd Q-farm-Precision-farming
pip install -r requirements.txt
```

### 2. Firebase Setup

1. Go to [Firebase Console](https://console.firebase.google.com/)
2. Create a project → Enable **Email/Password** authentication
3. Get your Web App config from Project Settings
4. Set environment variables:

```bash
export FIREBASE_API_KEY="your-api-key"
export FIREBASE_AUTH_DOMAIN="your-project.firebaseapp.com"
export FIREBASE_PROJECT_ID="your-project-id"
export SECRET_KEY="a-strong-random-secret"
```

### 3. Run Locally

```bash
python app.py
# Opens at http://localhost:5000
```

### 4. Deploy to Railway

1. Push to GitHub
2. Connect repo in [Railway](https://railway.app)
3. Add environment variables in Railway dashboard:
   - `FIREBASE_API_KEY`
   - `FIREBASE_AUTH_DOMAIN`
   - `FIREBASE_PROJECT_ID`
   - `SECRET_KEY`
4. Railway auto-detects `Procfile` and deploys

## Project Structure

```
├── app.py              # Flask routes & main application
├── ai_model.py         # CropRecommender ML model + advisory engine
├── quantum_opt.py      # QuantumFarmOptimizer (QAOA / Simulated Annealing)
├── auth.py             # Firebase REST API authentication
├── config.py           # Firebase & app configuration
├── dataset.csv         # 960-sample crop recommendation dataset
├── generate_dataset.py # Dataset generation script
├── requirements.txt    # Python dependencies
├── Procfile            # Railway/Heroku process definition
├── railway.toml        # Railway deployment config
├── templates/          # Jinja2 HTML templates
│   ├── base.html       # Layout with sidebar navigation
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── field_analysis.html
│   ├── advisory.html
│   └── quantum.html
└── static/
    ├── css/style.css   # TerraForm Pro theme
    └── js/app.js       # Client-side interactivity
```

## Quantum Optimization — Technical Details

The irrigation optimizer formulates the problem as a **QUBO**:

- **6 binary variables**: Morning/Evening irrigation slots across 3 days
- **Objective**: Maximize water efficiency (weighted by evaporation, humidity, temperature)
- **Constraint**: Total irrigations ≤ water budget
- **Quadratic penalty**: Consecutive irrigations penalized (waterlogging risk)

When **Qiskit** is installed, uses **QAOA** (p=2, COBYLA optimizer, StatevectorSampler).
When not available, uses **Simulated Annealing** (T₀=1.0, α=0.995, 2000 iterations) on the identical cost function.

Both solvers are clearly labeled in the UI — no misrepresentation.

## Optional: Enable Real Quantum Simulation

```bash
pip install qiskit qiskit-optimization qiskit-algorithms
```

The app auto-detects Qiskit and switches to QAOA solver.
