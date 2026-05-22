# AgriSense Pro — Enhanced Edition

AI-powered crop recommendation platform with full authentication, live weather, and admin control panel.

## What's New

### ✅ User Authentication
- **Register** with: First Name, Last Name, Gmail, Phone Number, Location
- **Login** (User & Admin) with email + password
- Session persistence (auto-login on revisit)
- Account suspension by admin

### ✅ Weather Integration (Open-Meteo — 100% FREE, no API key)
- Live temperature, humidity, precipitation, wind speed, cloud cover, UV index, sunshine hours
- City search or GPS auto-detect
- **Auto-fill** weather data into crop predictor sliders
- Crop suitability based on current weather
- Agricultural notes per parameter (good/warn/bad)

### ✅ Admin Panel (full control)
- **User Management** — View, Add, Edit, Delete, Suspend users
- **All Predictions** — View and delete any prediction from any user
- **Reports** — AI-generated executive summaries, saved report history, CSV exports
- **Platform Settings** — Toggle registration, AI insights, maintenance mode
- Admin sees stats across ALL users; regular users see only their own data

### ✅ Crop Prediction
- Enter N, P, K (soil nutrients) + soil pH
- Weather data auto-fills Temperature, Humidity, Rainfall
- AI-powered recommendation with top-3 candidates
- Claude AI agronomic insight per prediction
- Auto-save to personal history

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Start server (serves both API and frontend)
python app.py

# Open in browser
http://localhost:5000
```

## Standalone (No Backend)
Open `index.html` directly in browser — all data stored in browser localStorage.

---

## Default Admin Account
- **Email:** admin@agrisense.io
- **Password:** Admin@123

---

## Weather API
Uses **Open-Meteo** (https://open-meteo.com):
- Completely free, no API key needed
- High accuracy (European Centre for Medium-Range Weather Forecasts model)
- Covers worldwide locations
- Parameters: temperature, humidity, precipitation, wind, UV index, sunshine, cloud cover, pressure

---

## Architecture

```
AgriSense-Pro-Enhanced/
├── index.html          ← Full frontend SPA (works standalone too)
├── app.py              ← Flask REST API backend with auth
├── requirements.txt
└── agrisense_db.json   ← Auto-created JSON database
```

## Tech Stack
- **Frontend:** Vanilla JS SPA, Chart.js, Open-Meteo Weather API
- **Backend:** Flask REST API, JSON persistence
- **ML:** Rule-based nearest-neighbor crop predictor (14 crops)
- **AI:** Anthropic Claude API for agronomic insights & reports
- **Weather:** Open-Meteo API (free, no key)

---

## 🆕 JACOB AI Update — New Modules

### ✅ Soil Analysis
- Enter N, P, K, pH, organic matter, soil type, location
- AI generates full soil health report with fertilizer recommendations
- Visual nutrient health gauges (N/P/K bars with deficiency/excess alerts)

### ✅ Disease Detection
- Select crop + describe symptoms (text-based)
- AI diagnoses disease (fungal/bacterial/viral/pest/nutrient deficiency)
- Returns disease name, treatment, prevention, when to call an expert

### ✅ Smart Irrigation
- Inputs: crop, growth stage, soil type, area, temperature, recent rainfall, method
- AI generates a full weekly irrigation schedule (Mon–Sun)
- Auto-fills temperature/rainfall from live weather data
- Water conservation tips panel

### ✅ Yield Predictor
- District-wise yield prediction for 15 Indian states, 10 crops
- Inputs: state, district, crop, season (Kharif/Rabi/Zaid), rainfall, temp, fertilizer, irrigation
- AI returns: predicted yield range, yield category, limiting factors, market insight
- Reference table of national average yields

### ✅ Data Sources
- 8 curated agriculture AI datasets (data.gov.in, IMD, Kaggle, FAO, ICAR, Google Earth Engine, PlantVillage, Soil Health Portal)
- Student project recommendations table with ML models and difficulty ratings
