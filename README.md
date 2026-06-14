# CrimeScope AI — Flask Web Application

A full-stack crime prediction and explainability web app built with Flask, SQLite3, Random Forest, and SHAP.

## Project Structure

```
crime_app/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── models/
│   ├── chicago_rf_model.joblib        # Trained Chicago RF model
│   ├── chicago_label_encoder.joblib   # Chicago label encoder
│   └── India_NCRB_rf_model.joblib     # Trained India NCRB RF model
├── static/
│   ├── css/main.css        # Dark cyberpunk-noir theme
│   ├── js/main.js          # Frontend interactions
│   └── img/                # SHAP plot images
└── templates/
    ├── base.html           # Shared navbar/footer layout
    ├── landing.html        # Home/Hero page
    ├── login.html          # User login
    ├── register.html       # User registration
    ├── info.html           # Project documentation
    ├── dashboard.html      # User dashboard
    ├── analytics.html      # Prediction analytics + charts
    └── predict.html        # Crime prediction form
```

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app (DB auto-initializes)
python app.py

# 3. Open in browser
http://localhost:5000
```

## Pages

| Route        | Description                              |
|--------------|------------------------------------------|
| `/`          | Landing page with hero + feature overview |
| `/login`     | Login with username + password           |
| `/register`  | Create new account                       |
| `/info`      | Project docs, pipeline, SHAP insights   |
| `/dashboard` | User dashboard with stats + system status|
| `/analytics` | Chart.js charts + full prediction history|
| `/predict`   | Run Chicago or India NCRB predictions   |

## Datasets & Models

### Chicago PD
- 100K samples from Chicago Crimes 2001–Present
- 11 features: hour, month, is_weekend, lat, lon, beat, district, ward, community_area, location_encoded, domestic_encoded
- Predicts: Top 3 crime types (THEFT, BATTERY, CRIMINAL DAMAGE)

### India NCRB
- District-wise IPC crimes 2001–2012
- 3 features: state_encoded, district_encoded, year
- 28 IPC crimes grouped into 4 macro-categories
- Predicts: VIOLENT / PROPERTY / WHITE_COLLAR / CRIMES_AGAINST_WOMEN

## Notes
- Models were trained on scikit-learn 1.4.1 — a version warning may appear on newer sklearn
- SQLite3 database (`crime_app.db`) is auto-created on first run
- All prediction history is stored per user in the database
