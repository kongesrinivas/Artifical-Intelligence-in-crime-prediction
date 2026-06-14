"""
Crime Prediction & XAI Flask Application
Datasets: Chicago Crime & India NCRB Crime
"""

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import sqlite3
import hashlib
import os
import joblib
import numpy as np
from functools import wraps
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'crime_xai_secret_2024'

DB_PATH = 'crime_app.db'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── DB SETUP ──────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        dataset TEXT,
        inputs TEXT,
        result TEXT,
        confidence REAL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(user_id) REFERENCES users(id)
    )''')
    conn.commit()
    conn.close()

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

# ─── LOAD MODELS ───────────────────────────────────────────────────────────────
try:
    chicago_model = joblib.load(os.path.join(BASE_DIR, 'models/chicago_rf_model.joblib'))
    chicago_le = joblib.load(os.path.join(BASE_DIR, 'models/chicago_label_encoder.joblib'))
    CHICAGO_OK = True
except Exception as e:
    print(f"Chicago model load error: {e}")
    CHICAGO_OK = False

try:
    india_model = joblib.load(os.path.join(BASE_DIR, 'models/India_NCRB_rf_model.joblib'))
    INDIA_OK = True
    INDIA_LABELS = ['CRIMES_AGAINST_WOMEN', 'PROPERTY_CRIMES', 'VIOLENT_CRIMES', 'WHITE_COLLAR_CRIMES']
except Exception as e:
    print(f"India model load error: {e}")
    INDIA_OK = False

# ─── AUTH DECORATOR ────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

# ─── ROUTES ────────────────────────────────────────────────────────────────────
@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        conn = get_db()
        user = conn.execute('SELECT * FROM users WHERE username=? AND password=?',
                            (username, hash_pw(password))).fetchone()
        conn.close()
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash(f'Welcome back, {user["username"]}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials. Please try again.', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm', '')
        if password != confirm:
            flash('Passwords do not match.', 'error')
            return render_template('register.html')
        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'error')
            return render_template('register.html')
        try:
            conn = get_db()
            conn.execute('INSERT INTO users (username, email, password) VALUES (?,?,?)',
                         (username, email, hash_pw(password)))
            conn.commit()
            conn.close()
            flash('Account created successfully! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists.', 'error')
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('landing'))

@app.route('/dashboard')
@login_required
def dashboard():
    conn = get_db()
    recent = conn.execute(
        'SELECT * FROM predictions WHERE user_id=? ORDER BY created_at DESC LIMIT 5',
        (session['user_id'],)).fetchall()
    total = conn.execute('SELECT COUNT(*) as cnt FROM predictions WHERE user_id=?',
                         (session['user_id'],)).fetchone()['cnt']
    conn.close()
    return render_template('dashboard.html', recent=recent, total=total)

@app.route('/info')
def info():
    return render_template('info.html')

@app.route('/analytics')
@login_required
def analytics():
    conn = get_db()
    all_preds = conn.execute(
        'SELECT dataset, result, created_at FROM predictions WHERE user_id=?',
        (session['user_id'],)).fetchall()
    conn.close()
    return render_template('analytics.html', predictions=all_preds)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    result = None
    if request.method == 'POST':
        dataset = request.form.get('dataset')

        if dataset == 'chicago' and CHICAGO_OK:
            try:
                hour = int(request.form.get('hour', 12))
                month = int(request.form.get('month', 6))
                is_weekend = int(request.form.get('is_weekend', 0))
                latitude = float(request.form.get('latitude', 41.85))
                longitude = float(request.form.get('longitude', -87.65))
                beat = int(request.form.get('beat', 800))
                district = int(request.form.get('district', 8))
                ward = int(request.form.get('ward', 11))
                community_area = int(request.form.get('community_area', 23))
                location_encoded = int(request.form.get('location_encoded', 98))
                domestic_encoded = int(request.form.get('domestic_encoded', 0))

                X = np.array([[hour, month, is_weekend, latitude, longitude,
                               beat, district, ward, community_area,
                               location_encoded, domestic_encoded]])
                proba = chicago_model.predict_proba(X)[0]
                pred_idx = np.argmax(proba)
                pred_label = chicago_le.inverse_transform([pred_idx])[0]
                confidence = float(proba[pred_idx]) * 100

                result = {
                    'label': pred_label,
                    'confidence': round(confidence, 2),
                    'dataset': 'Chicago',
                    'all_probs': {chicago_le.inverse_transform([i])[0]: round(float(p)*100, 2)
                                  for i, p in enumerate(proba)}
                }
                inputs_str = f"hour={hour}, month={month}, lat={latitude}, lon={longitude}, beat={beat}"
                conn = get_db()
                conn.execute('INSERT INTO predictions (user_id, dataset, inputs, result, confidence) VALUES (?,?,?,?,?)',
                             (session['user_id'], 'Chicago', inputs_str, pred_label, confidence))
                conn.commit()
                conn.close()
            except Exception as e:
                flash(f'Prediction error: {e}', 'error')

        elif dataset == 'india' and INDIA_OK:
            try:
                state_encoded = int(request.form.get('state_encoded', 15))
                district_encoded = int(request.form.get('district_encoded', 80))
                year = int(request.form.get('year', 2010))

                X = np.array([[state_encoded, district_encoded, year]])
                proba = india_model.predict_proba(X)[0]
                pred_idx = np.argmax(proba)
                
                # Map index to label safely
                n_classes = len(proba)
                label_map = INDIA_LABELS[:n_classes]
                pred_label = label_map[pred_idx] if pred_idx < len(label_map) else f'CLASS_{pred_idx}'
                confidence = float(proba[pred_idx]) * 100

                result = {
                    'label': pred_label.replace('_', ' ').title(),
                    'confidence': round(confidence, 2),
                    'dataset': 'India NCRB',
                    'all_probs': {label_map[i].replace('_', ' ').title(): round(float(p)*100, 2)
                                  for i, p in enumerate(proba) if i < len(label_map)}
                }
                inputs_str = f"state={state_encoded}, district={district_encoded}, year={year}"
                conn = get_db()
                conn.execute('INSERT INTO predictions (user_id, dataset, inputs, result, confidence) VALUES (?,?,?,?,?)',
                             (session['user_id'], 'India NCRB', inputs_str, pred_label, confidence))
                conn.commit()
                conn.close()
            except Exception as e:
                flash(f'Prediction error: {e}', 'error')

    return render_template('predict.html', result=result,
                           chicago_ok=CHICAGO_OK, india_ok=INDIA_OK)

# ─── API ENDPOINT ──────────────────────────────────────────────────────────────
@app.route('/api/stats')
@login_required
def api_stats():
    conn = get_db()
    rows = conn.execute(
        'SELECT dataset, result, confidence FROM predictions WHERE user_id=?',
        (session['user_id'],)).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.template_filter('reverse')
def reverse_filter(lst):
    return list(reversed(lst))

import json as _json
@app.template_filter('tojson')
def tojson_filter(value):
    v = list(value) if hasattr(value, '__iter__') and not isinstance(value, (str, dict)) else value
    return _json.dumps(v)

if __name__ == '__main__':
    init_db()
    app.run(debug=True, port=5000)
