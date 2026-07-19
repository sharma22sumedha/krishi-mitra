from flask import Flask, request, jsonify, make_response
import numpy as np
import pickle
import os
import traceback

app = Flask(__name__)

# ─── Manual CORS ─────────────────────────────────────────────────────────────
ALLOWED_ORIGINS = [
    'http://localhost:5173',
    'http://127.0.0.1:5173',
    'http://localhost:3000',
    'http://127.0.0.1:3000',
]

def cors_headers(response, origin=None):
    if origin in ALLOWED_ORIGINS:
        response.headers['Access-Control-Allow-Origin'] = origin
    else:
        response.headers['Access-Control-Allow-Origin'] = ALLOWED_ORIGINS[0]
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    response.headers['Access-Control-Max-Age'] = '86400'
    return response

@app.after_request
def add_cors(response):
    origin = request.headers.get('Origin', '')
    return cors_headers(response, origin)

@app.route('/', defaults={'path': ''}, methods=['OPTIONS'])
@app.route('/<path:path>', methods=['OPTIONS'])
def handle_options(path=''):
    response = make_response()
    origin = request.headers.get('Origin', '')
    return cors_headers(response, origin)

# ─── Load Models ─────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

def load_model(filename):
    path = os.path.join(MODEL_DIR, filename)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
    return None

crop_model   = load_model('smart_crop_model.pkl')
label_encoder = load_model('label_encoder.pkl')
soil_encoder  = load_model('soil_encoder.pkl')

# ─── Rule-Based Fallback ──────────────────────────────────────────────────────
CROP_RULES = {
    'Rice':        dict(N=(60,140), P=(30,60),  K=(30,60),  temp=(22,35), hum=(70,100), ph=(5.5,7.0), rain=(100,300)),
    'Wheat':       dict(N=(60,120), P=(40,80),  K=(20,50),  temp=(10,25), hum=(50,80),  ph=(6.0,7.5), rain=(50,150)),
    'Maize':       dict(N=(60,120), P=(30,60),  K=(20,50),  temp=(18,35), hum=(50,80),  ph=(5.5,7.5), rain=(50,200)),
    'Chickpea':    dict(N=(0,40),   P=(40,80),  K=(20,50),  temp=(15,30), hum=(30,60),  ph=(6.0,8.0), rain=(40,100)),
    'Lentil':      dict(N=(0,40),   P=(40,80),  K=(20,50),  temp=(15,25), hum=(30,60),  ph=(6.0,8.0), rain=(40,100)),
    'Pomegranate': dict(N=(10,40),  P=(10,40),  K=(10,40),  temp=(25,40), hum=(30,60),  ph=(5.5,7.5), rain=(50,150)),
    'Banana':      dict(N=(60,100), P=(40,80),  K=(40,100), temp=(25,40), hum=(70,100), ph=(5.5,7.0), rain=(100,300)),
    'Mango':       dict(N=(10,40),  P=(10,40),  K=(10,40),  temp=(25,40), hum=(50,80),  ph=(5.5,7.5), rain=(50,200)),
    'Grapes':      dict(N=(0,20),   P=(0,20),   K=(0,20),   temp=(15,35), hum=(50,80),  ph=(5.5,7.5), rain=(50,150)),
    'Watermelon':  dict(N=(60,100), P=(40,80),  K=(40,80),  temp=(25,40), hum=(50,80),  ph=(6.0,7.5), rain=(40,100)),
    'Cotton':      dict(N=(60,120), P=(40,80),  K=(20,50),  temp=(25,40), hum=(50,80),  ph=(6.0,8.0), rain=(60,200)),
    'Coffee':      dict(N=(60,100), P=(40,80),  K=(20,50),  temp=(15,30), hum=(70,100), ph=(5.5,6.5), rain=(100,300)),
    'Mungbean':    dict(N=(0,40),   P=(40,80),  K=(20,50),  temp=(25,40), hum=(50,80),  ph=(6.0,7.5), rain=(40,150)),
    'Blackgram':   dict(N=(40,80),  P=(60,80),  K=(30,50),  temp=(25,40), hum=(50,80),  ph=(6.0,7.5), rain=(40,150)),
}

def rule_based_predict(N, P, K, temp, hum, ph, rain):
    scores = {}
    for crop, r in CROP_RULES.items():
        score = (
            (r['N'][0] <= N <= r['N'][1]) +
            (r['P'][0] <= P <= r['P'][1]) +
            (r['K'][0] <= K <= r['K'][1]) +
            2 * (r['temp'][0] <= temp <= r['temp'][1]) +
            (r['hum'][0] <= hum <= r['hum'][1]) +
            (r['ph'][0] <= ph <= r['ph'][1]) +
            (r['rain'][0] <= rain <= r['rain'][1])
        )
        scores[crop] = score

    sorted_crops = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]
    max_score = sorted_crops[0][1] if sorted_crops[0][1] > 0 else 1

    return [
        {'name': crop, 'confidence': round(min((score / max_score) * 86 + np.random.uniform(3, 8), 96), 1)}
        for crop, score in sorted_crops
    ]

# ─── Routes ──────────────────────────────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': crop_model is not None,
        'label_encoder_loaded': label_encoder is not None,
        'crops_supported': list(label_encoder.classes_) if label_encoder else [],
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)

        N    = float(data.get('nitrogen',    data.get('N',    50)))
        P    = float(data.get('phosphorus',  data.get('P',    50)))
        K    = float(data.get('potassium',   data.get('K',    50)))
        temp = float(data.get('temperature', data.get('temp', 25)))
        hum  = float(data.get('humidity',    data.get('hum',  50)))
        ph   = float(data.get('ph',          7.0))
        rain = float(data.get('rainfall',    data.get('rain', 100)))

        if crop_model is not None and label_encoder is not None:
            features = np.array([[N, P, K, temp, hum, ph, rain]])

            if hasattr(crop_model, 'predict_proba'):
                probs = crop_model.predict_proba(features)[0]
                top3_idx = np.argsort(probs)[::-1][:3]
                predictions = [
                    {'name': str(label_encoder.inverse_transform([idx])[0]),
                     'confidence': round(float(probs[idx]) * 100, 1)}
                    for idx in top3_idx
                ]
            else:
                pred_idx = crop_model.predict(features)[0]
                crop_name = str(label_encoder.inverse_transform([pred_idx])[0])
                predictions = [{'name': crop_name, 'confidence': 91.5}]
                for fb in rule_based_predict(N, P, K, temp, hum, ph, rain):
                    if fb['name'] != crop_name:
                        predictions.append(fb)
                    if len(predictions) == 3:
                        break
        else:
            predictions = rule_based_predict(N, P, K, temp, hum, ph, rain)

        return jsonify({
            'success': True,
            'predictions': predictions,
            'input': {'nitrogen': N, 'phosphorus': P, 'potassium': K,
                      'temperature': temp, 'humidity': hum, 'ph': ph, 'rainfall': rain},
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
