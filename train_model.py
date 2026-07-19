"""
train_model.py — Train and save crop recommendation model.
Run this once:  python train_model.py
It generates models/smart_crop_model.pkl and models/label_encoder.pkl
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ─── Synthetic training data based on agricultural domain knowledge ──────────
CROP_DATA = {
    'Rice':        [(80, 40, 40, 25, 85, 6.5, 200), (100, 55, 44, 28, 82, 6.2, 250), (60, 35, 30, 24, 88, 6.8, 180)],
    'Wheat':       [(80, 45, 40, 20, 65, 6.5, 70),  (100, 60, 50, 22, 68, 6.8, 80),  (70, 40, 35, 18, 60, 7.0, 65)],
    'Maize':       [(80, 45, 35, 28, 65, 6.5, 80),  (100, 55, 45, 30, 70, 6.8, 90),  (70, 40, 30, 26, 60, 6.2, 75)],
    'Chickpea':    [(20, 55, 40, 20, 45, 7.0, 60),  (30, 60, 45, 22, 50, 7.2, 65),   (15, 50, 35, 18, 40, 6.8, 55)],
    'Lentil':      [(18, 58, 38, 22, 42, 6.8, 55),  (22, 62, 40, 20, 45, 7.0, 60),   (15, 52, 35, 18, 38, 6.5, 50)],
    'Pomegranate': [(18, 18, 20, 32, 45, 6.5, 90),  (22, 22, 25, 35, 50, 6.8, 100),  (15, 15, 18, 30, 42, 6.2, 80)],
    'Banana':      [(80, 55, 65, 28, 82, 6.2, 180), (100, 60, 70, 30, 85, 6.5, 200), (70, 50, 60, 27, 80, 6.0, 160)],
    'Mango':       [(15, 15, 40, 32, 55, 6.5, 100), (20, 18, 45, 35, 60, 6.8, 120),  (12, 12, 35, 30, 52, 6.2, 90)],
    'Grapes':      [(20, 125, 200, 25, 65, 6.5, 80),(25, 130, 210, 28, 70, 6.8, 90), (18, 120, 190, 22, 60, 6.2, 70)],
    'Watermelon':  [(80, 45, 50, 32, 65, 6.5, 60),  (100, 55, 60, 35, 70, 6.8, 70),  (70, 40, 45, 30, 60, 6.2, 55)],
    'Muskmelon':   [(80, 48, 50, 32, 65, 6.5, 55),  (100, 58, 60, 35, 70, 6.8, 65),  (70, 42, 45, 30, 60, 6.2, 50)],
    'Apple':       [(20, 125, 200, 12, 65, 6.0, 150),(25, 130, 210, 15, 70, 6.2, 160),(18, 120, 190, 10, 60, 5.8, 140)],
    'Orange':      [(20, 15, 10, 28, 60, 6.0, 100), (25, 18, 12, 30, 65, 6.2, 110),  (18, 12, 8, 26, 55, 5.8, 90)],
    'Papaya':      [(48, 55, 48, 32, 75, 6.8, 150), (55, 60, 55, 35, 80, 7.0, 170),  (42, 50, 42, 30, 72, 6.5, 140)],
    'Coconut':     [(20, 10, 30, 30, 80, 6.5, 200), (25, 12, 35, 32, 85, 6.8, 220),  (18, 8, 28, 28, 78, 6.2, 180)],
    'Cotton':      [(100, 45, 50, 30, 65, 6.5, 100),(120, 55, 60, 32, 70, 6.8, 120), (90, 40, 45, 28, 60, 6.2, 90)],
    'Jute':        [(78, 45, 40, 30, 82, 6.5, 180), (90, 55, 50, 32, 85, 6.8, 200),  (70, 40, 35, 28, 80, 6.2, 160)],
    'Coffee':      [(100, 28, 30, 22, 80, 6.0, 200),(120, 32, 35, 25, 85, 6.2, 220), (90, 25, 28, 20, 78, 5.8, 180)],
    'Kidneybeans': [(20, 65, 20, 22, 65, 6.5, 100), (25, 70, 25, 24, 70, 6.8, 110),  (18, 60, 18, 20, 60, 6.2, 90)],
    'Pigeonpeas':  [(20, 62, 20, 30, 45, 6.5, 100), (25, 68, 25, 32, 50, 6.8, 110),  (18, 58, 18, 28, 42, 6.2, 90)],
    'Mothbeans':   [(20, 48, 20, 32, 42, 7.0, 50),  (25, 52, 25, 35, 45, 7.2, 55),   (18, 44, 18, 30, 38, 6.8, 45)],
    'Mungbean':    [(20, 48, 20, 28, 65, 6.5, 100), (25, 52, 25, 30, 70, 6.8, 110),  (18, 44, 18, 26, 60, 6.2, 90)],
    'Blackgram':   [(40, 68, 38, 30, 65, 7.0, 100), (45, 72, 42, 32, 70, 7.2, 110),  (38, 65, 35, 28, 60, 6.8, 90)],
}

rows, labels = [], []
for crop, samples in CROP_DATA.items():
    for s in samples:
        for _ in range(30):   # augment with small noise
            noise = np.random.normal(0, 0.05, 7)
            augmented = np.array(s) * (1 + noise)
            rows.append(augmented.tolist())
            labels.append(crop)

df = pd.DataFrame(rows, columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
df['label'] = labels

le = LabelEncoder()
y = le.fit_transform(df['label'])
X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=15)
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"Model accuracy: {acc * 100:.1f}%")

os.makedirs('models', exist_ok=True)

with open('models/smart_crop_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('models/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

with open('models/soil_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)   # reuse label encoder as placeholder

print("✅ Models saved to models/")
print(f"   - smart_crop_model.pkl")
print(f"   - label_encoder.pkl")
print(f"   - soil_encoder.pkl")
print(f"\nCrops supported: {list(le.classes_)}")
