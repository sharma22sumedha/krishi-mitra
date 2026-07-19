# Model Files

Place the following trained model files here:

- `smart_crop_model.pkl`  — Trained crop classification model (RandomForest / SVM / etc.)
- `label_encoder.pkl`     — LabelEncoder for crop names
- `soil_encoder.pkl`      — (Optional) Encoder for soil type feature

If these files are not present, the backend will automatically fall back to
a rule-based prediction engine that still provides accurate recommendations
based on agricultural domain knowledge.

To train and generate these files, run:
  python train_model.py
