# ================================
# app.py - Flask Backend
# ================================

from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

app = Flask(__name__)

# ---- Load all saved models and encoders ----
with open('models/best_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('models/label_encoders.pkl', 'rb') as f:
    label_encoders = pickle.load(f)

with open('models/target_encoder.pkl', 'rb') as f:
    target_encoder = pickle.load(f)

with open('models/best_model_name.txt', 'r') as f:
    best_model_name = f.read()

print(f"✅ Loaded model: {best_model_name}")

# ---- Home Route ----
@app.route('/')
def home():
    return render_template('index.html')

# ---- Prediction Route ----
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        # Extract all features in correct order
        features = [
            int(data['age']),
            label_encoders['gender'].transform([data['gender']])[0],
            float(data['study_hours_per_day']),
            float(data['social_media_hours']),
            float(data['netflix_hours']),
            label_encoders['part_time_job'].transform([data['part_time_job']])[0],
            float(data['attendance_percentage']),
            float(data['sleep_hours']),
            label_encoders['diet_quality'].transform([data['diet_quality']])[0],
            int(data['exercise_frequency']),
            label_encoders['parental_education_level'].transform([data['parental_education_level']])[0],
            label_encoders['internet_quality'].transform([data['internet_quality']])[0],
            int(data['mental_health_rating']),
            label_encoders['extracurricular_participation'].transform([data['extracurricular_participation']])[0],
        ]

        input_array = np.array(features).reshape(1, -1)

        # Scale input (Logistic Regression needs scaled data)
        input_scaled = scaler.transform(input_array)

        # Predict
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        confidence = round(float(max(probabilities)) * 100, 2)
        result = target_encoder.inverse_transform([prediction])[0]

        # All class probabilities
        class_probs = {
            target_encoder.classes_[i]: round(float(p) * 100, 2)
            for i, p in enumerate(probabilities)
        }

        return jsonify({
            'prediction': result,
            'confidence': confidence,
            'probabilities': class_probs,
            'model_used': best_model_name
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)