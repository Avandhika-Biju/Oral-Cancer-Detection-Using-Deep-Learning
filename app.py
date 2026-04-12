import os, io, base64
from flask import Flask, request, jsonify, render_template
from PIL import Image
import numpy as np

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

MODEL      = None
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'MobileNetV2_best.keras')

# ── Model loading ─────────────────────────────────────────────────────────────
def load_model():
    global MODEL
    if MODEL is None:
        try:
            import tensorflow as tf
            MODEL = tf.keras.models.load_model(MODEL_PATH)
            print(f"[OK]  Model loaded → {MODEL_PATH}")
        except Exception as e:
            print(f"[ERR] Model load failed: {e}")
    return MODEL

# ── Image preprocessing (must match training pipeline) ────────────────────────
def preprocess(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    img = img.resize((224, 224), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0   # same normalisation as training
    return np.expand_dims(arr, axis=0)               # shape (1, 224, 224, 3)

# ── Recommendation logic ───────────────────────────────────────────────────────
def get_recommendation(cancer_prob):
    if cancer_prob >= 0.80:
        return {
            'urgency': 'critical',
            'action' : 'Immediate Specialist Referral Required',
            'detail' : (
                'High probability of malignancy detected. The patient should be '
                'referred immediately for biopsy and oncology consultation. '
                'Do not delay — early intervention significantly improves prognosis.'
            )
        }
    elif cancer_prob >= 0.60:
        return {
            'urgency': 'high',
            'action' : 'Urgent Follow-up & Biopsy Advised',
            'detail' : (
                'Moderately high cancer indicators present. Schedule a biopsy '
                'and specialist review within the next 7–10 days. '
                'Close clinical monitoring is essential.'
            )
        }
    elif cancer_prob >= 0.40:
        return {
            'urgency': 'moderate',
            'action' : 'Close Monitoring Recommended',
            'detail' : (
                'Equivocal findings — lesion characteristics warrant close observation. '
                'Re-examine within 2–3 weeks and consider biopsy if any progression noted.'
            )
        }
    elif cancer_prob >= 0.20:
        return {
            'urgency': 'low',
            'action' : 'Routine Follow-up in 4–6 Weeks',
            'detail' : (
                'Low-level indicators present but unlikely malignancy. '
                'Continue standard oral health monitoring and advise the patient '
                'to report any changes promptly.'
            )
        }
    else:
        return {
            'urgency': 'clear',
            'action' : 'No Significant Indicators — Continue Routine Care',
            'detail' : (
                'No significant malignancy markers detected. '
                'Maintain standard preventive dental care and annual screening protocol.'
            )
        }

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided.'}), 400

    file      = request.files['image']
    img_bytes = file.read()

    model = load_model()
    if model is None:
        return jsonify({
            'error': 'Model file not found. Place MobileNetV2_best.keras in the same folder as app.py.'
        }), 500

    # Predict
    arr         = preprocess(img_bytes)
    raw_pred    = float(model.predict(arr, verbose=0)[0][0])

    # Sigmoid output: 0 → Benign (No Cancer) | 1 → Malignant (Cancer)
    cancer_prob  = round(raw_pred * 100, 1)
    no_cancer_prob = round((1.0 - raw_pred) * 100, 1)
    is_cancer    = raw_pred >= 0.5
    confidence   = cancer_prob if is_cancer else no_cancer_prob

    # Risk tier
    if raw_pred >= 0.80:
        risk = 'Critical'
    elif raw_pred >= 0.60:
        risk = 'High'
    elif raw_pred >= 0.40:
        risk = 'Moderate'
    elif raw_pred >= 0.20:
        risk = 'Low'
    else:
        risk = 'Minimal'

    # Encode image for display
    b64 = base64.b64encode(img_bytes).decode()
    img_src = f'data:{file.content_type or "image/jpeg"};base64,{b64}'

    return jsonify({
        'label'          : 'Cancer Detected' if is_cancer else 'No Cancer Detected',
        'is_cancer'      : is_cancer,
        'cancer_prob'    : cancer_prob,
        'no_cancer_prob' : no_cancer_prob,
        'confidence'     : confidence,
        'risk'           : risk,
        'recommendation' : get_recommendation(raw_pred),
        'image_src'      : img_src,
    })


if __name__ == '__main__':
    print("──────────────────────────────────────")
    print("  OralGuard  |  Starting up …")
    print("──────────────────────────────────────")
    load_model()
    print("  Open http://localhost:5000")
    print("──────────────────────────────────────")
    app.run(host='0.0.0.0', port=5000, debug=False)