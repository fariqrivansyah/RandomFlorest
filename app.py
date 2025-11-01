from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model dan urutan fitur
model = joblib.load("model.pkl")  # atau model_b.pkl, tergantung mana yang terbaik
feature_order = joblib.load("feature_order.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil nilai fitur sesuai urutan
        features = []
        for f in feature_order:
            val = request.form.get(f)
            if val is None or val.strip() == '':
                return render_template('index.html', result=f"⚠️ Field '{f}' belum diisi.")
            features.append(float(val))

        # Konversi ke array numpy
        X = np.array([features])

        # Prediksi model
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0][1] if hasattr(model, "predict_proba") else None

        # Interpretasi hasil
        label = "⚠️ POTENSI PENYAKIT JANTUNG" if pred == 1 else "✅ TIDAK BERISIKO"

        # Format probabilitas jika tersedia
        proba_str = f"{round(proba * 100, 2)}%" if proba is not None else "N/A"

        return render_template('index.html', result=label, proba=proba_str)

    except Exception as e:
        return render_template('index.html', result=f"Terjadi error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
