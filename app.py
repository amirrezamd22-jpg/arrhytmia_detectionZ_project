
from pathlib import Path
import json

import numpy as np
import joblib

from flask import Flask, render_template, request, jsonify

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "arrhythmia_rf.joblib"
METRICS_PATH = BASE / "reports" / "metrics.json"

app = Flask(__name__)

LABELS = {
    0: "ضربان طبیعی (Normal)",
    1: "ضربان غیرطبیعی (Abnormal)"
}

def load_metrics():
    if METRICS_PATH.exists():
        try:
            return json.loads(
                METRICS_PATH.read_text(encoding="utf-8")
            )
        except Exception:
            return {}
    return {}

@app.route("/")
def index():
    return render_template(
        "index.html",
        trained=MODEL_PATH.exists(),
        metrics=load_metrics()
    )

@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_PATH.exists():
        return jsonify({
            "error": "مدل آموزش‌دیده پیدا نشد."
        }), 400

    try:
        data = request.get_json(force=True)
        values = np.asarray(
            data.get("values", []),
            dtype=np.float32
        )

        if values.shape != (187,):
            raise ValueError(
                "ورودی باید دقیقاً ۱۸۷ مقدار داشته باشد."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "مقادیر ورودی باید عددی و معتبر باشند."
            )

        # همان نرمال‌سازی مرحله آموزش
        values = values - np.mean(values)
        std = np.std(values)

        if std > 0:
            values = values / std

        model = joblib.load(MODEL_PATH)
        prediction = int(
            model.predict(values.reshape(1, -1))[0]
        )

        probabilities = model.predict_proba(
            values.reshape(1, -1)
        )[0]

        result = {
            "label": LABELS.get(
                prediction, "نامشخص"
            ),
            "confidence": round(
                float(probabilities.max()) * 100, 1
            ),
            "probabilities": [
                {
                    "label": LABELS.get(int(cls), str(cls)),
                    "value": round(float(prob) * 100, 1)
                }
                for cls, prob in zip(
                    model.classes_, probabilities
                )
            ],
            "note": (
                "این نتیجه صرفاً آموزشی است و "
                "برای تشخیص پزشکی کاربرد ندارد."
            )
        }

        return jsonify(result)

    except Exception as error:
        return jsonify({
            "error": str(error)
        }), 400


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
