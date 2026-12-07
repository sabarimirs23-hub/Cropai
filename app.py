
import os, json, csv
from datetime import datetime
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image
import tensorflow as tf

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "model.keras")
LABELS_PATH = os.path.join(APP_DIR, "class_names.json")
UPLOAD_DIR = os.path.join(APP_DIR, "static", "uploads")
LOG_PATH = os.path.join(APP_DIR, "predictions.csv")
ALLOWED = {"png", "jpg", "jpeg", "webp"}
IMG_SIZE = (224, 224)  # Change this to the input size used when training your model.

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
os.makedirs(UPLOAD_DIR, exist_ok=True)

model = None
class_names = []
model_error = None
try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("model.keras is missing. Add your trained Keras model to this folder.")
    if not os.path.exists(LABELS_PATH):
        raise FileNotFoundError("class_names.json is missing. Add the class labels in training order.")
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH, encoding="utf-8") as f:
        class_names = json.load(f)
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("class_names.json must contain a non-empty JSON list.")
except Exception as exc:
    model_error = str(exc)

ADVICE = {
    "healthy": "The model classified this leaf as healthy. Continue regular monitoring and good crop care.",
    "tomato___early_blight": "Remove badly affected leaves where appropriate, avoid wetting foliage, improve airflow and seek local agricultural guidance.",
    "tomato___late_blight": "Separate affected plants where practical, avoid overhead watering and contact an agriculture expert promptly.",
    "tomato___leaf_mold": "Improve ventilation, avoid prolonged leaf wetness and ask an agriculture expert to confirm the diagnosis.",
    "potato___early_blight": "Monitor nearby plants, keep foliage as dry as practical and seek local agricultural advice.",
    "potato___late_blight": "Get prompt expert confirmation and follow locally approved disease-management guidance.",
}

def advice_for(label):
    key = label.lower().replace(" ", "_")
    for term, advice in ADVICE.items():
        if term in key:
            return advice
    return "Keep the plant under observation and consult a local agriculture expert before choosing any pesticide or treatment."

def predict_image(path):
    image = Image.open(path).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    probs = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
    order = np.argsort(probs)[::-1][:3]
    return [(class_names[int(i)], float(probs[int(i)])) for i in order]

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    image_url = None
    if request.method == "POST":
        if model is None:
            error = "The prediction model is not ready: " + (model_error or "Unknown model loading error")
        elif "leaf_image" not in request.files or not request.files["leaf_image"].filename:
            error = "Please choose a leaf image first."
        else:
            file = request.files["leaf_image"]
            ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
            if ext not in ALLOWED:
                error = "Please upload a JPG, JPEG, PNG or WEBP image."
            else:
                safe = secure_filename(file.filename)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = stamp + "_" + safe
                path = os.path.join(UPLOAD_DIR, filename)
                file.save(path)
                try:
                    predictions = predict_image(path)
                    label, confidence = predictions[0]
                    result = {
                        "label": label.replace("___", " — ").replace("_", " ").title(),
                        "confidence": round(confidence * 100, 2),
                        "top3": [{"label": n.replace("___", " — ").replace("_", " ").title(),
                                  "confidence": round(p * 100, 2)} for n, p in predictions],
                        "advice": advice_for(label)
                    }
                    if confidence < 0.60:
                        result["warning"] = "Low confidence: take a clearer photo or ask an agriculture expert to verify this result."
                    image_url = "/" + "static/uploads/" + filename
                    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"), safe, label, round(confidence*100,2)])
                except Exception as exc:
                    error = "Could not analyse this image: " + str(exc)
    return render_template("index.html", result=result, error=error, image_url=image_url,
                           model_ready=model is not None, model_error=model_error)

@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", result=None, error="Image is too large. Maximum size is 8 MB.",
                           image_url=None, model_ready=model is not None, model_error=model_error), 413

if __name__ == "__main__":
    app.run(debug=True)
