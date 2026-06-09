from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import cv2
import base64
from tensorflow.keras.models import load_model

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ---------------- LOAD MODEL ----------------p
try:
    model = load_model("model.h5", compile=False)
    print("✅ Model Loaded Successfully")
except Exception as e:
    print("❌ Model Load Error:", e)
    model = None

# ---------------- ROUTES ----------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        if "beforeimage" not in request.files or "afterimage" not in request.files:
            return jsonify({"error": "Both images are required!"})

        before_file = request.files["beforeimage"]
        after_file = request.files["afterimage"]

        before_bytes = np.frombuffer(before_file.read(), np.uint8)
        after_bytes = np.frombuffer(after_file.read(), np.uint8)

        before_img = cv2.imdecode(before_bytes, cv2.IMREAD_COLOR)
        after_img = cv2.imdecode(after_bytes, cv2.IMREAD_COLOR)

        if before_img is None or after_img is None:
            return jsonify({"error": "Invalid image format!"})

        # Resize and preprocess for model
        before_resized = cv2.resize(before_img, (256, 256))
        after_resized = cv2.resize(after_img, (256, 256))
        input_data = np.concatenate([before_resized, after_resized], axis=-1)
        input_data = np.expand_dims(input_data / 255.0, axis=0)

        if model is None:
            return jsonify({"error": "Model not loaded!"})

        # Predict
        mask = model.predict(input_data)[0]
        mask = (mask * 255).astype("uint8")
        mask = cv2.resize(mask, (before_img.shape[1], before_img.shape[0]))

        # Convert mask to Base64
        _, buffer = cv2.imencode(".png", mask)
        mask_base64 = base64.b64encode(buffer).decode("utf-8")

        # Analyze mask
        changed_pixels = np.sum(mask > 50)
        result = "No Illegal Construction Detected" if changed_pixels < 500 else "Illegal Construction Detected"

        return jsonify({"result": result, "maskimage": mask_base64})

    except Exception as e:
        print("❌ ERROR:", e)
        return jsonify({"error": "Server error occurred!"})

# ---------------- AUTO-OPEN BROWSER ----------------
import webbrowser
from threading import Timer

def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")

# ---------------- RUN FLASK ----------------
if __name__ == "__main__":
    Timer(1, open_browser).start()
    app.run(debug=True)



