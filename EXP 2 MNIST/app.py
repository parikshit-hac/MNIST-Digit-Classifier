from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image
import io
import base64
import os

app = Flask(__name__)

# ── Load model once at startup ──────────────────────────────────────────────
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "ANN_MNIST_Model.h5"
)

model = load_model(MODEL_PATH, compile=False)

print("ANN_MNIST_Model.h5 loaded successfully.")


# ── Helper ───────────────────────────────────────────────────────────────────
def preprocess_image(data_url: str) -> np.ndarray:
    """
    Convert base64 canvas image into MNIST format:
    - grayscale
    - resize to 28x28
    - invert colors
    - normalize
    """

    # Remove header
    header, encoded = data_url.split(",", 1)

    image_bytes = base64.b64decode(encoded)

    # Convert to grayscale
    img = Image.open(io.BytesIO(image_bytes)).convert("L")

    # Resize
    img = img.resize((28, 28), Image.LANCZOS)

    # Convert to numpy
    arr = np.array(img, dtype=np.float32)

    # Invert colors
    arr = 255.0 - arr

    # Normalize
    arr = arr / 255.0

    # Reshape for CNN/ANN
    return arr.reshape(1, 28, 28)


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(force=True)

    image_data = data.get("image")

    if not image_data:
        return jsonify({
            "error": "No image data received"
        }), 400

    try:
        processed = preprocess_image(image_data)

        # Predict
        probs = model.predict(processed, verbose=0)[0]

        digit = int(np.argmax(probs))

        confidence = float(np.max(probs)) * 100

        all_probs = {
            str(i): round(float(p) * 100, 2)
            for i, p in enumerate(probs)
        }

        return jsonify({
            "digit": digit,
            "confidence": round(confidence, 2),
            "all_probs": all_probs
        })

    except Exception as exc:

        return jsonify({
            "error": str(exc)
        }), 500


# ── Entry-point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("MNIST Digit Recognition App Running")
    print("Open → http://localhost:5000")

    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )

