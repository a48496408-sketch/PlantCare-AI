import os
from io import BytesIO

import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template_string
from tensorflow.keras.utils import load_img, img_to_array
from PIL import Image, UnidentifiedImageError

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

# Keep the model file in the same folder as this Python file,
# or set the PLANT_MODEL_PATH environment variable.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get(
    "PLANT_MODEL_PATH",
    os.path.join(BASE_DIR, "plant_detection.keras")
)

# IMPORTANT: This order must match the class order used while training the model.
CLASS_NAMES = ["Healthy", "Powdery", "Rust"]

model = None
model_error = None
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as exc:
    model_error = str(exc)


PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PlantCare AI | Plant Disease Detector</title>
    <style>
        * { box-sizing: border-box; }
        body {
            margin: 0; min-height: 100vh;
            font-family: Arial, sans-serif; color: #18352a;
            background: linear-gradient(135deg, #e8f5e9, #f5fbf4 55%, #dcedc8);
        }
        .navbar {
            padding: 20px 7%; display: flex; justify-content: space-between;
            align-items: center; background: rgba(255,255,255,.82);
            border-bottom: 1px solid #dceadd;
        }
        .brand { font-size: 23px; font-weight: 800; color: #1b6b43; }
        .brand span { color: #82a947; }
        .tag { color: #65806e; font-size: 13px; }
        .hero { text-align: center; padding: 55px 20px 25px; }
        .pill {
            display: inline-block; padding: 8px 15px; border-radius: 30px;
            background: #e0f2e4; color: #267348; font-size: 13px; font-weight: bold;
        }
        h1 { font-size: clamp(30px, 5vw, 48px); margin: 18px 0 12px; }
        .hero p { max-width: 620px; margin: auto; color: #63776a; line-height: 1.7; }
        .container { max-width: 920px; margin: 25px auto 60px; padding: 0 18px; }
        .panel {
            background: white; border-radius: 24px; padding: 30px;
            box-shadow: 0 18px 55px rgba(39, 91, 57, .10);
            border: 1px solid #e6efe5;
        }
        .upload {
            border: 2px dashed #a9c9ae; border-radius: 18px;
            padding: 35px 20px; text-align: center; background: #f8fcf7;
        }
        .leaf { font-size: 42px; }
        .upload h2 { margin: 12px 0 8px; font-size: 21px; }
        .upload p { color: #718276; font-size: 14px; }
        input[type=file] { display: block; margin: 22px auto; max-width: 100%; }
        button {
            border: 0; border-radius: 12px; padding: 14px 27px;
            background: linear-gradient(90deg, #23834e, #63a64d);
            color: white; font-size: 15px; font-weight: bold; cursor: pointer;
            box-shadow: 0 7px 18px rgba(35,131,78,.2);
        }
        button:hover { transform: translateY(-1px); }
        .hint { font-size: 12px; color: #849187; }
        .result {
            margin-top: 24px; padding: 22px; border-radius: 16px;
            background: #eff8ef; border: 1px solid #d7ead8;
        }
        .result h3 { margin: 0 0 12px; color: #246b40; }
        .prediction { font-size: 27px; font-weight: 800; margin: 8px 0; }
        .confidence { color: #607466; }
        .error {
            margin-top: 20px; padding: 15px; border-radius: 12px;
            color: #963c32; background: #fff0ed; border: 1px solid #f4d1ca;
        }
        .tips { display: grid; grid-template-columns: repeat(3,1fr); gap: 14px; margin-top: 22px; }
        .tip { background: #f7faf6; border-radius: 14px; padding: 16px; }
        .tip b { display: block; margin: 7px 0; color: #2c6844; }
        .tip small { color: #718276; line-height: 1.5; }
        footer { text-align: center; color: #829187; padding: 10px 15px 30px; font-size: 12px; }
        @media(max-width:650px) {
            .tips { grid-template-columns: 1fr; }
            .panel { padding: 18px; }
            .navbar { padding: 17px 5%; }
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="brand">🌿 PlantCare <span>AI</span></div>
        <div class="tag">Smart plant health assistant</div>
    </nav>

    <header class="hero">
        <span class="pill">AI-POWERED PLANT DISEASE DETECTION</span>
        <h1>Keep your plants <span style="color:#398451">healthy.</span></h1>
        <p>Upload a clear picture of a plant leaf and let the AI model check
           whether it is healthy or shows signs of a common disease.</p>
    </header>

    <main class="container">
        <section class="panel">
            <form method="POST" enctype="multipart/form-data">
                <div class="upload">
                    <div class="leaf">🍃</div>
                    <h2>Upload a leaf image</h2>
                    <p>Choose a JPG, JPEG or PNG image from your device.</p>
                    <input type="file" name="fileimage" accept=".jpg,.jpeg,.png" required>
                    <button type="submit">Analyze Plant Image&nbsp; →</button>
                    <p class="hint">For best results, use a clear, well-lit close-up photo.</p>
                </div>
            </form>

            {% if error %}
                <div class="error"><strong>Something went wrong:</strong> {{ error }}</div>
            {% endif %}

            {% if prediction %}
                <div class="result">
                    <h3>✓ Analysis complete</h3>
                    <div class="prediction">{{ prediction }}</div>
                    <div class="confidence">Model confidence: {{ confidence }}%</div>
                    <p class="hint">This is an AI prediction, not a guaranteed diagnosis.</p>
                </div>
            {% endif %}

            <div class="tips">
                <div class="tip">📷 <b>Clear photo</b><small>Keep the leaf in focus and avoid blurry images.</small></div>
                <div class="tip">☀️ <b>Good lighting</b><small>Natural, even light helps show leaf details.</small></div>
                <div class="tip">🍀 <b>One leaf</b><small>Try to keep one leaf as the main subject.</small></div>
            </div>
        </section>
    </main>
    <footer>PlantCare AI · Plant image classification demo</footer>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    error = None

    if request.method == "POST":
        uploaded_file = request.files.get("fileimage")

        if not uploaded_file or uploaded_file.filename == "":
            error = "Please choose an image first."
        elif model is None:
            error = (
                "The model could not be loaded. Place plant_detection.keras "
                "beside main1.py, or set PLANT_MODEL_PATH to its full path."
            )
        else:
            try:
                image_bytes = uploaded_file.read()
                img = load_img(BytesIO(image_bytes), target_size=(224, 224))
                img_array = img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0) / 255.0

                predictions = model.predict(img_array, verbose=0)[0]
                predicted_index = int(np.argmax(predictions))

                if predicted_index >= len(CLASS_NAMES):
                    raise ValueError("The model output does not match CLASS_NAMES.")

                prediction = CLASS_NAMES[predicted_index]
                confidence = round(float(predictions[predicted_index]) * 100, 2)

            except (UnidentifiedImageError, OSError):
                error = "That file is not a valid image. Please upload a JPG or PNG."
            except Exception as exc:
                error = f"Could not analyze the image: {exc}"

    return render_template_string(
        PAGE, prediction=prediction, confidence=confidence, error=error
    )


if __name__ == "__main__":
    app.run(debug=True)
