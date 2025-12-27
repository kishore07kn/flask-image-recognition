from flask import Flask, request, render_template
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

from tensorflow.keras.preprocessing import image
import numpy as np
import io

app = Flask(__name__)

# Load a pre-trained MobileNetV2 model
model = MobileNetV2(weights="imagenet")

def prepare_image(file):
    img = image.load_img(file, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return x

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        if file:
            img_bytes = io.BytesIO(file.read())
            x = prepare_image(img_bytes)
            preds = model.predict(x)
            results = decode_predictions(preds, top=3)[0]
            return render_template("result.html", results=results)
    return render_template("index.html")
def home():
    return "Flask is working!"



if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)