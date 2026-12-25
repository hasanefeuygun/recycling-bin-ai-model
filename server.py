import io

import torch
from flask import Flask, jsonify, request
from PIL import Image
from torch import nn
from torchvision import models


saved = torch.load("model.pt", map_location="cpu")
model = models.mobilenet_v2()
model.classifier[1] = nn.Linear(1280, len(saved["classes"]))
model.load_state_dict(saved["model"])
model.eval()
transform = models.MobileNet_V2_Weights.DEFAULT.transforms()

app = Flask(__name__)


@app.post("/predict")
def predict():
    try:
        photo = Image.open(io.BytesIO(request.get_data())).convert("RGB")
    except OSError:
        return jsonify(error="invalid image"), 400

    with torch.no_grad():
        probs = model(transform(photo).unsqueeze(0)).softmax(1)[0]
    i = probs.argmax().item()

    result = {"class": saved["classes"][i], "confidence": round(probs[i].item(), 2)}
    print(result)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)