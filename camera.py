import cv2
import torch
from torch import nn
from torchvision import models
from PIL import Image


saved = torch.load("model.pt", map_location="cpu")
model = models.mobilenet_v2()
model.classifier[1] = nn.Linear(1280, len(saved["classes"]))
model.load_state_dict(saved["model"])
model.eval()
transform = models.MobileNet_V2_Weights.DEFAULT.transforms()

camera = cv2.VideoCapture(0)
while True:
    ok, frame = camera.read()
    if not ok:
        print("Kamera açılmadı")
        break

    photo = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        probs = model(transform(photo).unsqueeze(0)).softmax(1)[0]
    i = probs.argmax().item()

    text = f"{saved['classes'][i]} %{probs[i].item() * 100:.0f}"
    cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
    cv2.imshow("atik", frame)
    if cv2.waitKey(1) == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()