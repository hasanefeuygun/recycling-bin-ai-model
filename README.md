# Recycling Bin AI Model

Classifies waste from a photo. Current classes: metal, paper, plastic.

## Setup

```
pip install -r requirements.txt
```

Run the commands below inside this folder.

## Try it with your webcam

```
python camera.py
```

Press `q` to quit.

## Use it with the ESP32

```
python server.py
```

The ESP32 takes a photo and sends it over WiFi:

- `POST http://COMPUTER_IP:8000/predict`
- Header: `Content-Type: image/jpeg`
- Body: the raw JPEG bytes

Response:

```
{"class": "plastic", "confidence": 0.92}
```

The ESP32 and the computer must be on the same WiFi. If it can't connect, allow Python through the computer's firewall.
## Dataset

Photos are from [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang.
