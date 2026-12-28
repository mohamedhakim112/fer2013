"""Run with python app.py. The server listens on this computer only."""
from pathlib import Path
import os
import sys
import socket
import threading
import webbrowser
from contextlib import asynccontextmanager

ROOT = Path(__file__).resolve().parent
if (ROOT / ".deps").is_dir():
    sys.path.insert(0, str(ROOT / ".deps"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras

LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
DEFAULT = "ImprovedCNN"
NAMES = [DEFAULT, "VGG16", "ResNet50", "EfficientNetB0", "MobileNetV2",
         "DenseNet121", "CNN", "MLP"]
networks = {}
lock = threading.Lock()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


@asynccontextmanager
async def lifespan(app):
    for name in NAMES:
        path = ROOT / "models" / (name + ".keras")
        if not path.exists():
            continue
        print("Loading", name, flush=True)
        network = keras.models.load_model(path, compile=False)
        if network.input_shape[1:] != (48, 48, 1) or network.output_shape[-1] != 7:
            raise ValueError(f"Unexpected model dimensions: {name}")
        networks[name] = network
    if DEFAULT not in networks or detector.empty():
        raise RuntimeError("Check models/ImprovedCNN.keras and your OpenCV installation.")
    if browser_url:
        threading.Timer(1, webbrowser.open, args=(browser_url,)).start()
    yield
    networks.clear()


browser_url = None
app = FastAPI(title="FER2013", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    return {"status": "ready", "default": DEFAULT, "models": list(networks)}


def read_photo(upload):
    if upload.size is not None and upload.size > 10 * 1024**2:
        raise HTTPException(413, "حجم الصورة أكبر من 10 ميجابايت")
    try:
        with Image.open(upload.file, formats=["JPEG", "PNG", "WEBP"]) as photo:
            if photo.width * photo.height > 20000000 or min(photo.size) < 24:
                raise HTTPException(400, "استخدم صورة أكبر من 24 بكسل وأقل من 20 ميجابكسل")
            gray = np.array(ImageOps.exif_transpose(photo).convert("L"))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        raise HTTPException(400, "اختر صورة سليمة بصيغة JPG أو PNG أو WebP")
    if gray.max() == gray.min():
        raise HTTPException(400, "الصورة فارغة")
    return gray


@app.post("/predict")
def predict(file: UploadFile = File(...), model: str = DEFAULT, cropped: bool = False):
    """Upload a face photo. Set cropped only for an already cropped face."""
    if model not in networks:
        raise HTTPException(400, "اسم الموديل غير متاح")
    gray = read_photo(file)
    height, width = gray.shape
    with lock:
        x, y, w, h = 0, 0, width, height
        if not cropped and max(width, height) > 64:
            scale = min(1.0, 720 / max(width, height))
            small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            faces = detector.detectMultiScale(small, 1.12, 5, minSize=(32,32))
            if not len(faces):
                raise HTTPException(422, "الوجه مش واضح. واجه الكاميرا أو استخدم صورة أقرب.")
            box = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            x, y, w, h = [int(v / scale) for v in box]
        face = cv2.equalizeHist(cv2.resize(gray[y:y+h,x:x+w], (48,48)))
        scores = networks[model](face[None,:,:,None], training=False).numpy()[0]
    top = [{"label": LABELS[i], "confidence": float(scores[i])}
           for i in scores.argsort()[::-1][:3]]
    return {"model": model, "top3": top, "box": [x/width, y/height, w/width, h/height]}


if __name__ == "__main__":
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", 8000))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    if "--no-browser" not in sys.argv:
        browser_url = f"http://127.0.0.1:{port}/"
    uvicorn.run(app, host="127.0.0.1", port=port)
