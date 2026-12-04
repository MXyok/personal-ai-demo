import os
DEVICE = os.environ.get("OCR_DEVICE", "cpu")
import io, time
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from paddleocr import PaddleOCR
from threading import Lock
app = FastAPI()
lock = Lock()
ocr = PaddleOCR(device=DEVICE, cpu_threads=2, enable_mkldnn=False, text_detection_model_name="PP-OCRv5_server_det", text_recognition_model_name="PP-OCRv5_server_rec", text_detection_model_dir="models/ocr/PP-OCRv5_server_det", text_recognition_model_dir="models/ocr/PP-OCRv5_server_rec", use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)
@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE, "model": "PP-OCRv5"}
@app.post("/ocr")
def recognize(file: UploadFile = File(...), include_polygons: bool = Form(True)):
    started = time.monotonic()
    raw = file.file.read(12_000_001)
    if len(raw) > 12_000_000:
        raise HTTPException(413, "image too large")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            w, h = img.size
            if w * h > 20_000_000:
                raise ValueError("too many pixels")
            arr = np.asarray(img.convert("RGB"))[:, :, ::-1].copy()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "invalid image") from None
    with lock:
        result = ocr.predict(arr)[0]
    lines = []
    for i, (text, score) in enumerate(zip(result["rec_texts"], result["rec_scores"])):
        line = {"text": text, "score": float(score), "bbox": result["rec_boxes"][i].tolist()}
        if include_polygons:
            line["poly"] = result["rec_polys"][i].tolist()
        lines.append(line)
    return {"success": True, "text": "\n".join(x["text"] for x in lines), "lines": lines, "width": w, "height": h, "elapsed_ms": (time.monotonic()-started)*1000, "model": {"name": "PP-OCRv5", "device": DEVICE}}
