import os
os.environ["ORT_DISABLE_ALL"] = "1"

from pathlib import Path
import shutil
import uuid

import cv2
import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, FileResponse


app = FastAPI(
    title="Safety Equipment Detection API",
    description="YOLO ONNX safety equipment detection system",
    version="1.0.0",
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "train"
    / "weights"
    / "best.onnx"
)

UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


# Your 7 trained classes
CLASS_NAMES = {
    0: "OxygenTank",
    1: "NitrogenTank",
    2: "FirstAidBox",
    3: "FireAlarm",
    4: "SafetySwitchPanel",
    5: "EmergencyPhone",
    6: "FireExtinguisher",
}


# Load ONNX model
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name


def detect_image(image):
    original_h, original_w = image.shape[:2]

    # Resize to YOLO input
    resized = cv2.resize(image, (640, 640))

    # BGR -> RGB
    resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Normalize
    input_image = resized.astype(np.float32) / 255.0

    # HWC -> CHW
    input_image = np.transpose(input_image, (2, 0, 1))

    # Add batch dimension
    input_image = np.expand_dims(input_image, axis=0)

    # ONNX inference
    outputs = session.run(None, {input_name: input_image})

    predictions = outputs[0][0]

    # YOLO output shape:
    # 11 x 8400
    predictions = predictions.T

    boxes = []
    scores = []
    class_ids = []

    for prediction in predictions:

        x, y, w, h = prediction[:4]

        class_scores = prediction[4:]

        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])

        if confidence < 0.25:
            continue

        # Convert 640x640 coordinates back to original image
        x1 = int((x - w / 2) * original_w / 640)
        y1 = int((y - h / 2) * original_h / 640)
        x2 = int((x + w / 2) * original_w / 640)
        y2 = int((y + h / 2) * original_h / 640)

        x1 = max(0, min(x1, original_w - 1))
        y1 = max(0, min(y1, original_h - 1))
        x2 = max(0, min(x2, original_w - 1))
        y2 = max(0, min(y2, original_h - 1))

        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(confidence)
        class_ids.append(class_id)

    # Non-Maximum Suppression
    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        score_threshold=0.25,
        nms_threshold=0.45,
    )

    detections = []

    if len(indices) > 0:

        for index in np.array(indices).flatten():

            x, y, w, h = boxes[index]

            class_id = class_ids[index]
            confidence = scores[index]

            cv2.rectangle(
                image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2,
            )

            label = (
                f"{CLASS_NAMES[class_id]} "
                f"{confidence:.2f}"
            )

            cv2.putText(
                image,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            detections.append(
                {
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[class_id],
                    "confidence": round(confidence, 4),
                }
            )

    return image, detections


@app.get("/", response_class=HTMLResponse)
def root():

    html_path = BASE_DIR / "templates" / "index.html"

    return html_path.read_text(encoding="utf-8")


@app.get("/web", response_class=HTMLResponse)
def web_page():

    html_path = BASE_DIR / "templates" / "index.html"

    return html_path.read_text(encoding="utf-8")


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model": "best.onnx",
        "runtime": "ONNX Runtime",
    }


@app.post("/detect")
async def detect(file: UploadFile = File(...)):

    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/webp",
    }

    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, JPEG, PNG, or WEBP image.",
        )

    file_id = str(uuid.uuid4())

    extension = Path(
        file.filename or "image.jpg"
    ).suffix.lower()

    if extension not in {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }:
        extension = ".jpg"

    input_path = UPLOAD_DIR / f"{file_id}{extension}"

    output_path = RESULT_DIR / f"{file_id}.jpg"

    with input_path.open("wb") as buffer:

        shutil.copyfileobj(
            file.file,
            buffer,
        )

    # Read image
    image = cv2.imread(str(input_path))

    if image is None:

        raise HTTPException(
            status_code=400,
            detail="Could not read uploaded image.",
        )

    # Run detection
    plotted_image, detections = detect_image(image)

    # Save result
    cv2.imwrite(
        str(output_path),
        plotted_image,
    )

    return {
        "message": "Detection completed",
        "detections": detections,
        "count": len(detections),
        "result_url": f"/result/{output_path.name}",
    }


@app.get("/result/{filename}")
def get_result(filename: str):

    result_path = RESULT_DIR / filename

    if not result_path.exists():

        raise HTTPException(
            status_code=404,
            detail="Result image not found.",
        )

    return FileResponse(result_path)