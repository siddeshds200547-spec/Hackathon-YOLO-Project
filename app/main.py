from pathlib import Path
import shutil
import uuid
from fastapi.responses import HTMLResponse
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from ultralytics import YOLO
from pathlib import Path
from fastapi.responses import HTMLResponse

app = FastAPI(
    title="Safety Equipment Detection API",
    description="YOLO-based safety equipment detection system",
    version="1.0.0",
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "runs" / "detect" / "train" / "weights" / "best_named.pt"

UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"

UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# Load the trained model once when the server starts
model = YOLO(str(MODEL_PATH))
BASE_DIR = Path(__file__).resolve().parent.parent

@app.get("/web", response_class=HTMLResponse)
def web_page():
    html_path = BASE_DIR / "templates" / "index.html"
    return html_path.read_text(encoding="utf-8")


@app.get("/", response_class=HTMLResponse)
def root():
    html_path = BASE_DIR / "templates" / "index.html"
    return html_path.read_text(encoding="utf-8")

@app.get("/health")
def health():
    return {"status": "healthy"}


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
    extension = Path(file.filename or "image.jpg").suffix.lower()

    if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
        extension = ".jpg"

    input_path = UPLOAD_DIR / f"{file_id}{extension}"
    output_path = RESULT_DIR / f"{file_id}.jpg"

    with input_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run YOLO detection
    results = model.predict(
        source=str(input_path),
        conf=0.25,
        save=False,
        verbose=False,
    )

    result = results[0]

    # Save image with bounding boxes
    plotted_image = result.plot()

    import cv2

    cv2.imwrite(str(output_path), plotted_image)

    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        detections.append(
            {
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": round(confidence, 4),
            }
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
        raise HTTPException(status_code=404, detail="Result image not found.")

    return FileResponse(result_path)