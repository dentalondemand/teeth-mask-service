"""
teeth-mask-service — MediaPipe teeth segmentation microservice.

POST /generate-mask
  - Input: multipart image file (field: "image")
  - Output: PNG mask (white = teeth, black = keep)

Called by the Clara backend's smile simulator.
Falls back gracefully if no face is detected.
"""
import io
import logging
import os
import urllib.request

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Teeth Mask Service", version="1.0.0")

# Inner lip landmarks (MediaPipe Face Mesh 468-point model)
# These define the visible teeth region
INNER_LIP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

MASK_API_KEY = os.getenv("MASK_API_KEY", "")


def _get_landmarks_legacy(img_array, w, h):
    """mp.solutions.face_mesh — works on mediapipe <= 0.10.14."""
    import mediapipe as mp
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1,
        refine_landmarks=False, min_detection_confidence=0.5,
    ) as face_mesh:
        results = face_mesh.process(img_array)
        if not results.multi_face_landmarks:
            return None
        lm = results.multi_face_landmarks[0].landmark
        return [(int(lm[i].x * w), int(lm[i].y * h)) for i in INNER_LIP]


def _get_landmarks_tasks(img_array, w, h):
    """MediaPipe Tasks API — works on mediapipe >= 0.10.15."""
    import mediapipe as mp
    model_path = "/tmp/face_landmarker.task"
    if not os.path.exists(model_path):
        logger.info("Downloading face_landmarker.task model...")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            model_path,
        )
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        num_faces=1,
    )
    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_array)
        result = landmarker.detect(mp_img)
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0]
        return [(int(lm[i].x * w), int(lm[i].y * h)) for i in INNER_LIP if i < len(lm)]


def generate_mask(image_bytes: bytes) -> bytes | None:
    """
    Run face landmark detection and generate a teeth mask PNG.
    Returns PNG bytes or None if no face found.
    """
    from PIL import ImageOps
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    w, h = img.size
    img_array = np.array(img)

    points = None
    try:
        points = _get_landmarks_legacy(img_array, w, h)
        logger.info("Used legacy mp.solutions API")
    except AttributeError:
        logger.info("mp.solutions not available, trying Tasks API")
        try:
            points = _get_landmarks_tasks(img_array, w, h)
            logger.info("Used Tasks API")
        except Exception as e:
            logger.error(f"Tasks API failed: {e}")
            return None
    except Exception as e:
        logger.error(f"Legacy API failed: {e}")
        return None

    if not points:
        logger.warning("No face landmarks detected")
        return None

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon(points, fill=255)
    mask = mask.filter(ImageFilter.MaxFilter(21))  # ~10px dilation for natural edges

    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    logger.info(f"Mask generated: {w}x{h}")
    return buf.getvalue()


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate-mask")
async def generate_mask_endpoint(image: UploadFile = File(...)):
    # Optional API key check
    if MASK_API_KEY:
        pass  # key check via header if needed later

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image")

    mask_bytes = generate_mask(image_bytes)
    if mask_bytes is None:
        raise HTTPException(status_code=422, detail="No face detected in image")

    return Response(content=mask_bytes, media_type="image/png")


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port)
