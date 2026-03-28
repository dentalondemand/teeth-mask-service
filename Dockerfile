FROM python:3.11-slim

# Install system libraries required by MediaPipe
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "-c", "import mediapipe; print('MediaPipe:', mediapipe.__version__)"]
# CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-8001}