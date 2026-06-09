FROM python:3.11-slim

WORKDIR /app

# OpenCV needs these system libraries to run headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch keeps the image small; the API defaults to the ONNX
# weights (MODEL_FORMAT=onnx) for fast CPU inference in this container.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirement.txt .
RUN pip install --no-cache-dir -r requirement.txt

COPY app/ ./app/
COPY runs/pcb_v1-3/weights/best.pt runs/pcb_v1-3/weights/best.onnx ./runs/pcb_v1-3/weights/

ENV MODEL_FORMAT=onnx
EXPOSE 8001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
