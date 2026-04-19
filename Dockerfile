# =====================================================
# Dockerfile
# Build : docker build -t titanic-api .
# Run   : docker run -p 8000:8000 titanic-api
# =====================================================

FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py  .
COPY train.py .

# Pre-train the model during image build
RUN python train.py

EXPOSE 8000
ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
