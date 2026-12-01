FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Primero dependencias (aprovecha la caché de capas de Docker)
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Código de la API y su contrato de datos
COPY app.py data_contract.json ./

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
