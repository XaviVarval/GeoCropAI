FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends curl libexpat1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 worker \
    && python -c 'import ctypes; ctypes.CDLL("libexpat.so.1")'

COPY docker/tessera-worker-requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY docker/tessera_worker.py /app/tessera_worker.py
COPY src/data/tessera_stack.py /app/tessera_stack.py
COPY src/data/tessera_dataset.py /app/tessera_dataset.py
RUN mkdir -p /app/data /app/models && chown -R worker:worker /app

USER worker
EXPOSE 8010
CMD ["uvicorn", "tessera_worker:app", "--host", "0.0.0.0", "--port", "8010", "--workers", "1"]
