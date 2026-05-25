# syntax=docker/dockerfile:1.2
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY challenge ./challenge
COPY data ./data

# Train the model at build time so the first request doesn't pay for it.
RUN python -c "from challenge.api import model"

ENV PORT=8080
EXPOSE 8080

CMD exec uvicorn challenge:app --host 0.0.0.0 --port ${PORT}
