FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV ADFRAUD_HOME=/app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY models ./models
EXPOSE 8000
CMD ["uvicorn", "adfraud.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
