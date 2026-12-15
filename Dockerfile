# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Streamlit Dashboard
# Builds the RUL Prediction dashboard as a containerised service.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim-bookworm

# System deps needed by psycopg2 and TensorFlow
RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq-dev \
        gcc \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the full project
COPY . .

EXPOSE 8501

# Liveness probe used by docker-compose and orchestrators
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "src/dashboard.py", \
            "--server.port=8501", \
            "--server.address=0.0.0.0", \
            "--server.headless=true"]
