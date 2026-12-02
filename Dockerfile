# mistral-web2api — the Le Chat web session published as an OpenAI-compatible
# API. Small pure-Python service, so the image is just deps + source.
#
# data/session.json is the credential and must NOT be baked in: the deployment
# mounts it from a Secret and the process only reads it per request, so the pod
# starts (and serves /health) even before a session is seeded.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin web2api

COPY src ./src
COPY --chown=10001:10001 . .

# src/server.py's main() binds 127.0.0.1:8082, which a Service cannot reach,
# so the entrypoint runs uvicorn directly on all interfaces instead.
ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app
RUN mkdir -p /app/data && chown -R 10001:10001 /app/data
USER 10001:10001
EXPOSE 8082
CMD ["python", "-m", "uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "8082", "--log-level", "info"]
