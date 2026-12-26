# syntax=docker/dockerfile:1
# Minimal 2-stage image for the HIL Multi-Camera Grid + camera proxy.
# The full Stereo Lab desktop/GPU app remains available in Dockerfile.stereo.

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build
COPY hil_grid.py /build/hil_grid.py
RUN python -m py_compile /build/hil_grid.py


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8088 \
    CAM_BACKEND_HOST=100.100.53.30 \
    CAM_INVENTORY_URL=http://100.100.53.30:8079/cameras.json \
    CAM_BASE_PORTS=8080,8081,8082,8083

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=builder /build/hil_grid.py /app/hil_grid.py

USER app
EXPOSE 8088

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8088') + '/healthz', timeout=3)"]

CMD ["python", "/app/hil_grid.py"]
