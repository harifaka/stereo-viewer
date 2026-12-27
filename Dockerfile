# syntax=docker/dockerfile:1
# Minimal 2-stage image for the HIL Studio webcam layer.

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build
COPY hil_grid.py /build/hil_grid.py
RUN python -m py_compile /build/hil_grid.py


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8079 \
    BIND_ADDR=0.0.0.0 \
    BACKEND_HOST=127.0.0.1 \
    BACKEND_CAM_PORTS=8080,8081,8082,8083 \
    BACKEND_INVENTORY_PORT=8079

# v4l2-ctl is used only through the allowlisted subprocess bridge.
RUN apt-get update \
 && apt-get install -y --no-install-recommends v4l-utils \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

WORKDIR /app
COPY --from=builder /build/hil_grid.py /app/hil_grid.py
RUN mkdir -p /app/state && chown -R app:app /app/state

USER app
EXPOSE 8079

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8079') + '/healthz', timeout=3)"]

CMD ["python", "/app/hil_grid.py"]
