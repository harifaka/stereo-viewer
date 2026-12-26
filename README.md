# Stereo Viewer — HIL Multi-Camera Grid

Minimal, self-contained Docker service that stores and serves the **HIL
Multi-Camera Grid** UI and proxies the homeserver's `hil-esp32-webcam-infra`
cameras for `stereo.tizedes.com`.

The original full Stereo Lab Flask/OpenCV/Torch application is preserved in
this repository (`app.py`, `templates/`, `Dockerfile.stereo`,
`docker-compose.stereo.yml`, `docker-compose.gpu.yml`, `README.stereo.md`). The
new root `Dockerfile` is the lightweight cloud-zephyr deployment image.

## Features / routes

| Route | Behaviour |
| --- | --- |
| `/` | Responsive HIL Multi-Camera Grid: all active cameras side-by-side with slot label (`cam0`, …), model (`SIGMASTAR FHD Camera`), USB `by-path`, USB bus/port/ID_PATH, format/FPS/encoder badge, live MJPEG stream, link to `/camN/`; includes a **Stereo side-by-side** mode for `cam0` + `cam1` (also `/stereo` or `?mode=stereo`) |
| `/cameras.json` | Live proxy/passthrough of `CAM_INVENTORY_URL` (no-store); falls back to probing upstream `/state` if inventory is temporarily unavailable |
| `/cam0/` … `/cam3/` | Unbuffered reverse proxy to upstream ustreamer ports `8080`–`8083`: `/camN/`, `/camN/stream`, `/camN/state`, `/camN/snapshot`, etc. |
| `/healthz` | `200 ok` |

The upstream hardware backend stays untouched in
`/workspace/hil-esp32-webcam-infra` (it owns `/dev/video*`, ports `8080`–`8083`,
PlatformIO MCP `8001`, VideoCapture MCP `8002`, and the `pio_cache` volume).

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `CAM_BACKEND_HOST` | `100.100.53.30` | Tailscale IP of the HIL hardware backend |
| `CAM_INVENTORY_URL` | `http://100.100.53.30:8079/cameras.json` | Upstream live camera inventory URL (`http://100.100.53` shorthand is normalized to this) |
| `CAM_BASE_PORTS` | `8080,8081,8082,8083` | Upstream ustreamer ports mapped to cam0..cam3 |
| `PORT` | `8088` | HTTP listen port inside the container |
| `BIND_ADDR` | `0.0.0.0` | Container listen address (host binding controlled by Compose `BIND_IP`) |
| `BIND_IP` | `100.100.53.30` | Compose host bind IP (strictly Tailscale, never `0.0.0.0`) |
| `STEREO_DOMAIN` | `stereo.tizedes.com` | Traefik Host rule |
| `PROXY_NETWORK` | `traefik-public` | Existing external Traefik Docker network |
| `TRAEFIK_ENTRYPOINT` / `CERT_RESOLVER` | `websecure` / `letsencrypt` | Existing Traefik names (no `cloudflare-only` middleware) |

See `.env.example` for the complete template.

## Build / Dockerfile

Two-stage minimal build (`python:3.11-slim`, stdlib only, no pip dependencies):

- **builder**: compiles `hil_grid.py` to verify syntax
- **runtime**: copies the single script, runs as non-root user `app` (uid 10001),
  `EXPOSE 8088`, `HEALTHCHECK` probes `/healthz`

```bash
docker build -t stereo-viewer:local .
docker run --rm -p 100.100.53.30:8088:8088 stereo-viewer:local
```

## Docker Compose (local / direct homeserver)

```bash
cp .env.example .env
docker compose config
docker compose up -d --build
docker compose ps
curl -sS http://100.100.53.30:8088/healthz
curl -sS http://100.100.53.30:8088/cameras.json
```

Compose publishes `100.100.53.30:8088` (never `0.0.0.0`), joins the external
`traefik-public` network, routes `Host(\`stereo.tizedes.com\`)` on `websecure`
with `letsencrypt`, has **no `cloudflare-only@file` middleware**, and sets
`responseforwarding.flushinterval=-1` for unbuffered MJPEG.

## Deploy via cloud-zephyr MCP deployer

The repository root `Dockerfile` exposes `8088`, so the remote runner detects the
container port automatically. Deploy to the homeserver worker with:

- `githubRepo`: `harifaka/stereo-viewer`, `branch`: `main`, `serviceName`:
  `stereo-viewer`, `deploymentTarget`: `remote`
- `remoteWorkerId`: the online home-server worker
- `healthPath`: `/healthz`
- `envVars`: `PORT=8088`, `CAM_BACKEND_HOST=100.100.53.30`,
  `CAM_INVENTORY_URL=http://100.100.53.30:8079/cameras.json`,
  `CAM_BASE_PORTS=8080,8081,8082,8083`
- **Do not pass `subdomain`/`cloudflareZone`** (so cloud-zephyr does not create a
  proxied/CNAME record); pass custom `dockerLabels`:
  `traefik.enable=true`, `traefik.docker.network=traefik-public`,
  `traefik.http.routers.stereo-viewer.rule=Host(\`stereo.tizedes.com\`)`,
  `traefik.http.routers.stereo-viewer.entrypoints=websecure`,
  `traefik.http.routers.stereo-viewer.tls=true`,
  `traefik.http.routers.stereo-viewer.tls.certresolver=letsencrypt`,
  `traefik.http.routers.stereo-viewer.service=stereo-viewer`,
  `traefik.http.services.stereo-viewer.loadbalancer.server.port=8088`,
  `traefik.http.services.stereo-viewer.loadbalancer.responseforwarding.flushinterval=-1`

DNS / tunnel requirements (avoid Cloudflare proxying video):

1. Create a grey-cloud (**DNS only**, `proxied: false`) `A stereo.tizedes.com ->
   100.100.53.30` record.
2. In `/home/tizedes/zephyr/cloudflared/config.yml` add
   `hostname: "stereo.tizedes.com"` -> `service: http_status:404` **before** the
   `*.tizedes.com` wildcard, then restart `cloudflared`.
3. Since the host resolves to a private Tailscale IP, Traefik serves its default
   self-signed cert; use `-k` or a trusted local cert.

## Legacy Stereo Lab (full app)

The original heavy Flask/OpenCV/Torch stack and its tests/templates remain:

```bash
docker compose -f docker-compose.stereo.yml up -d --build
# GPU/TAP-Net override:
docker compose -f docker-compose.stereo.yml -f docker-compose.gpu.yml up -d --build
```

See `README.stereo.md` for the legacy feature documentation.

## Tests

```bash
python -m unittest discover -s tests -p 'test_hil_grid.py' -v
```
