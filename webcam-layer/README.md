# HIL Studio — `webcam-layer/` (dedicated webcam host)

Minimal, self-contained webcam streaming + calibration layer stored inside the
`stereo-viewer` repository. It proxies the HIL hardware backend's `ustreamer`
instances, serves the live camera inventory, and renders a professional dark
broadcast/lab console with a 4-layer per-camera V4L2/µStreamer settings drawer.

The root `Dockerfile` in this repository is the restored **Stereo Lab** app;
this folder owns the separate webcam-layer app (configure its domain with
`WEBCAM_DOMAIN`).

## Routes

| Route | Description |
| --- | --- |
| `/` | Dark multi-camera grid (`cam0`..`cam3`): live status dot, model, USB port/`by-path`, format/encoder/actual FPS, snapshot, fullscreen, alignment overlays (rule of thirds, crosshair, horizon grid), per-camera settings drawer; stereo side-by-side mode for cam0+cam1. Inventory/state polling patches keyed cards in place (no page reload, no MJPEG `src` resets) and retries stream errors with a fresh token after 2s |
| `/cameras.json` | Live passthrough of the backend inventory (`X-Inventory-Source: upstream\|fallback`) |
| `/cam0/`..`/cam3/` | Unbuffered reverse proxy to upstream ustreamer: `/camN/`, `/camN/stream`, `/camN/state`, `/camN/snapshot` |
| `/api/calibration` | Exportable JSON calibration state/presets/live control schema (`?download=1` attachment) |
| `/api/cameras/<slot>/controls` | `GET` live allowlisted V4L2 controls (`min/max/step/default/value/menu`, `supported`, `reason`); `POST {control,value}` or `{values:{...}}` |
| `/api/calibration/presets` | `GET` list; `POST {camera,name,action: save\|load\|delete}` named JSON presets per physical `by-path` |
| `/api/calibration/copy` | `POST {from,to}` stereo matching copy (exposure, white balance, gain, sharpness) |
| `/api/calibration/reset` | `POST {camera}` reset hardware controls to V4L2 defaults |
| `/healthz` | `200 ok` |

## 4-Layer Settings & Calibration Console

1. **Layer 1 — Exposure & Sensor:** exposure mode (auto/manual), exposure time
   absolute, gain, ISO/sensitivity, backlight compensation, anti-flicker power
   line frequency (Disabled / 50 Hz / 60 Hz).
2. **Layer 2 — Color & Image:** brightness, contrast, saturation, hue, gamma,
   sharpness, auto/manual white balance, color temperature (Kelvin).
3. **Layer 3 — Optics & Geometry:** auto/manual focus, focus absolute,
   zoom/pan/tilt, software preview orientation (`0°`/`90°`/`180°`/`270°`),
   horizontal/vertical software flip, stereo role (`Unassigned`/`Left`/`Right`).
4. **Layer 4 — Calibration & Profiles:** save/load/delete named JSON presets per
   physical `by-path`; one-click **Copy cam0 settings → cam1**; copy from other
   camera; reset hardware defaults; exportable `/api/calibration` JSON.

Controls not reported by a sensor are returned with `supported: false` and a
clear reason badge (e.g. `Not reported by sensor`, `Inactive on this sensor`)
instead of failing. Hardware access goes through a safe allowlisted bridge
(`subprocess.run([...], shell=False)` with `/dev/videoN` validation and an
explicit control allowlist); no user input is ever shell-interpolated. When the
container has no `/dev/video*` nodes, set `V4L2_BRIDGE_URL` to an allowlisted
remote bridge; otherwise hardware controls are disabled and software settings /
presets still work.

## Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `BIND_IP` | `127.0.0.1` | Compose host bind IP (set to host IP in deployment; never `0.0.0.0`) |
| `PORT` | `8079` | Container listen port |
| `WEBCAM_DOMAIN` | required in Compose | Traefik `Host(...)` value |
| `PROXY_NETWORK` | `traefik-public` | External Traefik Docker network |
| `PROXY_ENTRYPOINT` | `websecure` | Traefik HTTPS entrypoint |
| `CERT_RESOLVER` | `letsencrypt` | Traefik ACME resolver |
| `BACKEND_HOST` | `127.0.0.1` | Upstream HIL hardware backend host/IP |
| `BACKEND_CAM_PORTS` | `8080,8081,8082,8083` | Upstream ustreamer ports for cam0..cam3 |
| `BACKEND_INVENTORY_PORT` | `8079` | Upstream inventory port (`/cameras.json`) |
| `CAM_INVENTORY_URL` | derived | Optional full inventory URL override |
| `V4L2_BRIDGE_URL` | empty | Optional remote allowlisted V4L2 bridge base URL |
| `CALIBRATION_STATE_FILE` | `/app/state/hil-calibration.json` | Persistent calibration/software/display-name JSON store (named volume) |
| `WEBCAM_STATE_VOLUME` | `webcam-layer-state` | Named Docker volume holding the persistent state file |

## Build / Run

```bash
cd webcam-layer
cp .env.example .env
docker compose config
docker compose up -d --build
curl -sS http://127.0.0.1:8079/healthz
curl -sS http://127.0.0.1:8079/cameras.json
curl -sS http://127.0.0.1:8079/api/calibration
python -m unittest discover -s tests -p 'test_*.py' -v
```

## cloud-zephyr deployment notes

- `webcam-layer/Dockerfile` is a minimal 2-stage `python:3.11-slim` image,
  non-root `app` user, `EXPOSE 8079`, `HEALTHCHECK /healthz`.
- `webcam-layer/docker-compose.yml` attaches to `${PROXY_NETWORK}` with
  `Host(\`${WEBCAM_DOMAIN}\`)`, `${PROXY_ENTRYPOINT}`, `${CERT_RESOLVER}`,
  `flushinterval=-1`, and **no `cloudflare-only@file` middleware**.
- Because cloud-zephyr's remote builder always builds a repository-root
  `Dockerfile`, publish this folder as a dedicated deployment branch (root =
  contents of `webcam-layer/`) or point a dedicated repo at it; the production
  environment supplies `BIND_IP`, `WEBCAM_DOMAIN`, `BACKEND_HOST`,
  `BACKEND_CAM_PORTS` and optional `V4L2_BRIDGE_URL` via deploy env vars.
- Publish `WEBCAM_DOMAIN` as an unproxied grey-cloud DNS-only `A` record to the
  host's Tailscale IP and add an explicit `http_status:404` cloudflared ingress
  rule before the wildcard so video never traverses Cloudflare's proxy/tunnel.
