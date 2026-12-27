# Stereo Lab

Stereo Lab captures a pair of webcams in the browser and computes a live stereo disparity map with OpenCV.

## Run with Docker

```sh
docker compose up -d --build
```

Follow application and camera diagnostics with:

```sh
docker compose logs -f stereo_app
```

Browser camera events appear as `browser_camera` entries. They include permission, device enumeration, each camera open result, track state, and browser error details. Frame upload and OpenCV processing results appear as `disparity` entries. Camera device IDs are not written to the logs.

Open <http://localhost:5000>. The stereo monitor can capture its selected pair in the browser or directly from configured Docker/Linux camera slots; choose the source in the control bar. The multi-camera monitor also supports both sources; its source is selected with the gear button beside the language selector.

For Linux/Docker capture, the camera settings panel lists currently verified `/dev/video` devices. Use **Rescan and assign cameras** to probe the devices again and assign the first three working cameras to slots 1–3; saved assignments are left unchanged until you use this action.

The interface is available in English and Hungarian. Use the **EN / HU** selector in the page header; the selected language is remembered in this browser.

### Interface Layout

Both pages share a sticky top bar. It holds the Stereo Lab brand, the **Stereo monitor / Multi-camera monitor** page switcher, a connection status pill, the **EN / HU** language toggle, and the gear button for camera settings. The shared design tokens and components (buttons, form fields, toggle switches, sliders, and dialogs) are in `templates/_theme.html`, and both pages include it.

On the stereo monitor, the control bar groups the **Left** and **Right** camera selectors with a refresh icon, then **Detailed settings** and **Connect cameras**. Every settings dialog has a sticky header with a close (×) button and a sticky footer for its actions, so **Apply** and **Cancel** stay visible while you scroll. Inside **Detailed settings**, a row of shortcuts opens **Depth tools**, **Pose tracking**, **Camera hardware**, and **Camera calibration**. On the multi-camera monitor, **Processing**, **ChArUco global calibration**, and **TAP-Net temporal tracking** appear as cards; the last two collapse.

Camera source is a browser-local preference, so remote users can select **Browser cameras** to use webcams attached to their own computers while local users select **Docker / Linux devices** to use cameras attached to the server. In the Stereo monitor, Docker mode uses the selected active camera slots and the server's `/dev/videoN` capture workers; browser mode uses the browser's device list. A browser's source choice is remembered only in that browser; camera slot labels, indexes, and Active checkboxes are shared by the server.

The multi-camera monitor uses 1 to 16 slots. Device indexes are unique integers from 0 to 31. On startup, the server probes `/dev/video0` through `/dev/video31` and accepts only devices that open and return a frame. If the shared camera settings are absent, invalid, or point to devices that are no longer functional, the first three detected cameras are assigned to active slots automatically. If no usable device is detected, the default four-slot setup is retained. Valid saved mappings are preserved. The camera settings dialog lists every detected Docker/Linux video device.

In browser mode, an index is the position in the video-device list reported to that user's browser. Grant webcam permission and use `localhost` or HTTPS; remote users need HTTPS for browser webcam access. The browser's device IDs are not written to server configuration. Browser index choices are stored in that browser and follow the current slot count.

In Docker/Linux mode, index N opens `/dev/videoN` inside the container. Compose runs the app as a privileged container so it can access video devices made available to the Docker host, and persists the shared camera mapping at `./camera-config/cameras.json`. The host must expose each `/dev/videoN` node to Docker; `privileged` cannot make a USB device attached to a different host or WSL environment appear. Every Active camera is read by a retrying server capture worker and its MJPEG preview is available to clients. This exposes server-attached cameras to every user who can access the app; use appropriate network access controls when deploying it remotely.

On Windows 11 with WSL2 and Docker Desktop, open an elevated PowerShell window in the project folder and run `.\run.ps1`. The script finds connected USB devices with hardware ID `114d:23fb`, binds devices that are not already shared, attaches devices that are not already attached using usbipd auto-attach, then runs the GPU Compose build. It requires `usbipd-win`, Docker Desktop, and WSL2; after passthrough, Docker must be able to see the corresponding `/dev/video*` nodes. When a camera is attached to WSL, Windows browsers may no longer enumerate it: choose **Docker / Linux devices** in the Stereo monitor to use the camera through the container. Camera opens and frame reads are retried automatically; use **Rescan and assign cameras** after reconnecting or when Linux device indexes change. If USB passthrough is unavailable, choose Browser cameras; browser capture does not require USB passthrough.

Open **Detailed settings** to tune StereoSGBM when the depth map is too noisy, misses useful detail, or needs a different search span or display palette. Hover over a setting for a short explanation of its effect. With both cameras connected, select **Start preview** to see a separate live disparity preview calculated from the draft values; it does not change the main depth view or the active settings. Adjustments update the preview as it runs. Choose **Apply settings** to save the current values, or **Cancel**, **Close**, or Escape to discard the draft and restore the last applied values. The disparity view scales with the available layout, and clicking either live camera feed or the disparity image opens that view full screen. Press Escape to leave full screen.

### Multi-Camera Monitor

Open **Multi-camera monitor** from the shared **Pages** panel on either page for a live preview of the configured cameras. One camera fills the page; additional cameras wrap across the grid. Use the gear button in the top bar to select the capture source, add slots with **Add camera** or remove them with the trash icon (1 to 16 slots), and map each slot to an index, custom label, and Active switch. On narrow screens, each slot is shown as a card instead of a table row. Press **Connect active cameras** to start enabled feeds or **Disconnect cameras** to release them. The shared settings are atomically saved to `config/cameras.json` in the container and persisted to the host `./camera-config` folder by Compose.

Choose a processing mode under the grid: **Preview**, **Multi-view stereo**, **Thermal fusion**, **Thermal stereo**, or **Visual SLAM**. Preview only shows the live grid. The other modes add a server-rendered output. Browser mode uploads frames from this computer while a processing mode is active. Docker mode processes the frames already captured on the server. Multi-view stereo and thermal stereo need two camera frames and show an error when fewer are available. Preview and visual SLAM still run with one camera. Thermal fusion needs one RGB camera and at least one other camera marked as thermal.

Multi-view stereo matches ORB or SIFT features against a reference camera, draws inlier matches and epipolar lines, and triangulates a sparse 3D reference. It is not a dense mesh. Thermal fusion estimates a homography and overlays a translucent thermal colormap on the RGB view, with an optional picture-in-picture. Thermal stereo applies CLAHE and then StereoSGBM; the disparity colors follow the stereo-page palette. Metric distance still requires checkerboard calibration on the stereo page. Visual SLAM draws optical-flow vectors and a relative path from the selected odometry camera. Processing settings, flow state, and calibration are held in memory and reset when the app restarts.

**ChArUco global calibration** prints or displays a board from **Open board**. Show it to at least two cameras, capture four or more varied views, and choose **Calibrate cameras**. The reference camera becomes the origin of one coordinate system. OpenCV ArUco support comes from `opencv-contrib-python`. Network camera streams (RTSP, SRT, NDI, WebRTC) are not implemented.

**TAP-Net temporal tracking** runs live point tracking on the selected camera inputs and on the composite output, a tiled mosaic of every active camera. Enable it, choose the targets, the tracker, the number of points per target, and how many frames a hidden point is kept alive, then choose **Save tracking targets**. With the cameras connected, the tracked output appears under the form. Green points are visible. Orange rings are points predicted through an occlusion from their last velocity. The status line reports visible and predicted points per target and which tracker is active. In browser mode, frames are uploaded while tracking is enabled, even in Preview mode.

The tracker can be **Automatic**, **TAPIR (TAP-Net)**, or **Lucas-Kanade**. TAPIR is Google DeepMind's TAP-Net-family model. It runs over a sliding window of the last eight frames at 256 × 256, and uses the model's occlusion and uncertainty outputs to decide visibility. Automatic uses TAPIR when it is installed and its checkpoint is present; otherwise it falls back to pyramidal Lucas-Kanade optical flow with a forward-backward consistency check. If TAPIR fails while running, tracking switches to Lucas-Kanade and the status line shows why. Settings and tracks are held in memory and reset when the app restarts. See [TAP-Net / TAPIR setup](#tap-net--tapir-setup).

### Camera Hardware Controls

Open **Detailed settings** > **Camera hardware** while the stereo pair is connected. Choose the left or right input, then select a discovered camera device to switch that input without stopping the other stream. The panel reads each active video track's browser-reported capabilities and creates controls for the options that camera and browser expose, including supported focus/white-balance/exposure modes, numeric controls such as focus distance, zoom, brightness, and frame rate, and supported width/height values. Changes apply immediately to the selected camera; **Reset device controls** asks the browser to restore its defaults for that track.

These are Web Media Capture controls, not direct USB or manufacturer-driver access. Available controls depend on the webcam model, operating system, browser, and driver; autofocus, depth settings, manual exposure, and other controls may be absent or rejected by a device. A browser device ID is shown for identification and can be selected from the discovered-device list, but it is opaque, privacy-scoped, and cannot be edited into a USB serial number, vendor/product ID, or arbitrary hardware ID. Vendor-specific settings require the camera manufacturer's software or a native application. Stereo Lab calculates depth from the two video streams, so a camera's proprietary depth API is only usable if the browser exposes it as a supported video capability.

Camera hardware controls on the stereo monitor use browser Web Media Capture. The multi-camera monitor's Docker/Linux source instead uses OpenCV to read the mapped video devices inside the container; it does not expose browser hardware controls.

## Camera Calibration and Measurement

Connect both cameras, then open **Detailed settings** > **Camera calibration**. The default **Checkerboard (metric distance)** mode keeps working with 9 x 6 inner corners (10 x 7 squares). Use **Download PDF** for a vector target with the configured physical square size, or **Print target** to open the SVG. Print at actual size; the default square is 18 mm. **Full-screen target** enlarges the checkerboard in the app. You can also open the phone target URL on a phone and show it full-screen to both cameras. For a screen target, measure one displayed square with a ruler and enter that physical size in **Square size (mm)**. For phone access, replace `localhost` in the URL with the PC's local network IP address and keep both devices on the same Wi-Fi network.

Choose **ChArUco board (metric distance, phone-friendly)** for a more forgiving target, especially from phone screens. Configure squares across (default 7), squares down (default 5), square size in mm (default 12.0), marker-to-square ratio (default 0.72), and the ArUco dictionary (`DICT_4X4_50`, `DICT_5X5_100`, or `DICT_6X6_250`). The modal previews the high-contrast board with a white quiet zone of at least one square. The **Show on phone / display** view opens a dedicated full-screen-friendly page with a physical ruler scale check: measure the blue reference bar with a ruler and adjust the screen scale until it matches, and the board squares render at their true millimetre size. Partial board visibility is supported (at least 6 shared ChArUco corners), corners are refined to subpixel accuracy, and frames with motion blur or glare are rejected using a local corner sharpness/glare check. Live previews overlay detected ChArUco IDs or checkerboard corners and show green/amber/red quality indicators.

For target-free setup, choose **Feature alignment (no target)** instead. Keep the stereo rig fixed and point both cameras at the same detailed scene. Either use **Align from current pair** for a single-click alignment, or collect **6–12 frames** with **Accumulate frames (target-free)** (automatic capture over a few seconds) or manually with **Add frame** and **Calibrate accumulated frames**. Frames come from live Browser cameras, Docker/Linux devices, or Dual webcam (HIL) snapshots. Before feature extraction each pair gets per-channel gain/bias matching between Left and Right plus CLAHE. SIFT, RootSIFT, and ORB keypoints are bucketed over an 8×6 spatial grid so a textured shelf cannot drown out blank walls, then matched with a bidirectional Lowe ratio test (0.75) and mutual cross-check. Multiple seeded `cv2.USAC_MAGSAC` trials estimate the fundamental matrix; the hypothesis minimizing median Sampson error and p90 vertical row disparity wins. Rectification homographies are computed with `cv2.stereoRectifyUncalibrated`, center-anchored, and validated for determinant, condition number, and corner bounds; residual vertical error above 0.5 px is refined with the same robust row-affine shift/roll/scale math used by markerless drift auto-correction. Horizontal parallax is measured from rectified inliers; a configurable percentile (default 20th, background-anchored) becomes `parallaxShiftPx`, while the median is used for zero-parallax Anaglyph 3D convergence. If the median parallax is strongly negative the dialog suggests a one-click **Swap L/R**.

The active uncalibrated rectification and horizontal shift are applied automatically to Disparity, Anaglyph 3D, and Depth blur in `/api/disparity` and the live MJPEG stream. Target-free alignment cannot determine real-world scale, so metric point-distance remains locked; the optional **Scale by known distance (m)** field applies a single-point scale override (using the selected disparity-map point when available, otherwise the image centre) for relative distance estimates. The dialog and `X-Temporal-Data` header expose the active vertical error, inlier count, and parallax shift. It needs shared textured areas and enough visible detail; CLAHE may help dim images, but cannot recover detail lost to darkness, blur, or noise. Keep the cameras fixed and recalibrate if they move.

Feature matching runs on the CPU. The `opencv-contrib-python` wheel used by this project does not include CUDA support, and enabling Docker's NVIDIA runtime alone does not make OpenCV operations use the GPU. See [GPU acceleration](#gpu-acceleration) for what the GPU build does accelerate.

Start camera capture and open calibration to see both live camera views and the live stereo disparity composite. Keep the board visible in both cameras; for ChArUco a partially visible board with at least 6 shared corners is accepted. If automatic detection misses a checkerboard, drag a box around the full board in each camera preview and retry; the app searches the full image as a fallback. Move and tilt the board through varied positions and distances, capturing each useful pose with **Capture board view**. The pose-diversity panel tracks coverage across image quadrants, tilt angles, and distances while you collect views. The app needs eight accepted paired views before it estimates both cameras, stereo geometry, and rectification. **Inspect / drop outlier frames** lists captured frames with per-view RMS reprojection error, inlier ratio, and outlier flags; dropping a frame automatically recalculates the model. Configure **Max timestamp skew (ms)** to exclude unsynchronized pairs on phone or rolling-shutter setups.

Calibration uses a geometry-agnostic stochastic pipeline with no assumption about camera layout (side-by-side, vertical, diagonal, or tilted): per-camera intrinsics via diverse-subset consensus with robust reprojection scoring, relative pose initialization via essential-matrix/PnP consensus with outlier rejection, joint robust Levenberg-Marquardt bundle adjustment (Cauchy/Huber loss) over intrinsics, extrinsics, and board poses, then full stereo rectification along the true baseline vector. The calibrated result reports per-view RMS error, inlier ratio, baseline vector in millimetres, and relative Euler angles (roll, pitch, yaw in degrees), and stores `targetType` (`checkerboard` or `charuco`) plus full extrinsics with safe defaults for older configs. Keep the camera rig fixed while collecting views and during later measurement. Calibration applies to the captured camera resolution; recalibrate if the resolution changes. Captured views and calibration are held in app memory and are cleared when the app container restarts. **Reset calibration** clears the current model and captured views.

After calibration, click a point on the live **Disparity map**. A marker appears and the metric distance and local disparity refresh with each processed frame. The estimate uses a small neighborhood around the selected pixel; textureless, occluded, reflective, or otherwise unmatched areas may have no reliable result. A valid metric estimate depends on a rigid, synchronized stereo pair, the correct checkerboard cell size, and varied calibration views. It is an estimate, not a substitute for a depth sensor or a verified measurement instrument.

### Pose Estimation and Spatial Tracking

Open **Detailed settings** > **Pose tracking** to enable YOLOv8 Nano Pose, choose a confidence threshold, and display the skeleton on the left camera, right camera, disparity composite, or all three views. The model downloads automatically the first time pose estimation is enabled; the container needs internet access for that first download. The Docker image uses CPU-only PyTorch and does not include CUDA runtime support. Pose inference runs on the CPU and reduces the available frame rate, especially when displaying both camera feeds. The model is loaded only when pose estimation is first used.

Pose landmarks provide 2D tracking without calibration. Metric 3D joint coordinates and distance labels require checkerboard or ChArUco stereo calibration at the current camera resolution; feature alignment alone does not provide real-world scale. Each landmark uses a small local disparity neighborhood, so joints on occluded, textureless, or mismatched regions may not have a 3D estimate. Right-camera landmarks are transformed into rectified stereo coordinates before depth lookup. This tracking output is a visual estimate and should not be used as a safety-rated measurement or control input.

### Output Views and Live MJPEG Stream

The selector in the **Disparity map** header switches the processed view and applies it immediately:

- **Disparity** is the color-coded StereoSGBM map.
- **Anaglyph 3D** combines the left camera's red channel with the right camera's green and blue channels for red-cyan glasses. It uses rectified frames when a calibration matches the resolution.
- **Depth blur** keeps pixels whose disparity is above the foreground threshold sharp and blurs the rest, using a feathered mask. Disparity holes count as background.

Tune the blur threshold and strength in **Detailed settings** > **Depth tools**. **Live MJPEG** opens `/api/stereo/stream`, which re-broadcasts whatever the stereo monitor is currently producing to any number of viewers (browser tab, OBS browser source, VLC). It updates only while a stereo monitor tab is connected and processing.

### Object Detection with Distance

In **Depth tools** > **Object detection**, enable YOLOv8 Nano object detection, set the confidence, and choose to display boxes on the left camera, the disparity view, or both. The model (`yolov8n.pt`) downloads on first use. Each box is mapped into rectified coordinates, and the median disparity of its central 40% gives the label, such as `person - 2.40 m`. Metric distance requires checkerboard calibration at the current resolution; otherwise boxes show the class and confidence only. Detection runs on the GPU when CUDA PyTorch is installed, and on the CPU otherwise, which reduces the frame rate.

### Temporal Tracking, Depth Smoothing, and Drift Correction

**Depth tools** > **Temporal tracking (TAP-Net)** stabilizes the live depth view:

- **Temporal depth smoothing** blends each new disparity value with its recent history and fills short holes from the last valid value, for up to **Occlusion hold** frames. Pixels where the image changed are not blended, so moving objects do not leave trails.
- **Track the measured point** makes the measurement marker follow the clicked surface with the selected tracker (TAPIR or Lucas-Kanade). It smooths the reported distance and keeps showing the last reliable value, marked *held through occlusion*, while the point is briefly hidden. Click again to choose a new point.
- **Markerless drift auto-correction** detects vertical row misalignment between the rectified cameras from ORB stereo matches, for example after a bump or thermal expansion. It applies a gradual offset, scale, and roll correction to the right image. The readout under the depth view shows the remaining row error and the applied correction. This works without a checkerboard and also on uncalibrated pairs. It does not re-estimate the metric baseline, so recalibrate after a large physical change.

Changing these settings resets the temporal state. The preview in Detailed settings and the measurement API stay unfiltered.

### 3D Point Cloud and Mesh Export

With checkerboard calibration active at the current resolution, **Export point cloud (.ply)** reprojects the current frame pair with `cv2.reprojectImageTo3D` and the Q matrix, then downloads a binary PLY of colored points. **Export mesh (.ply)** downloads a triangle mesh instead:

- **Depth grid mesh** (built in) connects neighbouring depth pixels and skips faces across depth jumps over 5%.
- **Poisson (Open3D)** runs Poisson surface reconstruction for a watertight surface. It requires building with `INSTALL_OPEN3D=1`.

Coordinates are in metres in the OpenCV left-camera frame (X right, Y down, Z forward). Points farther than 15 m are dropped. Blender, MeshLab, CloudCompare, Unity, and Unreal can import the files; you may need to flip the Y axis.

StereoSGBM calculates relative disparity. Stereo rectification corrects lens distortion and camera alignment using the calibration, while the known checkerboard scale and measured baseline allow the app to estimate metric distance. Matcher tuning alone cannot correct a moving rig, unsynchronized cameras, poor calibration views, or an incorrectly measured target.

If no cameras appear, grant the site camera permission and reload the page.

## GPU Acceleration

The default image is CPU-only. On a machine with an NVIDIA GPU and the NVIDIA Container Toolkit (or Docker Desktop with WSL2 GPU support), build with the GPU override:

```sh
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

This installs CUDA PyTorch (`TORCH_VARIANT=cu128`) and TAPIR, and reserves the GPU for the container. YOLOv8 pose, object detection, and TAPIR then run on `cuda:0` automatically. **Depth tools** shows the active devices, and so does `GET /api/acceleration`.

StereoSGBM stays on the CPU because the pip OpenCV wheel has no CUDA. If you replace it with a CUDA-enabled OpenCV build, the app detects `cv2.cuda` and uses `cv2.cuda.createStereoSGM` with GPU matrices when the disparity range is 64, 128, or 256. It falls back to the CPU for other ranges or on error. The processing readout shows `CPU` or `CUDA` for each frame.

Build arguments:

| Argument | Default | Effect |
| --- | --- | --- |
| `TORCH_VARIANT` | `cpu` | PyTorch wheel variant, for example `cu128` |
| `INSTALL_TAPNET` | `0` | `1` installs the TAPIR PyTorch code (`--no-deps`, plus `einshape` and `dm-tree`) |
| `INSTALL_OPEN3D` | `0` | `1` installs Open3D for Poisson mesh export |

## TAP-Net / TAPIR Setup

1. Build with `INSTALL_TAPNET=1`. The GPU override sets it already; for CPU use `docker compose build --build-arg INSTALL_TAPNET=1`.
2. Download a PyTorch TAPIR or BootsTAPIR checkpoint (`.pt`) from the [google-deepmind/tapnet](https://github.com/google-deepmind/tapnet) repository's checkpoint list.
3. Save it as `./models/tapir_checkpoint.pt`. Compose mounts `./models` at `/app/models`, and `TAPNET_CHECKPOINT` points at the file.
4. Choose **Automatic** or **TAPIR** as the tracker. The model loads on first use.

TAPIR is accurate through occlusions but heavy: on a CPU, expect well under one update per second per target. Use a GPU, or fewer targets and points, for live use. Without a checkpoint, all tracking features work with the Lucas-Kanade fallback.

## API Additions

| Endpoint | Purpose |
| --- | --- |
| `GET/POST /api/output-settings` | Output view (`disparity`, `anaglyph`, `bokeh`), `bokehThreshold` (0.05-0.95 of the disparity range), `bokehBlur` (odd, 5-75) |
| `GET/POST /api/detection-settings` | `enabled`, `view` (`left`, `composite`, `both`), `confidence` |
| `GET/POST /api/temporal-settings` | `enabled`, `smoothing`, `holdFrames`, `trackMeasurement`, `autoCorrect`, `backend`; GET also reports the drift status |
| `GET/POST /api/tap-settings` | Multi-camera tracking targets, `backend`, `maxPoints`, `holdFrames` |
| `GET /api/tap/output?clientId=&source=` | MJPEG stream of the tracked targets |
| `GET /api/tap/status?clientId=` | Per-target visible and predicted point counts |
| `GET /api/stereo/stream` | MJPEG re-broadcast of the stereo output |
| `POST /api/pointcloud` | `left`, `right` images; `format=points\|mesh`, `meshMethod=grid\|poisson`; returns PLY |
| `GET /api/acceleration` | CUDA/OpenCV/PyTorch/Open3D availability |

`/api/disparity` responses also carry `X-Detection-Data`, `X-Temporal-Data`, `X-Stereo-Backend`, and `X-Output-View` headers. `X-Measurement` includes the tracked `point`.

## Dual Live Webcam Source (HIL webcam-layer)

Stereo Lab can ingest live dual camera feeds from the HIL webcam stack instead of
local browser/USB devices. Configure the connector through environment variables
(see `.env.example`; no host or domain is hardcoded in the app):

```bash
WEBCAM_BASE_URL=https://webcam.example.com      # public link for fine V4L2 tuning
WEBCAM_PUBLIC_URL=https://webcam.example.com    # alias used for UI link
WEBCAM_INTERNAL_URL=http://127.0.0.1:8079       # server-side fetch base (self-signed TLS accepted)
STEREO_LEFT_CAM=cam0
STEREO_RIGHT_CAM=cam1
```

The Stereo Lab UI adds a **Dual webcam (HIL)** capture source. It discovers
cameras from `${WEBCAM_INTERNAL_URL}/cameras.json` and calibration data from
`/api/calibration`, lets you pick Left/Right cameras (with one-click **Swap
L/R**), streams both live MJPEG feeds server-side through `/api/webcam/<cam>/stream`
(no browser TLS/CORS issues), captures live frame pairs via `/api/webcam/<cam>/snapshot`
into the existing disparity/anaglyph/depth pipeline, and links to the webcam UI
for V4L2 tuning.

Server-side connector endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /api/webcam/config` | Discovered cameras, configured Left/Right defaults, public/internal URLs, calibration summary |
| `GET /api/webcam/calibration` | Proxy of upstream `/api/calibration` (internal first, public fallback) |
| `GET /api/webcam/<cam>/stream` | Unbuffered MJPEG proxy (`cam0`..`cam3`) |
| `GET /api/webcam/<cam>/snapshot` | JPEG snapshot proxy for frame-pair capture |
| `GET /api/webcam/<cam>/state` | Upstream µStreamer state proxy |
| `GET /healthz` | Container health endpoint |

The `/multi-camera` monitor also offers a **HIL website** capture source. It
discovers all live cameras from the server-side `/api/webcam/config` proxy
(defaulting to `WEBCAM_INTERNAL_URL`, editable per browser as a custom HIL base
URL), auto-populates up to 16 active camera cards with model / `by-path` / USB
port metadata, streams each selected camera through `/api/webcam/<cam>/stream`,
and feeds HIL snapshots into the Processing, ChArUco calibration and TAP-Net
tracking pipelines without browser CORS or TLS issues. All camera grids update
keyed DOM nodes and text badges in place so background polls never rebuild
cards or restart active MJPEG streams.

The separate **webcam-layer** app (dedicated webcam hostname) lives in
[`webcam-layer/`](./webcam-layer/) with its own minimal 2-stage Dockerfile,
Compose layer, dark multi-camera grid UI and 4-layer V4L2 calibration console.
The existing Stereo Lab app, routes, templates and tests remain the root app.
