"""Geometry-agnostic stochastic stereo calibration pipeline.

Stages:
  A. Per-camera intrinsics via diverse-subset consensus (coverage + tilt entropy)
     with robust reprojection scoring.
  B. Relative pose initialisation from synchronized stereo pairs using
     USAC_MAGSAC/RANSAC essential-matrix consensus + PnP pose pairs, with
     outlier frame rejection.
  C. Joint robust Levenberg-Marquardt bundle adjustment (Cauchy/Huber IRLS)
     over K/dist left+right, relative R/t and per-view board poses.
  D. Full stereo rectification along the true baseline vector t, producing
     maps compatible with the existing live Stereo composite / disparity view.

The checkerboard and ChArUco targets both feed the same pipeline; all coordinate
conventions keep OpenCV's X_right = R @ X_left + t relation.
"""

from __future__ import annotations

import base64
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CHARUCO_DICTIONARIES = {
    'DICT_4X4_50': cv2.aruco.DICT_4X4_50,
    'DICT_5X5_100': cv2.aruco.DICT_5X5_100,
    'DICT_6X6_250': cv2.aruco.DICT_6X6_250,
}
DEFAULT_CHARUCO_PARAMS = {
    'squaresAcross': 7,
    'squaresDown': 5,
    'squareSizeMm': 12.0,
    'markerRatio': 0.72,
    'dictionary': 'DICT_4X4_50',
}
CHARUCO_MIN_CORNERS = 6
SHARPNESS_MIN = 180.0
SHARPNESS_GOOD = 700.0
GLARE_MAX = 0.80
GLARE_GOOD = 0.62
INLIER_THRESHOLD_PX = 3.0


# ---------------------------------------------------------------------------
# Target parsing / rendering / detection
# ---------------------------------------------------------------------------

def validate_charuco_params(data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = data or {}
    defaults = DEFAULT_CHARUCO_PARAMS

    def int_param(name: str, minimum: int, maximum: int) -> int:
        raw = data.get(name, defaults[name])
        if isinstance(raw, bool):
            raise ValueError(f'{name} must be an integer.')
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise ValueError(f'{name} must be an integer.') from None
        if value < minimum or value > maximum:
            raise ValueError(f'{name} must be between {minimum} and {maximum}.')
        return value

    def float_param(name: str, minimum: float, maximum: float) -> float:
        raw = data.get(name, defaults[name])
        if isinstance(raw, bool):
            raise ValueError(f'{name} must be numeric.')
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f'{name} must be numeric.') from None
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f'{name} must be between {minimum} and {maximum}.')
        return value

    squares_across = int_param('squaresAcross', 3, 15)
    squares_down = int_param('squaresDown', 3, 12)
    square_size_mm = float_param('squareSizeMm', 5.0, 100.0)
    marker_ratio = float_param('markerRatio', 0.4, 0.9)
    dictionary = str(data.get('dictionary', defaults['dictionary'])).strip()
    if dictionary not in CHARUCO_DICTIONARIES:
        raise ValueError('dictionary must be DICT_4X4_50, DICT_5X5_100, or DICT_6X6_250.')
    return {
        'squaresAcross': squares_across,
        'squaresDown': squares_down,
        'squareSizeMm': square_size_mm,
        'markerRatio': marker_ratio,
        'dictionary': dictionary,
    }


def make_charuco_board(params: Dict[str, Any]):
    clean = validate_charuco_params(params)
    marker_size = clean['squareSizeMm'] * clean['markerRatio']
    dictionary = cv2.aruco.getPredefinedDictionary(CHARUCO_DICTIONARIES[clean['dictionary']])
    return cv2.aruco.CharucoBoard(
        (clean['squaresAcross'], clean['squaresDown']),
        float(clean['squareSizeMm']),
        float(marker_size),
        dictionary,
    )


def render_charuco_board_image(params: Dict[str, Any], pixels_per_square: int = 140) -> np.ndarray:
    clean = validate_charuco_params(params)
    board = make_charuco_board(clean)
    width = int(clean['squaresAcross'] * pixels_per_square)
    height = int(clean['squaresDown'] * pixels_per_square)
    return board.generateImage((width, height), marginSize=0, borderBits=1)


def render_charuco_board_svg(params: Dict[str, Any], quiet_zone_squares: float = 1.0) -> str:
    """Render a white-bordered SVG with >= 1 square quiet zone and physical mm units."""
    clean = validate_charuco_params(params)
    board_image = render_charuco_board_image(clean, 140)
    encoded, png = cv2.imencode('.png', board_image)
    if not encoded:
        raise ValueError('Could not encode the ChArUco board preview.')
    quiet = max(1.0, float(quiet_zone_squares))
    board_mm_w = clean['squaresAcross'] * clean['squareSizeMm']
    board_mm_h = clean['squaresDown'] * clean['squareSizeMm']
    quiet_mm = quiet * clean['squareSizeMm']
    total_w = board_mm_w + 2 * quiet_mm
    total_h = board_mm_h + 2 * quiet_mm
    data = base64.b64encode(png.tobytes()).decode('ascii')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w:.3f}mm" height="{total_h:.3f}mm" '
        f'viewBox="0 0 {total_w:.3f} {total_h:.3f}" shape-rendering="crispEdges">'
        f'<rect x="0" y="0" width="{total_w:.3f}" height="{total_h:.3f}" fill="#ffffff"/>'
        f'<image x="{quiet_mm:.3f}" y="{quiet_mm:.3f}" width="{board_mm_w:.3f}" height="{board_mm_h:.3f}" '
        f'href="data:image/png;base64,{data}" preserveAspectRatio="none"/>'
        f'<rect x="0.25" y="0.25" width="{total_w - 0.5:.3f}" height="{total_h - 0.5:.3f}" '
        f'fill="none" stroke="#d0d0d0" stroke-width="0.3" vector-effect="non-scaling-stroke"/>'
        '</svg>'
    )


def corner_quality(gray: np.ndarray, points: np.ndarray) -> Dict[str, Any]:
    """Motion-blur / glare quality check using local corner sharpness."""
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    if pts.size == 0:
        return {'sharpness': 0.0, 'glare': 0.0, 'level': 'red', 'accepted': False,
                'message': 'No corners detected.'}
    height, width = gray.shape[:2]
    sharpness_values = []
    glare_values = []
    radius = 8
    for x, y in pts:
        cx, cy = int(round(float(x))), int(round(float(y)))
        x0, x1 = max(0, cx - radius), min(width, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(height, cy + radius + 1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        patch = gray[y0:y1, x0:x1]
        sharpness_values.append(float(cv2.Laplacian(patch, cv2.CV_64F).var()))
        glare_values.append(float(np.mean(patch >= 250)))
    if not sharpness_values:
        return {'sharpness': 0.0, 'glare': 0.0, 'level': 'red', 'accepted': False,
                'message': 'Corners are outside the image bounds.'}
    sharpness = float(np.median(sharpness_values))
    glare = float(np.median(glare_values))
    accepted = sharpness >= SHARPNESS_MIN and glare <= GLARE_MAX
    if not accepted:
        reasons = []
        if sharpness < SHARPNESS_MIN:
            reasons.append('motion blur or low corner sharpness')
        if glare > GLARE_MAX:
            reasons.append('glare / overexposure')
        level = 'red'
        message = 'Rejected: ' + ' and '.join(reasons) + '.'
    elif sharpness >= SHARPNESS_GOOD and glare <= GLARE_GOOD:
        level = 'green'
        message = 'Sharp corners, low glare.'
    else:
        level = 'amber'
        message = 'Acceptable corners; improve focus/lighting if possible.'
    return {
        'sharpness': round(sharpness, 2),
        'glare': round(glare, 3),
        'level': level,
        'accepted': accepted,
        'message': message,
    }


def detect_charuco(frame: np.ndarray, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    board = make_charuco_board(params)
    corners, ids, _marker_corners, _marker_ids = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    if corners is None or ids is None or len(ids) < CHARUCO_MIN_CORNERS:
        return None
    image_points = np.asarray(corners, np.float32).reshape(-1, 2)
    ids_flat = np.asarray(ids, np.int32).reshape(-1)
    # Subpixel corner refinement.
    try:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        refined = cv2.cornerSubPix(gray, image_points.reshape(-1, 1, 2).copy(), (5, 5), (-1, -1), criteria)
        image_points = refined.reshape(-1, 2)
    except cv2.error:
        pass
    quality = corner_quality(gray, image_points)
    board_corners = np.asarray(board.getChessboardCorners(), np.float32).reshape(-1, 3)
    pairs = [(int(marker_id), idx) for idx, marker_id in enumerate(ids_flat) if 0 <= int(marker_id) < len(board_corners)]
    if len(pairs) < CHARUCO_MIN_CORNERS:
        return None
    object_points = np.array([board_corners[marker_id] for marker_id, _ in pairs], np.float32)
    ordered_ids = np.array([marker_id for marker_id, _ in pairs], np.int32)
    ordered_image = np.array([image_points[idx] for _, idx in pairs], np.float32)
    return {
        'corners': ordered_image.reshape(-1, 1, 2),
        'image_points': ordered_image,
        'object_points': object_points,
        'ids': ordered_ids,
        'quality': quality,
        'corner_count': int(len(ordered_ids)),
    }


def charuco_object_points(params: Dict[str, Any]) -> np.ndarray:
    board = make_charuco_board(params)
    return np.asarray(board.getChessboardCorners(), np.float32).reshape(-1, 3)


# ---------------------------------------------------------------------------
# Pose diversity / quality metadata
# ---------------------------------------------------------------------------

QUADRANT_LABELS = ('top-left', 'top-right', 'bottom-left', 'bottom-right')
TILT_BINS = ('flat (0-15°)', 'moderate (15-35°)', 'steep (35°+)')
DISTANCE_BINS = ('far', 'mid', 'near')


def pose_metrics(object_points: np.ndarray, image_points: np.ndarray, image_size: Tuple[int, int]) -> Dict[str, Any]:
    obj = np.asarray(object_points, np.float32).reshape(-1, 3)
    img = np.asarray(image_points, np.float32).reshape(-1, 2)
    width, height = max(1, int(image_size[0])), max(1, int(image_size[1]))
    if len(img) == 0:
        return {
            'quadrant': 'top-left', 'quadrantIndex': 0, 'center': [0.5, 0.5],
            'tiltDeg': 0.0, 'rotationDeg': 0.0, 'apparentSizePct': 0.0,
            'distanceBin': 'far', 'distanceIndex': 0,
        }
    center = np.mean(img, axis=0)
    cx = float(np.clip(center[0] / width, 0.0, 0.999))
    cy = float(np.clip(center[1] / height, 0.0, 0.999))
    quadrant_index = int(cy >= 0.5) * 2 + int(cx >= 0.5)
    bbox_w = float(np.ptp(img[:, 0])) / width
    bbox_h = float(np.ptp(img[:, 1])) / height
    apparent = math.sqrt(max(0.0, bbox_w * bbox_h))
    apparent_pct = round(apparent * 100.0, 2)
    if apparent < 0.14:
        distance_index = 0
    elif apparent < 0.28:
        distance_index = 1
    else:
        distance_index = 2
    tilt_deg = 0.0
    rotation_deg = 0.0
    if len(obj) >= 4:
        try:
            # Approximate K^-1 normalisation (focal ~ max image dimension) so the
            # homography columns behave like rotation columns scaled by depth.
            # Without this, pixel x/y and perspective z scales give falsely flat tilt.
            homography, _mask = cv2.findHomography(obj[:, :2].astype(np.float32), img.astype(np.float32), 0)
            if homography is not None and np.isfinite(homography).all():
                focal = float(max(width, height))
                normalise = np.array([
                    [1.0 / focal, 0.0, -(width / 2.0) / focal],
                    [0.0, 1.0 / focal, -(height / 2.0) / focal],
                    [0.0, 0.0, 1.0],
                ], np.float64)
                normalized = normalise @ homography.astype(np.float64)
                h1 = normalized[:, 0]
                h2 = normalized[:, 1]
                n1 = np.linalg.norm(h1)
                n2 = np.linalg.norm(h2)
                if n1 > 1e-9 and n2 > 1e-9:
                    r1 = h1 / n1
                    r2 = h2 / n2
                    normal = np.cross(r1, r2)
                    norm = np.linalg.norm(normal)
                    if norm > 1e-9:
                        normal /= norm
                        tilt_deg = float(math.degrees(math.acos(float(np.clip(abs(normal[2]), 0.0, 1.0)))))
                    rotation_deg = float(math.degrees(math.atan2(r1[1], r1[0])))
        except cv2.error:
            pass
    return {
        'quadrant': QUADRANT_LABELS[quadrant_index],
        'quadrantIndex': quadrant_index,
        'center': [round(cx, 4), round(cy, 4)],
        'tiltDeg': round(tilt_deg, 2),
        'rotationDeg': round(rotation_deg, 2),
        'apparentSizePct': apparent_pct,
        'distanceBin': DISTANCE_BINS[distance_index],
        'distanceIndex': distance_index,
    }


def _tilt_bin(tilt_deg: float) -> int:
    if tilt_deg < 15.0:
        return 0
    if tilt_deg < 35.0:
        return 1
    return 2


def _entropy(counts: Sequence[int], bins: int) -> float:
    total = sum(counts)
    if total <= 0 or bins <= 1:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count > 0:
            p = count / total
            entropy -= p * math.log(p)
    return float(entropy / math.log(bins))


def diversity_summary(metas: Sequence[Dict[str, Any]], required_views: int) -> Dict[str, Any]:
    count = len(metas)
    quadrants = [0] * 4
    tilts = [0] * 3
    distances = [0] * 3
    for meta in metas:
        quadrants[int(meta.get('quadrantIndex', 0))] += 1
        tilts[_tilt_bin(float(meta.get('tiltDeg', 0.0)))] += 1
        distances[int(meta.get('distanceIndex', 0))] += 1
    quadrant_coverage = sum(1 for value in quadrants if value > 0) / 4.0
    tilt_coverage = sum(1 for value in tilts if value > 0) / 3.0
    distance_coverage = sum(1 for value in distances if value > 0) / 3.0
    tilt_entropy = _entropy(tilts, 3)
    score = 100.0 * (0.40 * quadrant_coverage + 0.35 * max(tilt_coverage, tilt_entropy) + 0.25 * distance_coverage)
    return {
        'views': count,
        'requiredViews': required_views,
        'score': round(score, 1),
        'quadrants': {
            'bins': {label: quadrants[idx] for idx, label in enumerate(QUADRANT_LABELS)},
            'coverage': round(quadrant_coverage, 3),
        },
        'tilt': {
            'bins': {label: tilts[idx] for idx, label in enumerate(TILT_BINS)},
            'coverage': round(tilt_coverage, 3),
            'entropy': round(tilt_entropy, 3),
            'anglesDeg': [round(float(meta.get('tiltDeg', 0.0)), 2) for meta in metas],
        },
        'distance': {
            'bins': {label: distances[idx] for idx, label in enumerate(DISTANCE_BINS)},
            'coverage': round(distance_coverage, 3),
            'apparentSizePct': [round(float(meta.get('apparentSizePct', 0.0)), 2) for meta in metas],
        },
    }


# ---------------------------------------------------------------------------
# Stage A: stochastic intrinsics consensus
# ---------------------------------------------------------------------------

def _solve_pnp(object_points: np.ndarray, image_points: np.ndarray, camera_matrix: np.ndarray, distortion: np.ndarray):
    obj = np.asarray(object_points, np.float64).reshape(-1, 3)
    img = np.asarray(image_points, np.float64).reshape(-1, 2)
    if len(obj) < 4:
        return None
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, img, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok or rvec is None or tvec is None:
        return None
    try:
        rotation, _ = cv2.Rodrigues(rvec)
    except cv2.error:
        return None
    translation = np.asarray(tvec, np.float64).reshape(3)
    if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
        return None
    return rotation, translation


def _point_errors(obj: np.ndarray, img: np.ndarray, K: np.ndarray, dist: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    projected = _project_points_np(obj, rotation, translation, K, dist)
    return np.linalg.norm(projected - np.asarray(img, np.float64).reshape(-1, 2), axis=1)


def _robust_intrinsics_stats(views: Sequence[Dict[str, Any]], K: np.ndarray, dist: np.ndarray) -> Optional[Dict[str, Any]]:
    errors = []
    per_view_median = []
    for view in views:
        pose = _solve_pnp(view['object_points'], view['image_points'], K, dist)
        if pose is None:
            continue
        rotation, translation = pose
        point_err = _point_errors(view['object_points'], view['image_points'], K, dist, rotation, translation)
        errors.append(point_err)
        per_view_median.append(float(np.median(point_err)))
    if not errors:
        return None
    flat = np.concatenate(errors)
    median_error = float(np.median(flat))
    delta = 1.5
    cauchy_cost = float(np.mean(np.log1p((flat / delta) ** 2)))
    rms = float(math.sqrt(float(np.mean(flat ** 2))))
    inlier_ratio = float(np.mean(flat <= max(2.0, INLIER_THRESHOLD_PX)))
    return {
        'medianError': median_error,
        'cauchyCost': cauchy_cost,
        'rms': rms,
        'inlierRatio': inlier_ratio,
        'perViewMedian': per_view_median,
        'score': median_error + 0.1 * cauchy_cost,
    }


def _view_meta(views: Sequence[Dict[str, Any]], image_size: Tuple[int, int]) -> List[Dict[str, Any]]:
    return [pose_metrics(view['object_points'], view['image_points'], image_size) for view in views]


def _subset_diversity(indices: Sequence[int], metas: Sequence[Dict[str, Any]]) -> float:
    if not indices:
        return 0.0
    quadrants = {metas[i]['quadrantIndex'] for i in indices}
    tilts = [_tilt_bin(float(metas[i]['tiltDeg'])) for i in indices]
    distances = {metas[i]['distanceIndex'] for i in indices}
    centers = np.array([metas[i]['center'] for i in indices], np.float64)
    spread = float(np.mean(np.std(centers, axis=0))) if len(centers) > 1 else 0.0
    tilt_counts = [tilts.count(bin_index) for bin_index in range(3)]
    return (
        0.45 * (len(quadrants) / 4.0)
        + 0.35 * _entropy(tilt_counts, 3)
        + 0.10 * (len(distances) / 3.0)
        + 0.10 * min(1.0, spread * 4.0)
    )


def _sample_diverse_subsets(count: int, metas: Sequence[Dict[str, Any]], rng: np.random.Generator) -> List[List[int]]:
    if count <= 4:
        return [list(range(count))]
    minimum = max(4, min(count, int(math.ceil(count * 0.6))))
    subsets: List[List[int]] = [list(range(count))]
    # Deterministic structured subsets for spatial/tilt diversity.
    ordered_by_quadrant = sorted(range(count), key=lambda i: (metas[i]['quadrantIndex'], -metas[i]['tiltDeg']))
    subsets.append(sorted(ordered_by_quadrant[:minimum]))
    ordered_by_tilt = sorted(range(count), key=lambda i: -metas[i]['tiltDeg'])
    subsets.append(sorted(ordered_by_tilt[:minimum]))
    seen = {tuple(subset) for subset in subsets}
    attempts = 0
    while len(subsets) < 24 and attempts < 160:
        attempts += 1
        size = int(rng.integers(minimum, count + 1))
        subset = sorted(rng.choice(count, size=size, replace=False).tolist())
        key = tuple(subset)
        if key not in seen:
            seen.add(key)
            subsets.append(subset)
    ranked = sorted(subsets, key=lambda subset: _subset_diversity(subset, metas), reverse=True)
    return ranked[:12]


def estimate_intrinsics(views: Sequence[Dict[str, Any]], image_size: Tuple[int, int], rng: np.random.Generator) -> Dict[str, Any]:
    if len(views) < 4:
        raise ValueError('At least four board views are needed to calibrate camera intrinsics.')
    metas = _view_meta(views, image_size)
    subsets = _sample_diverse_subsets(len(views), metas, rng)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-5)
    best = None
    fallback = None
    for subset in subsets:
        obj_sets = [np.asarray(views[i]['object_points'], np.float32).reshape(-1, 3) for i in subset]
        img_sets = [np.asarray(views[i]['image_points'], np.float32).reshape(-1, 2) for i in subset]
        try:
            rms, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
                obj_sets, img_sets, image_size, None, None,
                criteria=criteria, flags=cv2.CALIB_FIX_K3,
            )
        except cv2.error:
            continue
        K = np.asarray(K, np.float64).reshape(3, 3)
        dist = np.asarray(dist, np.float64).reshape(-1)
        if len(dist) < 5:
            dist = np.pad(dist, (0, 5 - len(dist)))
        if (not np.isfinite(K).all() or not np.isfinite(dist).all()
                or K[0, 0] <= 1 or K[1, 1] <= 1 or np.max(np.abs(dist)) > 8.0):
            continue
        stats = _robust_intrinsics_stats(views, K, dist)
        if stats is None:
            continue
        record = {'K': K, 'dist': dist, 'cvRms': float(rms), **stats, 'subset': subset}
        fallback = record if fallback is None or record['score'] < fallback['score'] else fallback
        if record['inlierRatio'] >= 0.7 and (best is None or record['score'] < best['score']):
            best = record
    chosen = best or fallback
    if chosen is None:
        raise ValueError('Could not estimate camera intrinsics from the captured board views.')
    return chosen


# ---------------------------------------------------------------------------
# Stage B: stochastic relative pose consensus
# ---------------------------------------------------------------------------

def _view_correspondences(view: Dict[str, Any]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    obj_l = np.asarray(view['left_object'], np.float32).reshape(-1, 3)
    img_l = np.asarray(view['left_image'], np.float32).reshape(-1, 2)
    obj_r = np.asarray(view['right_object'], np.float32).reshape(-1, 3)
    img_r = np.asarray(view['right_image'], np.float32).reshape(-1, 2)
    ids_l = view.get('left_ids')
    ids_r = view.get('right_ids')
    if ids_l is not None and ids_r is not None:
        right_map = {int(marker_id): (obj_r[idx], img_r[idx]) for idx, marker_id in enumerate(ids_r)}
        obj_common, left_common, right_common = [], [], []
        for idx, marker_id in enumerate(ids_l):
            entry = right_map.get(int(marker_id))
            if entry is not None:
                obj_common.append(obj_l[idx])
                left_common.append(img_l[idx])
                right_common.append(entry[1])
        if len(obj_common) >= 6:
            return (np.asarray(obj_common, np.float32), np.asarray(left_common, np.float32), np.asarray(right_common, np.float32))
    if len(obj_l) == len(obj_r) and np.allclose(obj_l, obj_r, atol=1e-3):
        return obj_l, img_l, img_r
    right_by_key = {tuple(np.round(obj_r[i], 3)): i for i in range(len(obj_r))}
    obj_common, left_common, right_common = [], [], []
    for i in range(len(obj_l)):
        j = right_by_key.get(tuple(np.round(obj_l[i], 3)))
        if j is not None:
            obj_common.append(obj_l[i])
            left_common.append(img_l[i])
            right_common.append(img_r[j])
    if len(obj_common) >= 6:
        return (np.asarray(obj_common, np.float32), np.asarray(left_common, np.float32), np.asarray(right_common, np.float32))
    return None


def _relative_pose_errors(R: np.ndarray, t: np.ndarray, views: Sequence[Dict[str, Any]],
                          K_l: np.ndarray, d_l: np.ndarray, K_r: np.ndarray, d_r: np.ndarray) -> List[Optional[float]]:
    errors: List[Optional[float]] = []
    for view in views:
        pose_l = _solve_pnp(view['left_object'], view['left_image'], K_l, d_l)
        if pose_l is None:
            errors.append(None)
            continue
        R_l, t_l = pose_l
        R_board_r = R @ R_l
        t_board_r = R @ t_l + t
        point_err = _point_errors(view['right_object'], view['right_image'], K_r, d_r, R_board_r, t_board_r)
        errors.append(float(np.median(point_err)) if point_err.size else None)
    return errors


def _essential_relative_pose(views: Sequence[Dict[str, Any]], K_l: np.ndarray, d_l: np.ndarray,
                             K_r: np.ndarray, d_r: np.ndarray, baseline_scale: float, rng: np.random.Generator):
    correspondences = []
    for view in views:
        pair = _view_correspondences(view)
        if pair is not None:
            correspondences.append(pair)
    if not correspondences:
        return None
    obj_all = np.concatenate([item[0] for item in correspondences], axis=0)
    left_all = np.concatenate([item[1] for item in correspondences], axis=0).reshape(-1, 1, 2)
    right_all = np.concatenate([item[2] for item in correspondences], axis=0).reshape(-1, 1, 2)
    if len(obj_all) < 8:
        return None
    try:
        left_undist = cv2.undistortPoints(left_all, K_l, d_l, P=K_l).reshape(-1, 2)
        # Project both rays into the left camera's pixel grid so different
        # intrinsics are handled before estimating the essential matrix.
        right_undist = cv2.undistortPoints(right_all, K_r, d_r, P=K_l).reshape(-1, 2)
        method = getattr(cv2, 'USAC_MAGSAC', cv2.RANSAC)
        E, mask = cv2.findEssentialMat(
            left_undist, right_undist, K_l, method=method, prob=0.999, threshold=1.5
        )
    except cv2.error:
        return None
    if E is None or E.shape[0] < 3:
        return None
    try:
        _count, R, t, _mask_pose = cv2.recoverPose(E, left_undist, right_undist, K_l)
    except cv2.error:
        return None
    t = t.reshape(3) * max(1e-6, baseline_scale)
    if not np.isfinite(R).all() or not np.isfinite(t).all():
        return None
    return R, t


def estimate_relative_pose(views: Sequence[Dict[str, Any]], K_l: np.ndarray, d_l: np.ndarray,
                           K_r: np.ndarray, d_r: np.ndarray, max_skew_ms: float,
                           rng: np.random.Generator) -> Dict[str, Any]:
    synced = []
    skew_excluded = []
    for index, view in enumerate(views):
        if float(view.get('skew_ms', 0.0) or 0.0) <= max_skew_ms + 1e-9:
            synced.append(view)
        else:
            skew_excluded.append(view.get('index', index))
    if len(synced) < 2:
        raise ValueError('At least two synchronized stereo pairs are required for relative pose calibration.')
    pnp_candidates = []
    for view in synced:
        pose_l = _solve_pnp(view['left_object'], view['left_image'], K_l, d_l)
        pose_r = _solve_pnp(view['right_object'], view['right_image'], K_r, d_r)
        if pose_l is None or pose_r is None:
            continue
        R_l, t_l = pose_l
        R_r, t_r = pose_r
        R_rel = R_r @ R_l.T
        t_rel = t_r - R_rel @ t_l
        if np.isfinite(R_rel).all() and np.isfinite(t_rel).all() and np.linalg.norm(t_rel) > 1e-6:
            pnp_candidates.append((R_rel, t_rel, view))
    baseline_scale = float(np.median([np.linalg.norm(item[1]) for item in pnp_candidates])) if pnp_candidates else 100.0
    candidates: List[Tuple[str, np.ndarray, np.ndarray]] = []
    if pnp_candidates:
        # Stochastic subset consensus over PnP pose pairs.
        order = list(range(len(pnp_candidates)))
        sample_count = min(12, max(4, len(pnp_candidates)))
        for idx in order:
            candidates.append(('pnp', pnp_candidates[idx][0], pnp_candidates[idx][1]))
        for _ in range(min(8, sample_count * 2)):
            subset = rng.choice(order, size=max(2, min(3, len(order))), replace=False).tolist()
            t_subset = np.median(np.array([pnp_candidates[i][1] for i in subset]), axis=0)
            R_subset = pnp_candidates[subset[0]][0]
            candidates.append(('pnp-consensus', R_subset, t_subset))
    essential = _essential_relative_pose(synced, K_l, d_l, K_r, d_r, baseline_scale, rng)
    if essential is not None:
        candidates.append(('essential', essential[0], essential[1]))
    if not candidates:
        raise ValueError('Could not initialise the relative camera pose from the synchronized pairs.')
    best = None
    for kind, R_candidate, t_candidate in candidates:
        errors = _relative_pose_errors(R_candidate, t_candidate, synced, K_l, d_l, K_r, d_r)
        valid = [err for err in errors if err is not None]
        if len(valid) < 2:
            continue
        score = float(np.median(valid))
        record = {'kind': kind, 'R': R_candidate, 't': t_candidate, 'errors': errors, 'score': score}
        if best is None or score < best['score']:
            best = record
    if best is None:
        raise ValueError('Relative pose consensus failed: no candidate explained the stereo pairs.')
    errors = best['errors']
    valid_errors = [err for err in errors if err is not None]
    med = float(np.median(valid_errors))
    mad = float(np.median(np.abs(np.array(valid_errors) - med)))
    threshold = max(4.0, med + 3.0 * max(mad, 1.0))
    inlier_views = []
    outlier_indices = []
    for index, (view, error) in enumerate(zip(synced, errors)):
        if error is not None and error <= threshold:
            inlier_views.append(view)
        else:
            outlier_indices.append(view.get('index', index))
    if len(inlier_views) < 2:
        raise ValueError('Too many stereo pairs were rejected as outliers during relative pose estimation.')
    return {
        'R': best['R'],
        't': best['t'].reshape(3),
        'kind': best['kind'],
        'score': best['score'],
        'inlierViews': inlier_views,
        'outlierIndices': outlier_indices,
        'skewExcludedIndices': skew_excluded,
        'threshold': threshold,
    }


# ---------------------------------------------------------------------------
# Stage C: joint robust LM bundle adjustment
# ---------------------------------------------------------------------------

def _rodrigues(rvec: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))[0]


def _project_points_np(object_points: np.ndarray, rotation: np.ndarray, translation: np.ndarray,
                       K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    obj = np.asarray(object_points, np.float64).reshape(-1, 3)
    Xc = obj @ rotation.T + translation.reshape(1, 3)
    z = np.where(np.abs(Xc[:, 2]) < 1e-9, 1e-9, Xc[:, 2])
    x = Xc[:, 0] / z
    y = Xc[:, 1] / z
    k1, k2, p1, p2, k3 = (np.asarray(dist, np.float64).reshape(-1).tolist() + [0.0] * 5)[:5]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    return np.stack([u, v], axis=1)


def _rotation_euler_deg(R: np.ndarray) -> Dict[str, float]:
    R = np.asarray(R, np.float64).reshape(3, 3)
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return {
        'roll': round(math.degrees(roll), 3),
        'pitch': round(math.degrees(pitch), 3),
        'yaw': round(math.degrees(yaw), 3),
    }


def _bundle_adjust(views: Sequence[Dict[str, Any]], image_size: Tuple[int, int],
                   K_l: np.ndarray, d_l: np.ndarray, K_r: np.ndarray, d_r: np.ndarray,
                   R_rel: np.ndarray, t_rel: np.ndarray, loss: str = 'cauchy',
                   max_iterations: int = 14) -> Dict[str, Any]:
    n_views = len(views)
    init_poses = []
    for view in views:
        pose = _solve_pnp(view['left_object'], view['left_image'], K_l, d_l)
        if pose is None:
            raise ValueError('Could not initialise a per-view board pose for bundle adjustment.')
        R_l, t_l = pose
        init_poses.append((cv2.Rodrigues(R_l)[0].reshape(3), t_l.reshape(3)))
    rvec_rel0 = cv2.Rodrigues(R_rel)[0].reshape(3)
    dist_l = np.asarray(d_l, np.float64).reshape(-1)
    dist_r = np.asarray(d_r, np.float64).reshape(-1)
    params = np.concatenate([
        [K_l[0, 0], K_l[1, 1], K_l[0, 2], K_l[1, 2]], dist_l[:5],
        [K_r[0, 0], K_r[1, 1], K_r[0, 2], K_r[1, 2]], dist_r[:5],
        rvec_rel0, np.asarray(t_rel, np.float64).reshape(3),
        *[np.concatenate([rvec, tvec]) for rvec, tvec in init_poses],
    ]).astype(np.float64)

    obs = []
    for view in views:
        obs.append((
            np.asarray(view['left_object'], np.float64).reshape(-1, 3),
            np.asarray(view['left_image'], np.float64).reshape(-1, 2),
            np.asarray(view['right_object'], np.float64).reshape(-1, 3),
            np.asarray(view['right_image'], np.float64).reshape(-1, 2),
        ))

    def unpack(vec: np.ndarray):
        K_l_cur = np.array([[vec[0], 0.0, vec[2]], [0.0, vec[1], vec[3]], [0.0, 0.0, 1.0]], np.float64)
        dl = vec[4:9].copy()
        K_r_cur = np.array([[vec[9], 0.0, vec[11]], [0.0, vec[10], vec[12]], [0.0, 0.0, 1.0]], np.float64)
        dr = vec[13:18].copy()
        R_rel_cur = _rodrigues(vec[18:21])
        t_rel_cur = vec[21:24].copy()
        poses = []
        for i in range(n_views):
            offset = 24 + i * 6
            poses.append((_rodrigues(vec[offset:offset + 3]), vec[offset + 3:offset + 6].copy()))
        return K_l_cur, dl, K_r_cur, dr, R_rel_cur, t_rel_cur, poses

    def residuals_vec(vec: np.ndarray) -> np.ndarray:
        K_l_cur, dl, K_r_cur, dr, R_rel_cur, t_rel_cur, poses = unpack(vec)
        chunks = []
        for i, (obj_l, img_l, obj_r, img_r) in enumerate(obs):
            R_i, t_i = poses[i]
            proj_l = _project_points_np(obj_l, R_i, t_i, K_l_cur, dl)
            R_board_r = R_rel_cur @ R_i
            t_board_r = R_rel_cur @ t_i + t_rel_cur
            proj_r = _project_points_np(obj_r, R_board_r, t_board_r, K_r_cur, dr)
            chunks.append((proj_l - img_l).reshape(-1))
            chunks.append((proj_r - img_r).reshape(-1))
        return np.concatenate(chunks)

    def weights_for(res: np.ndarray, delta: float) -> np.ndarray:
        point_err = np.sqrt(res[0::2] ** 2 + res[1::2] ** 2)
        if loss == 'huber':
            point_w = np.where(point_err <= delta, 1.0, delta / np.maximum(point_err, 1e-9))
        else:
            point_w = 1.0 / (1.0 + (point_err / max(delta, 1e-6)) ** 2)
        return np.repeat(point_w, 2)

    def cost_for(res: np.ndarray, delta: float) -> float:
        point_err2 = res[0::2] ** 2 + res[1::2] ** 2
        if loss == 'huber':
            point_err = np.sqrt(point_err2)
            vals = np.where(point_err <= delta, 0.5 * point_err2 / delta, point_err - 0.5 * delta)
            return float(np.sum(vals) * delta)
        delta2 = max(delta * delta, 1e-9)
        return float(np.sum(delta2 * np.log1p(point_err2 / delta2)))

    def valid_params(vec: np.ndarray) -> bool:
        if not np.isfinite(vec).all():
            return False
        K_l_cur, dl, K_r_cur, dr, R_rel_cur, t_rel_cur, poses = unpack(vec)
        if K_l_cur[0, 0] <= 1 or K_l_cur[1, 1] <= 1 or K_r_cur[0, 0] <= 1 or K_r_cur[1, 1] <= 1:
            return False
        if abs(K_l_cur[0, 2]) > image_size[0] * 10 or abs(K_l_cur[1, 2]) > image_size[1] * 10:
            return False
        if abs(K_r_cur[0, 2]) > image_size[0] * 10 or abs(K_r_cur[1, 2]) > image_size[1] * 10:
            return False
        if np.linalg.norm(t_rel_cur) < 1e-6:
            return False
        if np.max(np.abs(dl)) > 10 or np.max(np.abs(dr)) > 10:
            return False
        if not np.isfinite(R_rel_cur).all():
            return False
        return all(np.isfinite(t).all() for _rot, t in poses)

    delta = 1.5
    res = residuals_vec(params)
    cost = cost_for(res, delta)
    lam = 1e-3
    iteration = 0
    for iteration in range(max_iterations):
        weights = np.sqrt(weights_for(res, delta))
        n_params = len(params)
        jac = np.zeros((len(res), n_params), dtype=np.float64)
        for column in range(n_params):
            step = 1e-6 * max(1.0, abs(params[column]))
            trial = params.copy()
            trial[column] += step
            jac[:, column] = (residuals_vec(trial) - res) / step
        weighted_jac = jac * weights[:, None]
        weighted_res = res * weights
        A = weighted_jac.T @ weighted_jac
        g = weighted_jac.T @ weighted_res
        diag = np.maximum(np.diag(A), 1e-12)
        improved = False
        for _attempt in range(8):
            try:
                delta_step = np.linalg.solve(A + lam * np.diag(diag), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            trial_params = params + delta_step
            if not valid_params(trial_params):
                lam *= 10.0
                continue
            trial_res = residuals_vec(trial_params)
            trial_cost = cost_for(trial_res, delta)
            if trial_cost < cost:
                relative = (cost - trial_cost) / max(cost, 1e-12)
                params = trial_params
                res = trial_res
                cost = trial_cost
                lam = max(lam / 3.0, 1e-10)
                improved = True
                if relative < 1e-8 and np.linalg.norm(delta_step) < 1e-5:
                    iteration = max_iterations
                break
            lam *= 10.0
            if lam > 1e12:
                break
        if not improved or iteration >= max_iterations:
            break

    K_l_f, d_l_f, K_r_f, d_r_f, R_f, t_f, poses_f = unpack(params)
    per_view_rms = []
    per_view_inlier = []
    all_point_errors = []
    for i, (obj_l, img_l, obj_r, img_r) in enumerate(obs):
        R_i, t_i = poses_f[i]
        proj_l = _project_points_np(obj_l, R_i, t_i, K_l_f, d_l_f)
        proj_r = _project_points_np(obj_r, R_f @ R_i, R_f @ t_i + t_f, K_r_f, d_r_f)
        err_l = np.linalg.norm(proj_l - img_l, axis=1)
        err_r = np.linalg.norm(proj_r - img_r, axis=1)
        errs = np.concatenate([err_l, err_r])
        all_point_errors.append(errs)
        per_view_rms.append(round(float(math.sqrt(float(np.mean(errs ** 2)))), 4))
        per_view_inlier.append(round(float(np.mean(errs <= INLIER_THRESHOLD_PX)), 4))
    flat_errors = np.concatenate(all_point_errors) if all_point_errors else np.array([0.0])
    rms_error = float(math.sqrt(float(np.mean(flat_errors ** 2))))
    inlier_ratio = float(np.mean(flat_errors <= INLIER_THRESHOLD_PX))
    return {
        'K_l': K_l_f, 'dist_l': d_l_f, 'K_r': K_r_f, 'dist_r': d_r_f,
        'R': R_f, 't': t_f.reshape(3), 'poses': poses_f,
        'rmsError': rms_error, 'inlierRatio': inlier_ratio,
        'perViewRms': per_view_rms, 'perViewInlierRatio': per_view_inlier,
        'iterations': iteration + 1, 'robustLoss': loss,
    }


# ---------------------------------------------------------------------------
# Full pipeline / rectification / legacy status helper
# ---------------------------------------------------------------------------

def _prepare_view(view: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **view,
        'left_object': np.asarray(view['left_object'], np.float32).reshape(-1, 3),
        'left_image': np.asarray(view['left_image'], np.float32).reshape(-1, 2),
        'right_object': np.asarray(view['right_object'], np.float32).reshape(-1, 3),
        'right_image': np.asarray(view['right_image'], np.float32).reshape(-1, 2),
        'skew_ms': float(view.get('skew_ms', 0.0) or 0.0),
    }


def calibrate_stereo_views(views: Sequence[Dict[str, Any]], image_size: Tuple[int, int],
                           target_type: str = 'checkerboard', board_params: Optional[Dict[str, Any]] = None,
                           max_skew_ms: float = 50.0, loss: str = 'cauchy', seed: int = 42,
                           max_iterations: int = 14) -> Dict[str, Any]:
    if len(views) < 3:
        raise ValueError('At least three stereo board views are required for calibration.')
    prepared = [_prepare_view(view) for view in views]
    rng = np.random.default_rng(seed)
    left_views = [{'object_points': v['left_object'], 'image_points': v['left_image']} for v in prepared]
    right_views = [{'object_points': v['right_object'], 'image_points': v['right_image']} for v in prepared]
    left = estimate_intrinsics(left_views, image_size, rng)
    right = estimate_intrinsics(right_views, image_size, rng)
    relative = estimate_relative_pose(
        prepared, left['K'], left['dist'], right['K'], right['dist'], max_skew_ms, rng
    )
    inlier_views = relative['inlierViews']
    ba = _bundle_adjust(
        inlier_views, image_size,
        left['K'], left['dist'], right['K'], right['dist'],
        relative['R'], relative['t'], loss=loss, max_iterations=max_iterations,
    )
    K_l, d_l, K_r, d_r, R, t = ba['K_l'], ba['dist_l'], ba['K_r'], ba['dist_r'], ba['R'], ba['t']
    try:
        rect_left, rect_right, projection_left, projection_right, q, _, _ = cv2.stereoRectify(
            K_l, d_l.reshape(-1, 1), K_r, d_r.reshape(-1, 1), image_size, R, t.reshape(3, 1),
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
        )
    except cv2.error:
        rect_left, rect_right, projection_left, projection_right, q, _, _ = cv2.stereoRectify(
            K_l, d_l.reshape(-1, 1), K_r, d_r.reshape(-1, 1), image_size, R, t.reshape(3, 1),
            flags=0, alpha=0,
        )
    map_left = cv2.initUndistortRectifyMap(K_l, d_l, rect_left, projection_left, image_size, cv2.CV_32FC1)
    map_right = cv2.initUndistortRectifyMap(K_r, d_r, rect_right, projection_right, image_size, cv2.CV_32FC1)
    euler = _rotation_euler_deg(R)
    baseline_mm = float(np.linalg.norm(t))
    board_params = dict(board_params or {})
    columns = board_params.get('columns', board_params.get('squaresAcross'))
    rows = board_params.get('rows', board_params.get('squaresDown'))
    square_size_mm = board_params.get('squareSizeMm')
    active = {
        'image_size': tuple(image_size),
        'map_left': map_left,
        'map_right': map_right,
        'camera_left': K_l,
        'distortion_left': d_l.reshape(-1, 1),
        'rect_left': rect_left,
        'projection_left': projection_left,
        'camera_right': K_r,
        'distortion_right': d_r.reshape(-1, 1),
        'rect_right': rect_right,
        'projection_right': projection_right,
        'q': q,
        'baseline_mm': baseline_mm,
        'focal_length_px': float(projection_left[0, 0]),
        'square_size_mm': square_size_mm,
        'columns': columns,
        'rows': rows,
        'metric': True,
        'target_type': target_type,
        'board_params': board_params,
        'R': R,
        't': t.reshape(3),
        'euler_deg': euler,
        'rms_error': float(ba['rmsError']),
        'inlier_ratio': float(ba['inlierRatio']),
        'baseline_vector': [round(float(x), 4) for x in t.reshape(3)],
        'per_view_rms': ba['perViewRms'],
        'per_view_inlier_ratio': ba['perViewInlierRatio'],
        'inlier_view_indices': [int(v.get('index', i)) for i, v in enumerate(inlier_views)],
        'outlier_view_indices': relative['outlierIndices'],
        'skew_excluded_view_indices': relative.get('skewExcludedIndices', []),
        'max_skew_ms': float(max_skew_ms),
        'initialization': relative['kind'],
        'iterations': ba['iterations'],
        'robust_loss': ba['robustLoss'],
        'rms_left': left['rms'],
        'rms_right': right['rms'],
        'targetType': target_type,
        'eulerDeg': {k: round(float(v), 3) for k, v in euler.items()},
        'rmsError': round(float(ba['rmsError']), 4),
        'inlierRatio': round(float(ba['inlierRatio']), 4),
        'baselineMm': round(baseline_mm, 4),
        'extrinsics': {
            'R': [[round(float(v), 6) for v in row] for row in R],
            't': [round(float(v), 4) for v in t.reshape(3)],
            'baselineMm': round(baseline_mm, 4),
            'eulerDeg': {k: round(float(v), 3) for k, v in euler.items()},
            'rmsError': round(float(ba['rmsError']), 4),
            'inlierRatio': round(float(ba['inlierRatio']), 4),
        },
    }
    return {
        'active': active,
        'inlierViewIndices': active['inlier_view_indices'],
        'outlierViewIndices': relative['outlierIndices'],
        'perViewRms': ba['perViewRms'],
        'rmsError': float(ba['rmsError']),
        'inlierRatio': float(ba['inlierRatio']),
        'relativePoseKind': relative['kind'],
    }


def board_dimensions_mm(target_type: str, board_params: Optional[Dict[str, Any]] = None,
                        quiet_zone_squares: float = 1.0) -> Dict[str, Any]:
    """Physical dimensions (including white quiet zone) for target meta/preview."""
    board_params = dict(board_params or {})
    if target_type == 'charuco':
        clean = validate_charuco_params(board_params)
        quiet = max(1.0, float(quiet_zone_squares))
        board_w = clean['squaresAcross'] * clean['squareSizeMm']
        board_h = clean['squaresDown'] * clean['squareSizeMm']
        quiet_mm = quiet * clean['squareSizeMm']
        return {
            'targetType': 'charuco',
            'params': clean,
            'boardWidthMm': round(board_w, 3),
            'boardHeightMm': round(board_h, 3),
            'quietZoneSquares': quiet,
            'quietZoneMm': round(quiet_mm, 3),
            'widthMm': round(board_w + 2 * quiet_mm, 3),
            'heightMm': round(board_h + 2 * quiet_mm, 3),
        }
    columns = int(board_params.get('columns', 9))
    rows = int(board_params.get('rows', 6))
    square_size_mm = float(board_params.get('squareSizeMm', 18.0))
    square_columns, square_rows = columns + 1, rows + 1
    return {
        'targetType': 'checkerboard',
        'params': {'columns': columns, 'rows': rows, 'squareSizeMm': square_size_mm},
        'boardWidthMm': round(square_columns * square_size_mm, 3),
        'boardHeightMm': round(square_rows * square_size_mm, 3),
        'quietZoneSquares': 0.0,
        'quietZoneMm': 0.0,
        'widthMm': round(square_columns * square_size_mm, 3),
        'heightMm': round(square_rows * square_size_mm, 3),
    }


def describe_active_calibration(active: Optional[Dict[str, Any]], method: Optional[str] = None) -> Dict[str, Any]:
    """Return a backward-compatible view of active calibration with safe defaults.

    Older configs may only contain camera matrices and map arrays without
    ``target_type`` or extrinsics.  Those load with an identity rotation, zero
    baseline vector, identity inlier ratio and conservative defaults.
    """
    if not active:
        return {}
    raw_target = active.get('target_type') or active.get('targetType') or active.get('method') or method
    target_type = str(raw_target or 'checkerboard').strip().lower()
    if target_type not in ('checkerboard', 'charuco'):
        target_type = 'checkerboard'
    R = active.get('R', active.get('rotation'))
    if R is None:
        R = np.eye(3)
    R = np.asarray(R, np.float64)
    if R.shape == (3,):
        try:
            R = cv2.Rodrigues(R)[0]
        except cv2.error:
            R = np.eye(3)
    R = R.reshape(3, 3)
    if not np.isfinite(R).all():
        R = np.eye(3)
    t = active.get('t', active.get('translation'))
    if t is None:
        t = np.zeros(3, np.float64)
    t = np.asarray(t, np.float64).reshape(-1)
    t = t[:3] if t.size >= 3 else np.pad(t, (0, 3 - t.size))
    if not np.isfinite(t).all():
        t = np.zeros(3, np.float64)
    euler = active.get('euler_deg', active.get('eulerDeg'))
    if not isinstance(euler, dict):
        euler = active.get('euler_deg')
    if not isinstance(euler, dict):
        euler = _rotation_euler_deg(R)
    rms_error = active.get('rms_error', active.get('rmsError'))
    if rms_error is None:
        rms_error = 0.0
    try:
        rms_value = float(rms_error)
    except (TypeError, ValueError):
        rms_value = 0.0
    if not math.isfinite(rms_value) or rms_value < 0:
        rms_value = 0.0
    inlier_ratio = active.get('inlier_ratio', active.get('inlierRatio'))
    if inlier_ratio is None:
        inlier_ratio = 1.0
    try:
        inlier_value = float(inlier_ratio)
    except (TypeError, ValueError):
        inlier_value = 1.0
    if not math.isfinite(inlier_value):
        inlier_value = 1.0
    inlier_value = float(min(1.0, max(0.0, inlier_value)))
    baseline_mm = active.get('baseline_mm', active.get('baselineMm'))
    if baseline_mm is None:
        baseline_mm = float(np.linalg.norm(t))
    try:
        baseline_value = float(baseline_mm)
    except (TypeError, ValueError):
        baseline_value = float(np.linalg.norm(t))
    if not math.isfinite(baseline_value) or baseline_value < 0:
        baseline_value = float(np.linalg.norm(t))
    extrinsics = {
        'R': [[round(float(v), 6) for v in row] for row in R],
        't': [round(float(v), 4) for v in t],
        'baselineMm': round(float(baseline_value), 4),
        'eulerDeg': {k: round(float(euler.get(k, 0.0)), 3) for k in ('roll', 'pitch', 'yaw')},
        'rmsError': round(float(rms_value), 4),
        'inlierRatio': round(float(inlier_value), 4),
    }
    return {
        'targetType': target_type,
        'extrinsics': extrinsics,
        'R': extrinsics['R'],
        't': extrinsics['t'],
        'baselineVector': extrinsics['t'],
        'baselineMm': extrinsics['baselineMm'],
        'eulerDeg': extrinsics['eulerDeg'],
        'rmsError': extrinsics['rmsError'],
        'inlierRatio': extrinsics['inlierRatio'],
        'perViewRms': list(active.get('per_view_rms') or []),
        'perViewInlierRatio': list(active.get('per_view_inlier_ratio') or []),
        'outlierViewIndices': list(active.get('outlier_view_indices') or []),
        'inlierViewIndices': list(active.get('inlier_view_indices') or []),
        'skewExcludedViewIndices': list(active.get('skew_excluded_view_indices') or []),
        'baselineVectorMm': extrinsics['t'],
        'initialization': active.get('initialization'),
        'iterations': active.get('iterations'),
        'robustLoss': active.get('robust_loss'),
        'rmsLeft': active.get('rms_left'),
        'rmsRight': active.get('rms_right'),
    }
