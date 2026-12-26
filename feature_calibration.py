"""Multi-frame, stochastic, target-free stereo self-calibration.

CPU-friendly OpenCV pipeline used by the "Feature alignment (no target)" mode:

  * per-channel luminance/contrast matching + CLAHE normalization
  * spatial-grid (8x6 tiles) SIFT + RootSIFT + ORB extraction
  * bidirectional Lowe ratio matching with mutual cross-check
  * stochastic USAC_MAGSAC fundamental matrix consensus scored by median
    Sampson error and p90 vertical row disparity
  * center-anchored uncalibrated rectification with degenerate-homography
    rejection and residual vertical row refinement
  * horizontal parallax distribution for background-anchored disparity and
    zero-parallax anaglyph convergence

All rectification is uncalibrated: it estimates relative epipolar geometry and
never invents metric scale.  Metric distances remain locked unless a separate
metric calibration is active or a single-point known-distance scale override is
applied.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import temporal

GRID_COLS = 8
GRID_ROWS = 6
LOWE_RATIO = 0.75
FEATURE_MIN_FRAMES = 6
FEATURE_MAX_FRAMES = 12
DEFAULT_PARALLAX_PERCENTILE = 20.0
MAX_ACCUMULATED_MATCHES = 8000
SIFT_PER_TILE = 45
ORB_PER_TILE = 40
MIN_MATCHES_SINGLE = 20
MIN_MATCHES_MULTI = 30
VERTICAL_REFINE_TRIGGER_PX = 0.5
MAX_LINEAR_CONDITION = 8.0
MAX_CORNER_MARGIN = 0.15


def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def normalize_pair(frame_left: np.ndarray, frame_right: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel gain/bias match Right to Left, then CLAHE-enhance both grays."""
    if frame_left.shape[:2] != frame_right.shape[:2]:
        raise ValueError('Both camera frames must have the same resolution.')
    left = frame_left.astype(np.float32)
    right = frame_right.astype(np.float32)
    normalized_right = np.empty_like(right)
    for channel in range(3):
        reference = left[:, :, channel]
        source = right[:, :, channel]
        ref_mean = float(np.mean(reference))
        ref_std = float(np.std(reference))
        src_mean = float(np.mean(source))
        src_std = float(np.std(source))
        gain = ref_std / max(src_std, 1e-3)
        gain = float(np.clip(gain, 0.25, 4.0))
        bias = ref_mean - gain * src_mean
        bias = float(np.clip(bias, -128.0, 128.0))
        normalized_right[:, :, channel] = np.clip(source * gain + bias, 0.0, 255.0)
    left_uint8 = np.clip(left, 0.0, 255.0).astype(np.uint8)
    right_uint8 = normalized_right.astype(np.uint8)
    gray_left = cv2.cvtColor(left_uint8, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right_uint8, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray_left), clahe.apply(gray_right)


def _tile_index(x: float, y: float, width: int, height: int) -> int:
    column = min(GRID_COLS - 1, max(0, int(x / max(1, width) * GRID_COLS)))
    row = min(GRID_ROWS - 1, max(0, int(y / max(1, height) * GRID_ROWS)))
    return row * GRID_COLS + column


def _bucket_keypoints(keypoints, max_per_tile: int, width: int, height: int):
    buckets: List[List[int]] = [[] for _ in range(GRID_COLS * GRID_ROWS)]
    for index, keypoint in enumerate(keypoints):
        x, y = keypoint.pt
        buckets[_tile_index(x, y, width, height)].append(index)
    selected: List[int] = []
    for bucket in buckets:
        bucket.sort(key=lambda idx: keypoints[idx].response, reverse=True)
        selected.extend(bucket[:max_per_tile])
    return selected


def _root_sift(descriptors: np.ndarray) -> np.ndarray:
    values = descriptors.astype(np.float32)
    values /= np.sum(np.abs(values), axis=1, keepdims=True) + 1e-7
    return np.sqrt(values)


def extract_grid_features(gray: np.ndarray) -> Dict[str, Any]:
    """Extract SIFT, RootSIFT and ORB keypoints bucketed across 8x6 tiles."""
    height, width = gray.shape[:2]
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.01, edgeThreshold=12)
    keypoints_sift, descriptors_sift = sift.detectAndCompute(gray, None)
    orb = cv2.ORB_create(nfeatures=5000, scaleFactor=1.2, nlevels=8, fastThreshold=8)
    keypoints_orb, descriptors_orb = orb.detectAndCompute(gray, None)

    if keypoints_sift and descriptors_sift is not None:
        selected_sift = _bucket_keypoints(keypoints_sift, SIFT_PER_TILE, width, height)
        points_sift = np.float32([keypoints_sift[index].pt for index in selected_sift]).reshape(-1, 2)
        descriptors_sift_selected = descriptors_sift[selected_sift]
        descriptors_rootsift = _root_sift(descriptors_sift_selected)
        sift_tiles = [
            _tile_index(point[0], point[1], width, height) for point in points_sift
        ]
    else:
        points_sift = np.empty((0, 2), np.float32)
        descriptors_sift_selected = np.empty((0, 128), np.float32)
        descriptors_rootsift = np.empty((0, 128), np.float32)
        sift_tiles = []

    if keypoints_orb and descriptors_orb is not None:
        selected_orb = _bucket_keypoints(keypoints_orb, ORB_PER_TILE, width, height)
        points_orb = np.float32([keypoints_orb[index].pt for index in selected_orb]).reshape(-1, 2)
        descriptors_orb_selected = descriptors_orb[selected_orb]
        orb_tiles = [
            _tile_index(point[0], point[1], width, height) for point in points_orb
        ]
    else:
        points_orb = np.empty((0, 2), np.float32)
        descriptors_orb_selected = np.empty((0, 32), np.uint8)
        orb_tiles = []

    return {
        'sift': {
            'points': points_sift,
            'descriptors': descriptors_sift_selected,
            'tiles': sift_tiles,
        },
        'rootsift': {
            'points': points_sift,
            'descriptors': descriptors_rootsift,
            'tiles': sift_tiles,
        },
        'orb': {
            'points': points_orb,
            'descriptors': descriptors_orb_selected,
            'tiles': orb_tiles,
        },
        'counts': {
            'sift': int(len(points_sift)),
            'rootsift': int(len(points_sift)),
            'orb': int(len(points_orb)),
            'siftTiles': len(set(sift_tiles)),
            'orbTiles': len(set(orb_tiles)),
        },
    }


def _bidirectional_matches(desc_left: np.ndarray, desc_right: np.ndarray,
                           norm: int, ratio: float) -> List[Tuple[int, int]]:
    if desc_left is None or desc_right is None or len(desc_left) < 2 or len(desc_right) < 2:
        return []
    matcher = cv2.BFMatcher(norm)
    forward = matcher.knnMatch(desc_left, desc_right, k=2)
    backward = matcher.knnMatch(desc_right, desc_left, k=2)
    forward_best = {}
    for neighbors in forward:
        if len(neighbors) == 2 and neighbors[0].distance < ratio * neighbors[1].distance:
            forward_best[neighbors[0].queryIdx] = neighbors[0].trainIdx
    backward_best = {}
    for neighbors in backward:
        if len(neighbors) == 2 and neighbors[0].distance < ratio * neighbors[1].distance:
            backward_best[neighbors[0].queryIdx] = neighbors[0].trainIdx
    return [
        (left_index, right_index)
        for left_index, right_index in forward_best.items()
        if backward_best.get(right_index) == left_index
    ]


def match_pair_features(features_left: Dict[str, Any], features_right: Dict[str, Any],
                        ratio: float = LOWE_RATIO) -> Dict[str, Any]:
    """Bidirectional Lowe ratio (0.75) + mutual cross-check across SIFT/RootSIFT/ORB."""
    points_left: List[np.ndarray] = []
    points_right: List[np.ndarray] = []
    matches_by_kind = {'sift': 0, 'rootsift': 0, 'orb': 0}
    for kind, norm in (('sift', cv2.NORM_L2), ('rootsift', cv2.NORM_L2), ('orb', cv2.NORM_HAMMING)):
        left = features_left.get(kind) or {}
        right = features_right.get(kind) or {}
        pairs = _bidirectional_matches(
            left.get('descriptors'), right.get('descriptors'), norm, ratio
        )
        matches_by_kind[kind] = len(pairs)
        left_points = left.get('points')
        right_points = right.get('points')
        if left_points is None or right_points is None:
            continue
        for left_index, right_index in pairs:
            points_left.append(left_points[left_index])
            points_right.append(right_points[right_index])
    if not points_left:
        return {
            'points_left': np.empty((0, 2), np.float32),
            'points_right': np.empty((0, 2), np.float32),
            'matches': 0,
            'matchesByKind': matches_by_kind,
            'tiles': [],
        }
    left_array = np.asarray(points_left, np.float32).reshape(-1, 2)
    right_array = np.asarray(points_right, np.float32).reshape(-1, 2)
    height, width = 1, 1
    # Derive image dimensions from keypoint extent only for tile bookkeeping.
    width = int(max(1, np.max(left_array[:, 0]) + 1))
    height = int(max(1, np.max(left_array[:, 1]) + 1))
    tiles = [_tile_index(point[0], point[1], width, height) for point in left_array]
    return {
        'points_left': left_array,
        'points_right': right_array,
        'matches': int(len(left_array)),
        'matchesByKind': matches_by_kind,
        'tiles': tiles,
    }


def match_frame_pair(frame_left: np.ndarray, frame_right: np.ndarray,
                     ratio: float = LOWE_RATIO) -> Dict[str, Any]:
    gray_left, gray_right = normalize_pair(frame_left, frame_right)
    features_left = extract_grid_features(gray_left)
    features_right = extract_grid_features(gray_right)
    matched = match_pair_features(features_left, features_right, ratio)
    return {
        **matched,
        'leftKeypoints': int(features_left['counts']['sift']),
        'rightKeypoints': int(features_right['counts']['sift']),
        'leftOrbKeypoints': int(features_left['counts']['orb']),
        'rightOrbKeypoints': int(features_right['counts']['orb']),
        'leftTiles': int(features_left['counts']['siftTiles']),
        'rightTiles': int(features_right['counts']['siftTiles']),
    }


def _cap_matches(points_left: np.ndarray, points_right: np.ndarray,
                 tiles: Sequence[int], limit: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(points_left) <= limit:
        return points_left, points_right, np.asarray(tiles, np.int32)
    rng = np.random.default_rng(seed)
    selected: List[int] = []
    # Round-robin across spatial tiles preserves wide-scene coverage.
    by_tile: Dict[int, List[int]] = {}
    for index, tile in enumerate(tiles):
        by_tile.setdefault(int(tile), []).append(index)
    ordered_tiles = sorted(by_tile)
    for tile in ordered_tiles:
        rng.shuffle(by_tile[tile])
    position = 0
    while len(selected) < limit:
        added = False
        for tile in ordered_tiles:
            bucket = by_tile[tile]
            if position < len(bucket):
                selected.append(bucket[position])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        position += 1
    selected = sorted(selected[:limit])
    return points_left[selected], points_right[selected], np.asarray(tiles, np.int32)[selected]


def accumulate_frame_matches(frames: Sequence[Tuple[np.ndarray, np.ndarray]],
                             ratio: float = LOWE_RATIO,
                             seed: int = 42) -> Dict[str, Any]:
    """Matches every frame pair and accumulates spatially deduplicated matches."""
    if not frames:
        raise ValueError('Upload at least one stereo frame pair.')
    height, width = frames[0][0].shape[:2]
    all_left: List[np.ndarray] = []
    all_right: List[np.ndarray] = []
    all_tiles: List[int] = []
    seen = set()
    frame_stats: List[Dict[str, Any]] = []
    total_sift_keypoints = 0
    total_orb_keypoints = 0
    for frame_index, (frame_left, frame_right) in enumerate(frames):
        if frame_left.shape[:2] != (height, width) or frame_right.shape[:2] != (height, width):
            raise ValueError('All accumulated frames must have the same resolution.')
        matched = match_frame_pair(frame_left, frame_right, ratio)
        kept = 0
        for left_point, right_point in zip(matched['points_left'], matched['points_right']):
            key = (
                int(round(float(left_point[0]) / 2.0)),
                int(round(float(left_point[1]) / 2.0)),
                int(round(float(right_point[0]) / 2.0)),
                int(round(float(right_point[1]) / 2.0)),
            )
            if key in seen:
                continue
            seen.add(key)
            all_left.append(left_point)
            all_right.append(right_point)
            all_tiles.append(_tile_index(left_point[0], left_point[1], width, height))
            kept += 1
        total_sift_keypoints += matched.get('leftKeypoints', 0)
        total_orb_keypoints += matched.get('leftOrbKeypoints', 0)
        frame_stats.append({
            'frame': frame_index,
            'matches': int(matched['matches']),
            'uniqueMatches': int(kept),
            'matchesByKind': matched['matchesByKind'],
            'leftKeypoints': matched['leftKeypoints'],
            'rightKeypoints': matched['rightKeypoints'],
            'leftOrbKeypoints': matched['leftOrbKeypoints'],
            'rightOrbKeypoints': matched['rightOrbKeypoints'],
            'leftTiles': matched['leftTiles'],
            'rightTiles': matched['rightTiles'],
        })
    if not all_left:
        return {
            'points_left': np.empty((0, 2), np.float32),
            'points_right': np.empty((0, 2), np.float32),
            'tiles': np.empty((0,), np.int32),
            'frame_stats': frame_stats,
            'total_sift_keypoints': total_sift_keypoints,
            'total_orb_keypoints': total_orb_keypoints,
            'tile_coverage': 0,
        }
    points_left = np.asarray(all_left, np.float32).reshape(-1, 2)
    points_right = np.asarray(all_right, np.float32).reshape(-1, 2)
    points_left, points_right, tiles = _cap_matches(
        points_left, points_right, all_tiles, MAX_ACCUMULATED_MATCHES, seed
    )
    return {
        'points_left': points_left,
        'points_right': points_right,
        'tiles': tiles,
        'frame_stats': frame_stats,
        'total_sift_keypoints': total_sift_keypoints,
        'total_orb_keypoints': total_orb_keypoints,
        'tile_coverage': len(set(int(tile) for tile in tiles.tolist())),
    }


def sampson_error(fundamental: np.ndarray, points_left: np.ndarray,
                  points_right: np.ndarray) -> np.ndarray:
    left = np.hstack([np.asarray(points_left, np.float64), np.ones((len(points_left), 1))])
    right = np.hstack([np.asarray(points_right, np.float64), np.ones((len(points_right), 1))])
    f_left = left @ fundamental.T
    f_right = right @ fundamental
    numerator = np.sum(right * f_left, axis=1) ** 2
    denominator = f_left[:, 0] ** 2 + f_left[:, 1] ** 2 + f_right[:, 0] ** 2 + f_right[:, 1] ** 2
    denominator = np.maximum(denominator, 1e-12)
    return np.sqrt(numerator / denominator)


def estimate_fundamental_stochastic(points_left: np.ndarray, points_right: np.ndarray,
                                    image_size: Tuple[int, int], trials: int = 12,
                                    seed: int = 42,
                                    threshold: Optional[float] = None) -> Dict[str, Any]:
    """Multiple seeded USAC_MAGSAC trials scored by Sampson + p90 vertical error."""
    points_left = np.asarray(points_left, np.float32).reshape(-1, 2)
    points_right = np.asarray(points_right, np.float32).reshape(-1, 2)
    if len(points_left) < 8:
        raise ValueError('Too few reliable features match between the cameras. Aim both cameras at a shared, detailed scene.')
    width = float(image_size[0])
    if threshold is None:
        threshold = float(np.clip(width * 0.00125, 0.75, 2.0))
    method = getattr(cv2, 'USAC_MAGSAC', cv2.FM_RANSAC)
    total = len(points_left)
    trial_records: List[Dict[str, Any]] = []
    best = None
    minimum_inliers = max(8, int(math.ceil(total * 0.15)))
    for trial in range(max(1, int(trials))):
        rng = np.random.default_rng(seed + trial * 7919)
        sample_size = max(24, int(round(total * 0.7)))
        if total <= 90:
            sample_indices = np.arange(total)
        else:
            sample_indices = np.sort(rng.choice(total, size=sample_size, replace=False))
        try:
            fundamental, mask = cv2.findFundamentalMat(
                points_left[sample_indices], points_right[sample_indices],
                method, threshold, 0.9999, 2000,
            )
        except cv2.error:
            continue
        if fundamental is None or np.asarray(fundamental).shape != (3, 3):
            continue
        fundamental = np.asarray(fundamental, np.float64)
        if not np.isfinite(fundamental).all():
            continue
        errors = sampson_error(fundamental, points_left, points_right)
        inlier_mask = errors <= max(threshold * 1.5, 1.0)
        inlier_count = int(np.count_nonzero(inlier_mask))
        if inlier_count < minimum_inliers:
            continue
        vertical = np.abs(points_left[inlier_mask, 1] - points_right[inlier_mask, 1])
        median_sampson = float(np.median(errors[inlier_mask]))
        p90_vertical = float(np.percentile(vertical, 90))
        median_vertical = float(np.median(vertical))
        score = median_sampson + 0.5 * p90_vertical
        record = {
            'trial': trial,
            'inliers': inlier_count,
            'medianSampsonPx': round(median_sampson, 4),
            'medianVerticalPx': round(median_vertical, 4),
            'p90VerticalPx': round(p90_vertical, 4),
            'score': round(score, 4),
            'fundamental': fundamental,
            'mask': inlier_mask,
        }
        trial_records.append({key: value for key, value in record.items() if key not in ('fundamental', 'mask')})
        if best is None or score < best['score']:
            best = record
    if best is None:
        # Last-resort direct MAGSAC call on all correspondences.
        try:
            fundamental, mask = cv2.findFundamentalMat(
                points_left, points_right, method, threshold, 0.9999, 3000
            )
        except cv2.error:
            fundamental, mask = None, None
        if fundamental is None or np.asarray(fundamental).shape != (3, 3):
            raise ValueError('Could not estimate camera alignment. Try a brighter, more detailed shared scene.')
        fundamental = np.asarray(fundamental, np.float64)
        errors = sampson_error(fundamental, points_left, points_right)
        inlier_mask = errors <= max(threshold * 1.5, 1.0)
        if int(np.count_nonzero(inlier_mask)) < 8:
            raise ValueError('Could not estimate camera alignment. Try a brighter, more detailed shared scene.')
        inlier_count = int(np.count_nonzero(inlier_mask))
        vertical = np.abs(points_left[inlier_mask, 1] - points_right[inlier_mask, 1])
        best = {
            'trial': -1,
            'inliers': inlier_count,
            'medianSampsonPx': round(float(np.median(errors[inlier_mask])), 4),
            'medianVerticalPx': round(float(np.median(vertical)), 4),
            'p90VerticalPx': round(float(np.percentile(vertical, 90)), 4),
            'score': round(float(np.median(errors[inlier_mask]) + 0.5 * np.percentile(vertical, 90)), 4),
            'fundamental': fundamental,
            'mask': inlier_mask,
        }
        trial_records.append({key: value for key, value in best.items() if key not in ('fundamental', 'mask')})
    inlier_mask = np.asarray(best['mask'], bool)
    return {
        'F': np.asarray(best['fundamental'], np.float64),
        'mask': inlier_mask,
        'inliers': int(np.count_nonzero(inlier_mask)),
        'medianSampsonPx': float(best['medianSampsonPx']),
        'p90VerticalPx': float(best['p90VerticalPx']),
        'medianVerticalPx': float(best['medianVerticalPx']),
        'score': float(best['score']),
        'thresholdPx': float(threshold),
        'trials': trial_records,
        'bestTrial': int(best['trial']),
    }


def apply_homography(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float64).reshape(-1, 2)
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    projected = homogeneous @ np.asarray(homography, np.float64).T
    denominator = projected[:, 2:3]
    with np.errstate(divide='ignore', invalid='ignore'):
        output = projected[:, :2] / denominator
    return output


def _normalize_homography(homography: np.ndarray) -> np.ndarray:
    matrix = np.asarray(homography, np.float64).reshape(3, 3)
    if not np.isfinite(matrix).all():
        raise ValueError('The estimated camera alignment is unstable. Capture another shared scene.')
    if abs(matrix[2, 2]) > 1e-12:
        matrix = matrix / matrix[2, 2]
    else:
        norm = float(np.linalg.norm(matrix))
        if norm <= 1e-12:
            raise ValueError('The estimated camera alignment is unstable. Capture another shared scene.')
        matrix = matrix / norm
    if not np.isfinite(matrix).all():
        raise ValueError('The estimated camera alignment is unstable. Capture another shared scene.')
    return matrix


def _homography_checks(homography: np.ndarray, image_size: Tuple[int, int]) -> Dict[str, float]:
    matrix = _normalize_homography(homography)
    determinant = float(np.linalg.det(matrix))
    if not math.isfinite(determinant) or abs(determinant) < 1e-4:
        raise ValueError('The estimated camera alignment is unstable (degenerate homography). Capture another shared scene.')
    linear = matrix[:2, :2]
    singular = np.linalg.svd(linear, compute_uv=False)
    if singular[-1] <= 1e-9:
        raise ValueError('The estimated camera alignment is unstable (degenerate linear transform). Capture another shared scene.')
    condition = float(singular[0] / singular[-1])
    if not math.isfinite(condition) or condition > MAX_LINEAR_CONDITION:
        raise ValueError('The estimated camera alignment is unstable (excessive shearing/blow-up). Capture another shared scene.')
    width, height = image_size
    perspective = max(abs(matrix[2, 0]) * width, abs(matrix[2, 1]) * height)
    if not math.isfinite(perspective) or perspective > 0.75:
        raise ValueError('The estimated camera alignment is unstable (perspective blow-up). Capture another shared scene.')
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)
    homogeneous = np.hstack([corners, np.ones((4, 1))]) @ matrix.T
    denominators = homogeneous[:, 2]
    if not np.isfinite(denominators).all() or np.any(denominators <= 1e-9):
        raise ValueError('The estimated camera alignment is unstable (horizon crosses the image). Capture another shared scene.')
    projected = homogeneous[:, :2] / denominators[:, None]
    if not np.isfinite(projected).all():
        raise ValueError('The estimated camera alignment is unstable. Capture another shared scene.')
    return {
        'determinant': round(determinant, 6),
        'conditionNumber': round(condition, 4),
        'perspectiveWeight': round(float(perspective), 5),
    }


def _anchor_and_validate_rectification(homography_left: np.ndarray,
                                       homography_right: np.ndarray,
                                       image_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    width, height = int(image_size[0]), int(image_size[1])
    homography_left = _normalize_homography(homography_left)
    homography_right = _normalize_homography(homography_right)
    _homography_checks(homography_left, image_size)
    _homography_checks(homography_right, image_size)

    center = np.array([[width / 2.0, height / 2.0]], np.float64)
    center_left = apply_homography(homography_left, center)[0]
    center_right = apply_homography(homography_right, center)[0]
    anchor = np.array([
        [1.0, 0.0, width / 2.0 - center_left[0]],
        [0.0, 1.0, height / 2.0 - (center_left[1] + center_right[1]) / 2.0],
        [0.0, 0.0, 1.0],
    ], np.float64)
    homography_left = anchor @ homography_left
    homography_right = anchor @ homography_right

    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)
    corners_left = apply_homography(homography_left, corners)
    corners_right = apply_homography(homography_right, corners)
    combined = np.vstack([corners_left, corners_right])
    if not np.isfinite(combined).all():
        raise ValueError('The estimated camera alignment is unstable. Capture another shared scene.')
    minimum = combined.min(axis=0)
    maximum = combined.max(axis=0)
    span = maximum - minimum
    if span[0] <= 1.0 or span[1] <= 1.0 or span[0] > width * 5.0 or span[1] > height * 5.0:
        raise ValueError('The estimated camera alignment is unstable (corner bounds). Capture another shared scene.')
    scale = min(1.0, 0.98 * width / span[0], 0.98 * height / span[1])
    if scale < 0.2:
        raise ValueError('The estimated camera alignment is unstable (corner bounds). Capture another shared scene.')
    bbox_center = (minimum + maximum) / 2.0
    fit = np.array([
        [scale, 0.0, width / 2.0 - scale * bbox_center[0]],
        [0.0, scale, height / 2.0 - scale * bbox_center[1]],
        [0.0, 0.0, 1.0],
    ], np.float64)
    homography_left = fit @ homography_left
    homography_right = fit @ homography_right
    quality_left = _homography_checks(homography_left, image_size)
    quality_right = _homography_checks(homography_right, image_size)

    corners_left = apply_homography(homography_left, corners)
    corners_right = apply_homography(homography_right, corners)
    for corner_set in (corners_left, corners_right):
        if (corner_set[:, 0].min() < -MAX_CORNER_MARGIN * width
                or corner_set[:, 0].max() > (1 + MAX_CORNER_MARGIN) * width
                or corner_set[:, 1].min() < -MAX_CORNER_MARGIN * height
                or corner_set[:, 1].max() > (1 + MAX_CORNER_MARGIN) * height):
            raise ValueError('The estimated camera alignment is unstable (corner bounds). Capture another shared scene.')

    diagnostics = {
        'method': 'stereoRectifyUncalibrated',
        'scale': round(float(scale), 5),
        'anchoredCenter': [round(float(width / 2.0), 2), round(float(height / 2.0), 2)],
        'homographyLeft': {
            'determinant': quality_left['determinant'],
            'conditionNumber': quality_left['conditionNumber'],
            'perspectiveWeight': quality_left['perspectiveWeight'],
        },
        'homographyRight': {
            'determinant': quality_right['determinant'],
            'conditionNumber': quality_right['conditionNumber'],
            'perspectiveWeight': quality_right['perspectiveWeight'],
        },
        'cornersLeft': [[round(float(value), 2) for value in row] for row in corners_left],
        'cornersRight': [[round(float(value), 2) for value in row] for row in corners_right],
    }
    return _normalize_homography(homography_left), _normalize_homography(homography_right), diagnostics


def rectify_uncalibrated_anchored(fundamental: np.ndarray, points_left: np.ndarray,
                                  points_right: np.ndarray,
                                  image_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Center-anchored uncalibrated rectification with degenerate checks."""
    width, height = int(image_size[0]), int(image_size[1])
    points_left = np.asarray(points_left, np.float32).reshape(-1, 2)
    points_right = np.asarray(points_right, np.float32).reshape(-1, 2)

    # Detect planar/ambient ambiguity first: when one homography explains nearly
    # all matches the fundamental matrix is not unique and OpenCV's Hartley
    # rectification may absorb horizontal parallax into an arbitrary projective
    # frame.  In that case a centered affine fallback is more faithful.
    try:
        planar_homography, planar_mask = cv2.findHomography(
            points_left, points_right, cv2.RANSAC, max(1.5, width * 0.004)
        )
    except cv2.error:
        planar_homography, planar_mask = None, None
    if planar_homography is not None and planar_mask is not None and len(planar_mask) == len(points_left):
        planar_ratio = float(np.mean(planar_mask.ravel().astype(bool)))
    else:
        planar_ratio = 0.0

    def planar_fallback():
        # Keep centered identity homographies here; the shared robust row-affine
        # refinement below removes residual vertical shift/roll/scale and its
        # diagnostics make that correction visible.
        homography_left = np.eye(3, dtype=np.float64)
        homography_right = np.eye(3, dtype=np.float64)
        anchored_left, anchored_right, diagnostics = _anchor_and_validate_rectification(
            homography_left, homography_right, image_size
        )
        diagnostics['method'] = 'planar-affine-fallback'
        diagnostics['planarHomographyRatio'] = round(planar_ratio, 4)
        return anchored_left, anchored_right, diagnostics

    first_error: Optional[ValueError] = None
    opencv_result = None
    try:
        ok, homography_left, homography_right = cv2.stereoRectifyUncalibrated(
            points_left, points_right,
            np.asarray(fundamental, np.float64).reshape(3, 3),
            (width, height),
        )
        if not ok or homography_left is None or homography_right is None:
            raise ValueError('Could not rectify the camera pair from these feature matches.')
        opencv_result = _anchor_and_validate_rectification(homography_left, homography_right, image_size)
    except (cv2.error, ValueError) as error:
        first_error = error if isinstance(error, ValueError) else ValueError('Could not rectify the camera pair from these feature matches.')

    if planar_ratio >= 0.85:
        try:
            fallback = planar_fallback()
        except ValueError:
            fallback = None
        if fallback is not None:
            return fallback
        if opencv_result is not None:
            return opencv_result
    if opencv_result is not None:
        return opencv_result
    if planar_ratio >= 0.7:
        try:
            fallback = planar_fallback()
        except ValueError:
            fallback = None
        if fallback is not None:
            return fallback
    raise first_error or ValueError('Could not rectify the camera pair from these feature matches.')


def vertical_row_stats(points_left_rect: np.ndarray, points_right_rect: np.ndarray) -> Tuple[float, float]:
    if len(points_left_rect) == 0:
        return 0.0, 0.0
    error = np.abs(points_left_rect[:, 1] - points_right_rect[:, 1])
    return float(np.median(error)), float(np.percentile(error, 90))


def refine_vertical_alignment(homography_right: np.ndarray,
                              points_left_rect: np.ndarray,
                              points_right_rect: np.ndarray,
                              image_size: Tuple[int, int]) -> Dict[str, Any]:
    """Residual vertical shift + roll + scale trim using drift-corrector math."""
    width, height = int(image_size[0]), int(image_size[1])
    median_before, p90_before = vertical_row_stats(points_left_rect, points_right_rect)
    diagnostics: Dict[str, Any] = {
        'applied': False,
        'triggerPx': VERTICAL_REFINE_TRIGGER_PX,
        'medianBeforePx': round(median_before, 4),
        'p90BeforePx': round(p90_before, 4),
        'medianAfterPx': round(median_before, 4),
        'p90AfterPx': round(p90_before, 4),
        'verticalShiftPx': 0.0,
        'rollDeg': 0.0,
        'scaleY': 1.0,
        'inliers': 0,
    }
    if median_before <= VERTICAL_REFINE_TRIGGER_PX and p90_before <= VERTICAL_REFINE_TRIGGER_PX:
        return {
            'homographyRight': homography_right,
            'pointsRightRect': points_right_rect,
            'medianErrorPx': median_before,
            'p90ErrorPx': p90_before,
            'diagnostics': diagnostics,
        }
    vertical = points_left_rect[:, 1] - points_right_rect[:, 1]
    fitted = temporal.fit_vertical_row_affine(
        points_right_rect, vertical, minimum_inliers=max(12, min(20, len(vertical)))
    )
    if fitted is None:
        diagnostics['reason'] = 'insufficient vertical inliers'
        return {
            'homographyRight': homography_right,
            'pointsRightRect': points_right_rect,
            'medianErrorPx': median_before,
            'p90ErrorPx': p90_before,
            'diagnostics': diagnostics,
        }
    (slope_x, slope_y, offset), fit_error, inlier_count = fitted
    if abs(offset) >= 0.15 * height or abs(slope_y) >= 0.05 or abs(slope_x) >= 0.05:
        diagnostics['reason'] = 'correction exceeds safe bounds'
        diagnostics['inliers'] = int(inlier_count)
        return {
            'homographyRight': homography_right,
            'pointsRightRect': points_right_rect,
            'medianErrorPx': median_before,
            'p90ErrorPx': p90_before,
            'diagnostics': diagnostics,
        }
    correction = np.array([
        [1.0, 0.0, 0.0],
        [slope_x, 1.0 + slope_y, offset],
        [0.0, 0.0, 1.0],
    ], np.float64)
    corrected_right = apply_homography(correction, points_right_rect)
    median_after, p90_after = vertical_row_stats(points_left_rect, corrected_right)
    diagnostics.update({
        'verticalShiftPx': round(float(offset), 4),
        'rollDeg': round(math.degrees(math.atan(float(slope_x))), 4),
        'scaleY': round(float(1.0 + slope_y), 5),
        'coefficients': [round(float(value), 6) for value in (slope_x, slope_y, offset)],
        'inliers': int(inlier_count),
        'fitMedianPx': round(float(fit_error), 4),
        'medianAfterPx': round(median_after, 4),
        'p90AfterPx': round(p90_after, 4),
    })
    if median_after >= median_before and p90_after >= p90_before:
        diagnostics['reason'] = 'no improvement'
        return {
            'homographyRight': homography_right,
            'pointsRightRect': points_right_rect,
            'medianErrorPx': median_before,
            'p90ErrorPx': p90_before,
            'diagnostics': diagnostics,
        }
    refined_right = _normalize_homography(correction @ homography_right)
    diagnostics['applied'] = True
    return {
        'homographyRight': refined_right,
        'pointsRightRect': corrected_right,
        'medianErrorPx': median_after,
        'p90ErrorPx': p90_after,
        'diagnostics': diagnostics,
    }


def parallax_statistics(points_left_rect: np.ndarray, points_right_rect: np.ndarray,
                        parallax_percentile: float = DEFAULT_PARALLAX_PERCENTILE,
                        width: Optional[int] = None,
                        raw_median_disparity_px: Optional[float] = None) -> Dict[str, Any]:
    percentile = float(np.clip(parallax_percentile, 0.0, 100.0))
    if len(points_left_rect) == 0:
        raise ValueError('No rectified inliers available for parallax estimation.')
    disparities = points_left_rect[:, 0] - points_right_rect[:, 0]
    median_value = float(np.median(disparities))
    shift_value = float(np.percentile(disparities, percentile))
    raw_median = median_value if raw_median_disparity_px is None else float(raw_median_disparity_px)
    vertical = np.abs(points_left_rect[:, 1] - points_right_rect[:, 1])
    threshold = -max(1.5, 0.005 * float(width or 640))
    return {
        'parallaxShiftPx': round(shift_value, 4),
        'parallaxPercentile': round(percentile, 2),
        'parallaxMedianPx': round(median_value, 4),
        'parallaxP90Px': round(float(np.percentile(disparities, 90)), 4),
        'parallaxP25Px': round(float(np.percentile(disparities, 25)), 4),
        'parallaxMinPx': round(float(np.min(disparities)), 4),
        'parallaxMaxPx': round(float(np.max(disparities)), 4),
        'rawMedianDisparityPx': round(raw_median, 4),
        'swapSuggested': bool(median_value < threshold or raw_median < threshold),
        'swapThresholdPx': round(float(threshold), 4),
        'medianVerticalPx': round(float(np.median(vertical)), 4),
        'p90VerticalPx': round(float(np.percentile(vertical, 90)), 4),
        'inliers': int(len(disparities)),
    }


def _build_maps(homography_left: np.ndarray, homography_right: np.ndarray,
                image_size: Tuple[int, int]):
    maps = []
    for homography in (homography_left, homography_right):
        map_x, map_y = cv2.initUndistortRectifyMap(
            np.eye(3), np.zeros(5), np.asarray(homography, np.float64),
            np.eye(3), image_size, cv2.CV_32FC1,
        )
        if not np.isfinite(map_x).all() or not np.isfinite(map_y).all():
            raise ValueError('The estimated camera alignment is unstable. Capture another shared scene.')
        maps.append((map_x, map_y))
    return maps


def calibrate_feature_frames(frames: Sequence[Tuple[np.ndarray, np.ndarray]],
                             parallax_percentile: float = DEFAULT_PARALLAX_PERCENTILE,
                             seed: int = 42, max_trials: int = 12,
                             ratio: float = LOWE_RATIO) -> Dict[str, Any]:
    """Runs the full multi-frame target-free self-calibration pipeline."""
    if not frames:
        raise ValueError('Upload at least one stereo frame pair.')
    try:
        percentile_value = float(parallax_percentile)
    except (TypeError, ValueError):
        raise ValueError('Parallax percentile must be numeric.') from None
    if not math.isfinite(percentile_value) or not 0.0 <= percentile_value <= 100.0:
        raise ValueError('Parallax percentile must be between 0 and 100.')
    prepared = [(_ensure_bgr(frame_left), _ensure_bgr(frame_right)) for frame_left, frame_right in frames]
    height, width = prepared[0][0].shape[:2]
    for frame_left, frame_right in prepared:
        if frame_left.shape[:2] != (height, width) or frame_right.shape[:2] != (height, width):
            raise ValueError('All accumulated frames must have the same resolution.')
    accumulated = accumulate_frame_matches(prepared, ratio=ratio, seed=seed)
    points_left = accumulated['points_left']
    points_right = accumulated['points_right']
    minimum_matches = MIN_MATCHES_SINGLE if len(prepared) == 1 else MIN_MATCHES_MULTI
    if len(points_left) < minimum_matches:
        if accumulated['total_sift_keypoints'] + accumulated['total_orb_keypoints'] < 20:
            raise ValueError('Not enough image texture found. Improve the lighting or aim both cameras at a detailed scene.')
        raise ValueError('Too few reliable features match between the cameras. Aim both cameras at a shared, detailed scene.')
    fundamental_result = estimate_fundamental_stochastic(
        points_left, points_right, (width, height), trials=max_trials, seed=seed
    )
    inlier_mask = fundamental_result['mask']
    inlier_count = int(fundamental_result['inliers'])
    minimum_inliers = max(15, int(math.ceil(len(points_left) * (0.25 if len(prepared) == 1 else 0.20))))
    if inlier_count < minimum_inliers:
        raise ValueError('Feature matches were inconsistent. Keep both cameras fixed and capture a shared, detailed scene.')
    fundamental = fundamental_result['F']
    left_inliers = points_left[inlier_mask]
    right_inliers = points_right[inlier_mask]
    homography_left, homography_right, rectification = rectify_uncalibrated_anchored(
        fundamental, left_inliers, right_inliers, (width, height)
    )
    rectified_left = apply_homography(homography_left, left_inliers)
    rectified_right = apply_homography(homography_right, right_inliers)
    refined = refine_vertical_alignment(homography_right, rectified_left, rectified_right, (width, height))
    homography_right = refined['homographyRight']
    rectified_right = refined['pointsRightRect']
    raw_median_disparity = float(np.median(left_inliers[:, 0] - right_inliers[:, 0]))
    parallax = parallax_statistics(
        rectified_left, rectified_right, percentile_value, width=width,
        raw_median_disparity_px=raw_median_disparity,
    )
    maps = _build_maps(homography_left, homography_right, (width, height))
    active = {
        'image_size': (width, height),
        'map_left': maps[0],
        'map_right': maps[1],
        'point_transform_left': homography_left,
        'point_transform_right': homography_right,
        'homography_left': homography_left,
        'homography_right': homography_right,
        'H1': homography_left,
        'H2': homography_right,
        'q': None,
        'metric': False,
        'method': 'feature',
        'matched_features': int(len(points_left)),
        'inliers': int(inlier_count),
        'inlier_ratio': round(float(inlier_count) / max(1, len(points_left)), 4),
        'frames_used': int(len(prepared)),
        'frame_matches': accumulated['frame_stats'],
        'feature_stats': {
            'siftKeypoints': int(accumulated['total_sift_keypoints']),
            'orbKeypoints': int(accumulated['total_orb_keypoints']),
            'tileCoverage': int(accumulated['tile_coverage']),
            'gridCols': GRID_COLS,
            'gridRows': GRID_ROWS,
            'ratioTest': ratio,
            'fundamentalTrials': fundamental_result['trials'],
            'bestTrial': fundamental_result['bestTrial'],
            'medianSampsonPx': round(float(fundamental_result['medianSampsonPx']), 4),
            'rawP90VerticalPx': round(float(fundamental_result['p90VerticalPx']), 4),
            'thresholdPx': round(float(fundamental_result['thresholdPx']), 4),
        },
        'fundamental': fundamental,
        'rectification': rectification,
        'vertical_error_px': round(float(refined['medianErrorPx']), 4),
        'vertical_error_p90_px': round(float(refined['p90ErrorPx']), 4),
        'vertical_error_before_px': round(float(refined['diagnostics']['medianBeforePx']), 4),
        'vertical_error_before_p90_px': round(float(refined['diagnostics']['p90BeforePx']), 4),
        'vertical_refinement': refined['diagnostics'],
        'parallax_shift_px': parallax['parallaxShiftPx'],
        'parallax_percentile': parallax['parallaxPercentile'],
        'parallax_median_px': parallax['parallaxMedianPx'],
        'parallax_stats': parallax,
        'swap_suggested': bool(parallax['swapSuggested']),
        'scale_override': None,
        'verticalErrorPx': round(float(refined['medianErrorPx']), 4),
        'verticalErrorP90Px': round(float(refined['p90ErrorPx']), 4),
        'parallaxShiftPx': parallax['parallaxShiftPx'],
        'parallaxMedianPx': parallax['parallaxMedianPx'],
        'parallaxPercentile': parallax['parallaxPercentile'],
        'swapSuggested': bool(parallax['swapSuggested']),
        'scaleOverride': None,
        'anaglyphShiftPx': parallax['parallaxMedianPx'],
    }
    return active


def shift_right_frame(frame_right: np.ndarray, shift_px: float) -> np.ndarray:
    """Moves right image content horizontally by ``shift_px``.

    After a rightward shift ``s``, a matched pair's disparity changes from
    ``x_L - x_R`` to ``x_L - (x_R + s) = d - s``.  Shifting by the background
    parallax percentile therefore anchors the far background near zero
    disparity for StereoSGBM, while a median shift centres anaglyph convergence.
    """
    if abs(float(shift_px)) < 1e-6:
        return frame_right
    height, width = frame_right.shape[:2]
    matrix = np.float32([[1.0, 0.0, float(shift_px)], [0.0, 1.0, 0.0]])
    return cv2.warpAffine(
        frame_right, matrix, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def scale_override_from_disparity(disparity_map: np.ndarray, min_disparity: float,
                                  known_distance_m: float,
                                  point: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """Derives a single-point known-distance scale override from shifted disparity."""
    try:
        known_distance = float(known_distance_m)
    except (TypeError, ValueError):
        raise ValueError('Known distance must be numeric.') from None
    if not math.isfinite(known_distance) or not 0.05 <= known_distance <= 1000.0:
        raise ValueError('Known distance must be between 0.05 and 1000 metres.')
    relative = np.asarray(disparity_map, np.float64) - float(min_disparity)
    height, width = relative.shape[:2]
    reference_point = None
    reference_disparity = None
    if point is not None:
        x = int(min(max(0, round(float(point[0]))), width - 1))
        y = int(min(max(0, round(float(point[1]))), height - 1))
        region = relative[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
        valid = region[np.isfinite(region) & (region > 0.1)]
        if valid.size >= 3:
            reference_disparity = float(np.median(valid))
            reference_point = [x, y]
        else:
            raise ValueError('No reliable stereo match at the selected scale point. Choose a textured point.')
    else:
        cx, cy = width // 2, height // 2
        region = relative[max(0, cy - 4):cy + 5, max(0, cx - 4):cx + 5]
        valid = region[np.isfinite(region) & (region > 0.1)]
        if valid.size >= 3:
            reference_disparity = float(np.median(valid))
            reference_point = [cx, cy]
        else:
            valid = relative[np.isfinite(relative) & (relative > 0.1)]
            if valid.size >= 50:
                reference_disparity = float(np.median(valid))
    if reference_disparity is None or not math.isfinite(reference_disparity) or reference_disparity <= 0.1:
        raise ValueError('No reliable parallax found for the known-distance scale override. Improve scene texture/lighting or choose another point.')
    constant = known_distance * reference_disparity
    return {
        'knownDistanceM': round(known_distance, 4),
        'referenceDisparity': round(reference_disparity, 4),
        'referencePoint': reference_point,
        'constant': round(float(constant), 6),
        'applied': True,
    }
