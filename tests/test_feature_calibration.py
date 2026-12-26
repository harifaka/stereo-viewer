"""Tests for multi-frame stochastic target-free feature self-calibration."""

import io
import math
import unittest
from unittest import mock

import cv2
import numpy as np

import app as stereo_app
import feature_calibration as fc
import temporal
from test_multiview import textured_image


def jpeg_bytes(frame, quality=95):
    ok, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError('JPEG encoding failed in test helper.')
    return io.BytesIO(buffer.tobytes())


def translation_pair(vertical_shift=2.0, horizontal_shift=-12.0, adjust_exposure=True):
    left = textured_image()
    matrix = np.array([[1, 0, horizontal_shift], [0, 1, vertical_shift]], np.float32)
    right = cv2.warpAffine(left, matrix, (left.shape[1], left.shape[0]))
    if adjust_exposure:
        right = np.clip(
            right.astype(np.float32) * np.array([1.2, 0.8, 1.05]) + np.array([15, -5, 8]),
            0, 255,
        ).astype(np.uint8)
    return left, right


def synthetic_3d_correspondences(seed=0, width=1280, height=720):
    rng = np.random.default_rng(seed)
    k_left = np.array([[900.0, 0.0, width / 2], [0.0, 900.0, height / 2], [0.0, 0.0, 1.0]])
    k_right = np.array([[920.0, 0.0, width / 2 + 8], [0.0, 915.0, height / 2 - 5], [0.0, 0.0, 1.0]])

    def rotate(axis, degrees):
        matrix = np.eye(3)
        angle = math.radians(degrees)
        if axis == 'x':
            matrix[1:, 1:] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        elif axis == 'y':
            matrix[0, 0] = math.cos(angle)
            matrix[0, 2] = math.sin(angle)
            matrix[2, 0] = -math.sin(angle)
            matrix[2, 2] = math.cos(angle)
        else:
            matrix[:2, :2] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
        return matrix

    rotation = rotate('y', 4) @ rotate('x', 2) @ rotate('z', 1)
    translation = np.array([[80.0], [10.0], [3.0]])
    projection_left = k_left @ np.hstack([np.eye(3), np.zeros((3, 1))])
    projection_right = k_right @ np.hstack([rotation, translation])
    points = rng.uniform(-250, 250, (400, 3))
    points[:, 2] = rng.uniform(500, 1400, 400)

    def project(projection, xyz):
        homogeneous = np.hstack([xyz, np.ones((len(xyz), 1))])
        projected = (projection @ homogeneous.T).T
        return projected[:, :2] / projected[:, 2:3]

    left = project(projection_left, points)
    right = project(projection_right, points)
    mask = (
        (left[:, 0] > 10) & (left[:, 0] < width - 10)
        & (left[:, 1] > 10) & (left[:, 1] < height - 10)
        & (right[:, 0] > 10) & (right[:, 0] < width - 10)
        & (right[:, 1] > 10) & (right[:, 1] < height - 10)
    )
    return left[mask].astype(np.float32), right[mask].astype(np.float32), rotation, translation, (width, height)


class FeaturePreprocessingTests(unittest.TestCase):
    def test_normalize_pair_compensates_exposure_and_white_balance(self):
        left = textured_image()
        right = np.clip(
            left.astype(np.float32) * np.array([1.35, 0.7, 1.1]) + np.array([30, -12, 18]),
            0, 255,
        ).astype(np.uint8)
        gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        before = abs(float(np.mean(gray_left)) - float(np.mean(gray_right)))
        normalized_left, normalized_right = fc.normalize_pair(left, right)
        after = abs(float(np.mean(normalized_left)) - float(np.mean(normalized_right)))
        correlation = float(np.corrcoef(normalized_left.ravel(), normalized_right.ravel())[0, 1])
        self.assertLess(after, before + 2.0)
        self.assertGreater(correlation, 0.85)
        self.assertEqual(normalized_left.shape, gray_left.shape)

    def test_grid_extraction_includes_sift_rootsift_orb_and_tile_buckets(self):
        left, right = translation_pair()
        gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        features = fc.extract_grid_features(gray)
        self.assertEqual(fc.GRID_COLS, 8)
        self.assertEqual(fc.GRID_ROWS, 6)
        self.assertGreater(features['counts']['sift'], 100)
        self.assertEqual(features['counts']['rootsift'], features['counts']['sift'])
        self.assertGreater(features['counts']['orb'], 100)
        self.assertGreater(features['counts']['siftTiles'], 15)
        self.assertGreater(features['counts']['orbTiles'], 15)
        # RootSIFT is L1-normalized then square-rooted.
        descriptors = features['rootsift']['descriptors']
        norms = np.sum(np.abs(descriptors ** 2), axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=1e-4))

        matched = fc.match_frame_pair(left, right)
        self.assertGreater(matched['matches'], 100)
        for kind in ('sift', 'rootsift', 'orb'):
            self.assertGreater(matched['matchesByKind'][kind], 0)

    def test_bidirectional_matching_rejects_unrelated_images(self):
        rng = np.random.default_rng(0)
        first = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        second = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        matched = fc.match_frame_pair(first, second)
        self.assertLess(matched['matches'], 30)

    def test_shared_vertical_row_affine_math(self):
        points = np.array([[10.0, 20.0], [200.0, 80.0], [40.0, 200.0], [300.0, 220.0]])
        vertical = 1.5 + 0.003 * points[:, 0] - 0.001 * points[:, 1]
        fitted = temporal.fit_vertical_row_affine(points, vertical, minimum_inliers=4)
        self.assertIsNotNone(fitted)
        (slope_x, slope_y, offset), error, inliers = fitted
        self.assertAlmostEqual(slope_x, 0.003, places=4)
        self.assertAlmostEqual(slope_y, -0.001, places=4)
        self.assertAlmostEqual(offset, 1.5, places=3)
        self.assertEqual(inliers, 4)
        self.assertGreater(error, 0.5)


class FeatureGeometryTests(unittest.TestCase):
    def test_stochastic_fundamental_selects_consensus_and_rejects_outliers(self):
        left, right, _rotation, _translation, size = synthetic_3d_correspondences(seed=2)
        corrupted = right.copy()
        rng = np.random.default_rng(9)
        corrupt_indices = rng.choice(len(corrupted), size=25, replace=False)
        corrupted[corrupt_indices] += rng.uniform(40, 160, size=(len(corrupt_indices), 2))
        result = fc.estimate_fundamental_stochastic(
            left, corrupted, size, trials=6, seed=11
        )
        self.assertEqual(result['F'].shape, (3, 3))
        self.assertEqual(len(result['trials']), 6)
        self.assertGreater(result['inliers'], len(left) * 0.7)
        self.assertLess(result['medianSampsonPx'], 1.5)
        scores = [record['score'] for record in result['trials']]
        self.assertAlmostEqual(result['score'], min(scores), places=4)
        self.assertLessEqual(np.count_nonzero(result['mask'][corrupt_indices]), 5)

    def test_anchored_rectification_validates_homographies_and_rejects_degenerates(self):
        left, right, _rotation, _translation, size = synthetic_3d_correspondences(seed=0)
        fundamental, mask = cv2.findFundamentalMat(
            left, right, cv2.USAC_MAGSAC, 1.0, 0.9999, 2000
        )
        inliers = mask.ravel().astype(bool)
        h_left, h_right, diagnostics = fc.rectify_uncalibrated_anchored(
            fundamental, left[inliers], right[inliers], size
        )
        self.assertEqual(diagnostics['method'], 'stereoRectifyUncalibrated')
        self.assertIn('determinant', diagnostics['homographyLeft'])
        self.assertIn('conditionNumber', diagnostics['homographyRight'])
        for homography in (h_left, h_right):
            normalized = fc._normalize_homography(homography)
            self.assertGreater(abs(float(np.linalg.det(normalized))), 1e-4)
            self.assertLess(float(np.linalg.cond(normalized[:2, :2])), fc.MAX_LINEAR_CONDITION)
        corners = np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]], float)
        for homography in (h_left, h_right):
            projected = fc.apply_homography(homography, corners)
            self.assertGreaterEqual(projected[:, 0].min(), -0.15 * size[0])
            self.assertLessEqual(projected[:, 0].max(), 1.15 * size[0])
            self.assertGreaterEqual(projected[:, 1].min(), -0.15 * size[1])
            self.assertLessEqual(projected[:, 1].max(), 1.15 * size[1])
        rect_left = fc.apply_homography(h_left, left[inliers])
        rect_right = fc.apply_homography(h_right, right[inliers])
        median_error, p90_error = fc.vertical_row_stats(rect_left, rect_right)
        self.assertLess(median_error, 0.5)
        self.assertLess(p90_error, 1.5)

        for degenerate in (
            np.zeros((3, 3)),
            np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]], float),
            np.array([[1, 0, 0], [50, 1, 0], [0, 0, 1]], float),
            np.array([[1, 0, 3], [0, 1, 0], [0.5, 0.5, 1]], float),
        ):
            with self.assertRaises(ValueError):
                fc._homography_checks(degenerate, size)

    def test_vertical_refinement_reduces_above_threshold_error(self):
        rng = np.random.default_rng(4)
        left = np.column_stack([
            rng.uniform(20, 620, 120), rng.uniform(20, 460, 120)
        ]).astype(np.float32)
        right = left.copy()
        right[:, 1] -= 1.5 + 0.003 * right[:, 0]
        refined = fc.refine_vertical_alignment(np.eye(3), left, right, (640, 480))
        diagnostics = refined['diagnostics']
        self.assertTrue(diagnostics['applied'])
        self.assertLess(refined['medianErrorPx'], 0.05)
        self.assertLess(refined['p90ErrorPx'], 0.05)
        self.assertGreater(diagnostics['medianBeforePx'], 1.0)
        self.assertAlmostEqual(diagnostics['verticalShiftPx'], 1.5, delta=0.05)
        self.assertLess(abs(diagnostics['rollDeg']), 0.3)
        self.assertGreater(abs(diagnostics['rollDeg']), 0.05)

        small = left.copy()
        small[:, 1] -= 0.1
        untouched = fc.refine_vertical_alignment(np.eye(3), left, small, (640, 480))
        self.assertFalse(untouched['diagnostics']['applied'])

    def test_parallax_percentile_median_and_inverted_order_detection(self):
        left = np.column_stack([
            np.linspace(50, 600, 200), np.linspace(30, 200, 200)
        ])
        disparities = np.linspace(2.0, 42.0, 200)
        right = left.copy()
        right[:, 0] -= disparities
        stats = fc.parallax_statistics(left, right, parallax_percentile=20.0, width=640)
        self.assertAlmostEqual(stats['parallaxShiftPx'], round(float(np.percentile(disparities, 20)), 4), places=3)
        self.assertAlmostEqual(stats['parallaxMedianPx'], round(float(np.median(disparities)), 4), places=3)
        self.assertFalse(stats['swapSuggested'])
        median_stats = fc.parallax_statistics(left, right, parallax_percentile=50.0, width=640)
        self.assertAlmostEqual(median_stats['parallaxShiftPx'], stats['parallaxMedianPx'], places=3)

        inverted_right = left.copy()
        inverted_right[:, 0] += disparities
        inverted = fc.parallax_statistics(left, inverted_right, width=640)
        self.assertTrue(inverted['swapSuggested'])
        raw_inverted = fc.parallax_statistics(
            left, inverted_right, width=640, raw_median_disparity_px=-18.0
        )
        self.assertTrue(raw_inverted['swapSuggested'])

    def test_scale_override_from_disparity_uses_reference_point(self):
        disparity = np.full((240, 320), 4.0, np.float32)
        disparity[110:130, 150:170] = 24.5
        override = fc.scale_override_from_disparity(
            disparity, 0.0, 2.5, point=(160, 120)
        )
        self.assertTrue(override['applied'])
        self.assertEqual(override['referencePoint'], [160, 120])
        self.assertAlmostEqual(override['referenceDisparity'], 24.5, places=2)
        self.assertAlmostEqual(override['constant'], 2.5 * 24.5, places=2)
        with self.assertRaises(ValueError):
            fc.scale_override_from_disparity(np.zeros((240, 320), np.float32), 0.0, 2.0)
        with self.assertRaises(ValueError):
            fc.scale_override_from_disparity(disparity, 0.0, -1.0)

    def test_pipeline_single_multi_inverted_and_blank_frames(self):
        left, right = translation_pair()
        single = fc.calibrate_feature_frames([(left, right)])
        self.assertEqual(single['frames_used'], 1)
        self.assertGreater(single['matched_features'], 100)
        self.assertGreater(single['inliers'], 80)
        self.assertLess(single['vertical_error_px'], 0.5)
        self.assertGreater(single['parallax_shift_px'], 8.0)
        self.assertLess(single['parallax_shift_px'], 14.0)
        self.assertLess(single['parallax_median_px'], 14.0)
        self.assertFalse(single['swap_suggested'])
        self.assertEqual(single['image_size'], (320, 240))
        self.assertEqual(single['map_left'][0].shape, (240, 320))
        self.assertEqual(single['map_right'][1].shape, (240, 320))
        self.assertIn(single['rectification']['method'], ('stereoRectifyUncalibrated', 'planar-affine-fallback'))
        self.assertIn('siftKeypoints', single['feature_stats'])
        self.assertEqual(single['feature_stats']['gridCols'], 8)
        self.assertEqual(single['feature_stats']['gridRows'], 6)
        self.assertEqual(len(single['feature_stats']['fundamentalTrials']), 12)

        frames = []
        for index in range(6):
            noise = np.random.default_rng(index).normal(0, 2, left.shape)
            frames.append((
                np.clip(left.astype(np.float32) + noise, 0, 255).astype(np.uint8),
                np.clip(right.astype(np.float32) + noise, 0, 255).astype(np.uint8),
            ))
        accumulated = fc.calibrate_feature_frames(frames)
        self.assertEqual(accumulated['frames_used'], 6)
        self.assertEqual(len(accumulated['frame_matches']), 6)
        self.assertGreater(accumulated['matched_features'], single['matched_features'])
        self.assertGreater(accumulated['inliers'], single['inliers'])
        self.assertLess(accumulated['vertical_error_px'], 0.5)
        self.assertGreater(accumulated['parallax_shift_px'], 8.0)
        self.assertGreater(accumulated['feature_stats']['tileCoverage'], 20)

        inverted_left = textured_image()
        inverted_right = textured_image(shift=12)
        inverted = fc.calibrate_feature_frames([(inverted_left, inverted_right)])
        self.assertTrue(inverted['swap_suggested'])
        self.assertLess(inverted['parallax_shift_px'], -5.0)

        blank_left = np.zeros((240, 320, 3), np.uint8)
        blank_right = np.zeros((240, 320, 3), np.uint8)
        with self.assertRaises(ValueError):
            fc.calibrate_feature_frames([(blank_left, blank_right)])


class FeatureApiTests(unittest.TestCase):
    def setUp(self):
        self.client = stereo_app.app.test_client()
        self.client.delete('/api/stereo-calibration')
        self.client.post('/api/output-settings', json={'view': 'disparity', 'bokehThreshold': 0.45, 'bokehBlur': 31})
        self.left, self.right = translation_pair()

    def tearDown(self):
        self.client.delete('/api/stereo-calibration')
        self.client.post('/api/output-settings', json={'view': 'disparity', 'bokehThreshold': 0.45, 'bokehBlur': 31})

    def _align_feature(self, left=None, right=None, extra=None):
        left = self.left if left is None else left
        right = self.right if right is None else right
        data = {
            'left': (jpeg_bytes(left), 'left.jpg'),
            'right': (jpeg_bytes(right), 'right.jpg'),
            'method': 'feature',
        }
        if extra:
            data.update(extra)
        return self.client.post('/api/stereo-calibration', data=data, content_type='multipart/form-data')

    def test_modal_exposes_translated_feature_accumulation_and_scale_controls(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        for token in (
            'id="featureParallaxPercentile"', 'id="featureFrameCount"',
            'id="featureKnownDistanceM"', 'id="accumulateFeature"',
            'id="addFeatureFrame"', 'id="calibrateFeatureFrames"',
            'id="applyFeatureScale"', 'id="clearFeatureScale"',
            'id="featureSwapSuggestion"', 'id="swapFromCalibration"',
            'id="featureAccumulateStatus"',
            'Accumulate frames (target-free)', 'Scale by known distance (m)',
            'Feature alignment (no target)',
            'Képkockák gyűjtése (céltábla nélkül)', 'Méretezés ismert távolsággal (m)',
            'Céltábla nélküli önkalibrálás',
        ):
            self.assertIn(token, page)

    def test_single_pair_alignment_headers_and_metric_lock(self):
        response = self._align_feature(extra={'parallaxPercentile': '20'})
        self.assertEqual(response.status_code, 200, response.get_json())
        status = response.get_json()
        self.assertEqual(status['method'], 'feature')
        self.assertTrue(status['calibrated'])
        self.assertFalse(status['metric'])
        self.assertGreater(status['inliers'], 80)
        self.assertGreaterEqual(status['matchedFeatures'], status['inliers'])
        self.assertEqual(status['framesUsed'], 1)
        self.assertIn('verticalErrorPx', status)
        self.assertLess(status['verticalErrorPx'], 0.5)
        self.assertGreater(status['parallaxShiftPx'], 8.0)
        self.assertLess(status['parallaxShiftPx'], 14.0)
        self.assertFalse(status['swapSuggested'])
        self.assertIn('rectification', status)
        self.assertIn('verticalRefinement', status)
        self.assertIn('featureStats', status)
        active = stereo_app.calibration_state['active']
        self.assertEqual(active['parallax_shift_px'], status['parallaxShiftPx'])
        self.assertIsNotNone(active['map_left'])
        self.assertIsNotNone(active['map_right'])
        self.assertEqual(active['map_left'][0].shape, (240, 320))

        for view in ('disparity', 'anaglyph', 'bokeh'):
            self.client.post('/api/output-settings', json={'view': view, 'bokehThreshold': 0.45, 'bokehBlur': 31})
            response = self.client.post('/api/disparity', data={
                'left': (jpeg_bytes(self.left), 'left.jpg'),
                'right': (jpeg_bytes(self.right), 'right.jpg'),
            }, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, 'image/jpeg')
            self.assertEqual(response.headers['X-Output-View'], view)
            header = response.headers.get('X-Temporal-Data')
            self.assertIsNotNone(header)
            temporal_data = __import__('json').loads(header)
            self.assertIn('verticalErrorPx', temporal_data)
            self.assertIn('inlierCount', temporal_data)
            self.assertIn('inliers', temporal_data)
            self.assertIn('parallaxShiftPx', temporal_data)
            self.assertEqual(temporal_data['inlierCount'], status['inliers'])
            self.assertAlmostEqual(temporal_data['verticalErrorPx'], status['verticalErrorPx'], places=4)
            self.assertAlmostEqual(temporal_data['parallaxShiftPx'], status['parallaxShiftPx'], places=4)
            feature = temporal_data['featureAlignment']
            self.assertEqual(feature['parallaxPercentile'], 20.0)
            self.assertAlmostEqual(feature['appliedDisparityShiftPx'], status['parallaxShiftPx'], places=3)
            self.assertAlmostEqual(feature['appliedAnaglyphShiftPx'], status['parallaxMedianPx'], places=3)

        self.client.post('/api/output-settings', json={'view': 'disparity'})
        response = self.client.post('/api/disparity', data={
            'left': (jpeg_bytes(self.left), 'left.jpg'),
            'right': (jpeg_bytes(self.right), 'right.jpg'),
        }, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 200)
        stream = self.client.get('/api/stereo/stream', buffered=False)
        self.assertEqual(stream.status_code, 200)
        self.assertIn('multipart/x-mixed-replace', stream.content_type)
        first_chunk = stream.response.next() if hasattr(stream.response, 'next') else None
        if first_chunk is not None:
            chunk = first_chunk if isinstance(first_chunk, bytes) else b''.join(first_chunk)
            self.assertTrue(len(chunk) > 0)
        stream.close()

        response = self.client.post('/api/measure', data={
            'left': (jpeg_bytes(self.left), 'left.jpg'),
            'right': (jpeg_bytes(self.right), 'right.jpg'),
            'x': '100', 'y': '100',
        }, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 422)
        self.assertIn('relative disparity', response.get_json()['error'].lower())

    def test_known_distance_scale_override_unlocks_single_point_measurement(self):
        response = self.client.post('/api/stereo-calibration/feature/scale', json={'knownDistanceM': 2.0})
        self.assertEqual(response.status_code, 409)

        got = self._align_feature()
        self.assertEqual(got.status_code, 200)
        self.assertIsNotNone(stereo_app.calibration_state['feature_last_pair'])
        disparity_map = np.full((240, 320), 20.0, np.float32)
        with mock.patch.object(stereo_app, 'compute_disparity', return_value=(disparity_map, 'cpu')):
            response = self.client.post(
                '/api/stereo-calibration/feature/scale',
                json={'knownDistanceM': 2.0, 'x': 100, 'y': 100},
            )
            self.assertEqual(response.status_code, 200, response.get_json())
            scaled = response.get_json()
            self.assertTrue(scaled['scaleApplied'])
            override = scaled['scaleOverride']
            self.assertEqual(override['referencePoint'], [100, 100])
            self.assertAlmostEqual(override['referenceDisparity'], 20.0, places=2)
            self.assertAlmostEqual(override['knownDistanceM'], 2.0, places=2)

            response = self.client.post('/api/measure', data={
                'left': (jpeg_bytes(self.left), 'left.jpg'),
                'right': (jpeg_bytes(self.right), 'right.jpg'),
                'x': '100', 'y': '100',
            }, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 200, response.get_json())
            measurement = response.get_json()
            self.assertAlmostEqual(measurement['distanceM'], 2.0, places=2)
            self.assertAlmostEqual(measurement['relativeDisparity'], 20.0, places=2)
            self.assertTrue(measurement['scaleOverride'])

            response = self.client.post('/api/disparity', data={
                'left': (jpeg_bytes(self.left), 'left.jpg'),
                'right': (jpeg_bytes(self.right), 'right.jpg'),
                'measureX': '100', 'measureY': '100',
            }, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 200)
            header_measurement = __import__('json').loads(response.headers['X-Measurement'])
            self.assertAlmostEqual(header_measurement['measurement']['distanceM'], 2.0, places=2)

        response = self.client.delete('/api/stereo-calibration/feature/scale')
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.get_json()['scaleApplied'])
        response = self.client.post('/api/measure', data={
            'left': (jpeg_bytes(self.left), 'left.jpg'),
            'right': (jpeg_bytes(self.right), 'right.jpg'),
            'x': '100', 'y': '100',
        }, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 422)
        self.assertIn('relative disparity', response.get_json()['error'].lower())

    def test_accumulated_frames_endpoints_require_six_frames_and_calibrate(self):
        response = self.client.post('/api/stereo-calibration/feature/calibrate', data={}, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)
        base_left, base_right = self.left, self.right
        for index in range(5):
            noise = np.random.default_rng(index).normal(0, 2, base_left.shape)
            frame_left = np.clip(base_left.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            frame_right = np.clip(base_right.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            response = self.client.post('/api/stereo-calibration/feature/frame', data={
                'left': (jpeg_bytes(frame_left), 'left.jpg'),
                'right': (jpeg_bytes(frame_right), 'right.jpg'),
            }, content_type='multipart/form-data')
            self.assertEqual(response.status_code, 200, response.get_json())
            self.assertEqual(response.get_json()['featureFrames'], index + 1)
        status = self.client.get('/api/stereo-calibration').get_json()
        self.assertEqual(status['featureFrames'], 5)
        self.assertFalse(status['featureFramesReady'])
        self.assertEqual(status['featureFramesMin'], 6)
        self.assertEqual(status['featureFramesMax'], 12)
        response = self.client.post('/api/stereo-calibration/feature/calibrate', data={}, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 400)

        noise = np.random.default_rng(99).normal(0, 2, base_left.shape)
        response = self.client.post('/api/stereo-calibration/feature/frame', data={
            'left': (jpeg_bytes(np.clip(base_left.astype(np.float32) + noise, 0, 255).astype(np.uint8)), 'left.jpg'),
            'right': (jpeg_bytes(np.clip(base_right.astype(np.float32) + noise, 0, 255).astype(np.uint8)), 'right.jpg'),
        }, content_type='multipart/form-data')
        self.assertTrue(response.get_json()['featureFramesReady'])
        response = self.client.post(
            '/api/stereo-calibration/feature/calibrate',
            data={'parallaxPercentile': '20'},
            content_type='multipart/form-data',
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        status = response.get_json()
        self.assertTrue(status['calibrated'])
        self.assertEqual(status['method'], 'feature')
        self.assertEqual(status['framesUsed'], 6)
        self.assertEqual(status['featureFrames'], 0)
        self.assertGreater(status['inliers'], 100)
        self.assertLess(status['verticalErrorPx'], 0.5)
        self.assertGreater(status['parallaxShiftPx'], 8.0)
        cleared = self.client.delete('/api/stereo-calibration/feature/frames')
        self.assertEqual(cleared.status_code, 200)
        self.assertTrue(cleared.get_json()['cleared'])

    def test_inverted_capture_suggests_swap_and_anaglyph_uses_median_shift(self):
        inverted_left = textured_image()
        inverted_right = textured_image(shift=12)
        response = self._align_feature(left=inverted_left, right=inverted_right)
        self.assertEqual(response.status_code, 200, response.get_json())
        status = response.get_json()
        self.assertTrue(status['swapSuggested'])
        self.assertLess(status['parallaxShiftPx'], -5.0)

        # Deterministic active feature calibration checks median vs percentile
        # shifts independently of scene content.
        fake_active = {
            'image_size': (320, 240),
            'map_left': (np.zeros((240, 320), np.float32), np.zeros((240, 320), np.float32)),
            'map_right': (np.zeros((240, 320), np.float32), np.zeros((240, 320), np.float32)),
            'point_transform_left': np.eye(3),
            'point_transform_right': np.eye(3),
            'q': None,
            'metric': False,
            'method': 'feature',
            'matched_features': 200,
            'inliers': 123,
            'inlier_ratio': 0.615,
            'frames_used': 3,
            'vertical_error_px': 0.3,
            'vertical_error_p90_px': 0.8,
            'parallax_shift_px': 10.0,
            'parallax_percentile': 20.0,
            'parallax_median_px': 20.0,
            'parallax_stats': {},
            'swap_suggested': False,
            'vertical_refinement': {'applied': True},
            'rectification': {'method': 'stereoRectifyUncalibrated'},
            'scale_override': None,
        }
        with stereo_app.calibration_lock:
            stereo_app.calibration_state.update({
                'active': fake_active, 'method': 'feature',
                'captures': [], 'board': None, 'last_error': None,
            })
        with params_lock_patch():
            self.client.post('/api/calibrate', json={'minDisparity': 0})
            for view, expected_shift in (('disparity', 10.0), ('anaglyph', 20.0)):
                self.client.post('/api/output-settings', json={'view': view, 'bokehThreshold': 0.45, 'bokehBlur': 31})
                response = self.client.post('/api/disparity', data={
                    'left': (jpeg_bytes(self.left), 'left.jpg'),
                    'right': (jpeg_bytes(self.right), 'right.jpg'),
                }, content_type='multipart/form-data')
                self.assertEqual(response.status_code, 200)
                header = __import__('json').loads(response.headers['X-Temporal-Data'])
                self.assertAlmostEqual(header['verticalErrorPx'], 0.3, places=3)
                self.assertEqual(header['inlierCount'], 123)
                self.assertAlmostEqual(header['parallaxShiftPx'], 10.0, places=2)
                feature = header['featureAlignment']
                if view == 'anaglyph':
                    self.assertAlmostEqual(feature['appliedAnaglyphShiftPx'], expected_shift, places=2)
                else:
                    self.assertAlmostEqual(feature['appliedDisparityShiftPx'], expected_shift, places=2)
        self.client.post('/api/calibrate', json={'minDisparity': 0})


class params_lock_patch:
    """Small context manager keeping stereo params deterministic in one test."""

    def __enter__(self):
        with stereo_app.params_lock:
            self.original = stereo_app.stereo_params.copy()
        stereo_app.stereo_params['minDisparity'] = 0
        return self

    def __exit__(self, exc_type, exc, tb):
        with stereo_app.params_lock:
            stereo_app.stereo_params.update(self.original)


if __name__ == '__main__':
    unittest.main()
