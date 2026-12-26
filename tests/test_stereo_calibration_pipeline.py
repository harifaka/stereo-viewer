"""Tests for the stochastic stereo calibration pipeline, ChArUco targets and modal APIs."""

import io
import math
import unittest

import cv2
import numpy as np

import app as stereo_app
import calibration_pipeline as calibration


def rotation(axis, degrees):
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


def jpeg_bytes(frame):
    ok, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError('JPEG encoding failed in test helper.')
    return io.BytesIO(buffer.tobytes())


# A vertical/oblique stereo rig used by both direct pipeline and API tests.
K_LEFT = np.array([[620.0, 0.0, 320.0], [0.0, 620.0, 240.0], [0.0, 0.0, 1.0]])
K_RIGHT = np.array([[628.0, 0.0, 315.0], [0.0, 625.0, 242.0], [0.0, 0.0, 1.0]])
DIST_LEFT = np.array([-0.12, 0.04, 0.001, -0.001, 0.01])
DIST_RIGHT = np.array([-0.10, 0.03, -0.001, 0.001, 0.0])
R_TRUE = rotation('z', 18) @ rotation('y', 22) @ rotation('x', -15)
T_TRUE = np.array([8.0, -92.0, 16.0])


def synthetic_views(object_points, count=10, seed=3, outlier_index=7):
    rng = np.random.default_rng(seed)
    center = np.mean(object_points, axis=0)
    views = []
    for index in range(count):
        board_rotation = (
            rotation('x', rng.uniform(-30, 30))
            @ rotation('y', rng.uniform(-30, 30))
            @ rotation('z', rng.uniform(-15, 15))
        )
        board_translation = (
            np.array([rng.uniform(-50, 50), rng.uniform(-40, 40), rng.uniform(240, 420)])
            - board_rotation @ center
        )
        left_image = calibration._project_points_np(
            object_points, board_rotation, board_translation, K_LEFT, DIST_LEFT
        ) + rng.normal(0, 0.25, (len(object_points), 2))
        right_rotation = R_TRUE @ board_rotation
        right_translation = R_TRUE @ board_translation + T_TRUE
        right_image = calibration._project_points_np(
            object_points, right_rotation, right_translation, K_RIGHT, DIST_RIGHT
        ) + rng.normal(0, 0.25, (len(object_points), 2))
        if index == outlier_index:
            right_image = right_image + np.array([35.0, -20.0])
        views.append({
            'left_object': object_points,
            'left_image': left_image,
            'right_object': object_points,
            'right_image': right_image,
            'left_ids': np.arange(len(object_points)),
            'right_ids': np.arange(len(object_points)),
            'index': 100 + index,
            'skew_ms': 0.0,
        })
    return views


def warped_target_pairs(count=8, seed=7):
    params = calibration.DEFAULT_CHARUCO_PARAMS
    board_image = calibration.render_charuco_board_image(params, 80)
    board_height, board_width = board_image.shape
    object_points = calibration.charuco_object_points(params)
    center = np.array([42.0, 30.0, 0.0])
    rng = np.random.default_rng(seed)

    def project_rect(rotation_matrix, translation, K, dist):
        rectangle = np.array([[0, 0, 0], [84, 0, 0], [84, 60, 0], [0, 60, 0]], np.float64)
        return calibration._project_points_np(
            rectangle, rotation_matrix, translation, K, dist
        ).astype(np.float32)

    pairs = []
    attempts = 0
    while len(pairs) < count and attempts < 6000:
        attempts += 1
        board_rotation = (
            rotation('x', rng.uniform(-28, 28))
            @ rotation('y', rng.uniform(-28, 28))
            @ rotation('z', rng.uniform(-12, 12))
        )
        # Place the board centre on a random left-camera ray, then keep only
        # views whose projected corners stay inside both cameras.
        desired_pixel = np.array([rng.uniform(210, 430), rng.uniform(170, 330), 1.0])
        desired_depth = rng.uniform(300, 460)
        left_camera_center = np.linalg.solve(K_LEFT, desired_pixel) * desired_depth
        board_translation = left_camera_center - board_rotation @ center
        right_rotation = R_TRUE @ board_rotation
        right_translation = R_TRUE @ board_translation + T_TRUE
        left_points = calibration._project_points_np(
            object_points, board_rotation, board_translation, K_LEFT, DIST_LEFT
        )
        right_points = calibration._project_points_np(
            object_points, right_rotation, right_translation, K_RIGHT, DIST_RIGHT
        )
        if not (left_points.min() > 25 and left_points.max() < np.array([615, 455])).all():
            continue
        if not (right_points.min() > 25 and right_points.max() < np.array([615, 455])).all():
            continue
        frames = []
        for rotation_matrix, translation, K, dist in (
            (board_rotation, board_translation, K_LEFT, DIST_LEFT),
            (right_rotation, right_translation, K_RIGHT, DIST_RIGHT),
        ):
            destination = project_rect(rotation_matrix, translation, K, dist)
            source = np.array([
                [0, 0], [board_width, 0], [board_width, board_height], [0, board_height]
            ], np.float32)
            homography = cv2.getPerspectiveTransform(source, destination)
            warped = cv2.warpPerspective(board_image, homography, (640, 480), borderValue=255)
            frames.append(cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR))
        pairs.append(tuple(frames))
    if len(pairs) < count:
        raise RuntimeError('Could not generate enough fitting ChArUco test views.')
    return pairs


class CalibrationTargetTests(unittest.TestCase):
    def test_charuco_defaults_and_validation(self):
        defaults = calibration.validate_charuco_params()
        self.assertEqual(defaults['squaresAcross'], 7)
        self.assertEqual(defaults['squaresDown'], 5)
        self.assertAlmostEqual(defaults['squareSizeMm'], 12.0)
        self.assertAlmostEqual(defaults['markerRatio'], 0.72)
        self.assertEqual(defaults['dictionary'], 'DICT_4X4_50')
        for dictionary in ('DICT_4X4_50', 'DICT_5X5_100', 'DICT_6X6_250'):
            self.assertEqual(calibration.validate_charuco_params({'dictionary': dictionary})['dictionary'], dictionary)
        for bad in (
            {'dictionary': 'DICT_ARUCO_ORIGINAL'},
            {'squaresAcross': 2},
            {'markerRatio': 0.2},
            {'squareSizeMm': -1},
        ):
            with self.assertRaises(ValueError):
                calibration.validate_charuco_params(bad)

    def test_charuco_svg_is_white_bordered_high_contrast_and_physical(self):
        params = calibration.DEFAULT_CHARUCO_PARAMS
        svg = calibration.render_charuco_board_svg(params)
        self.assertIn('width="108.000mm"', svg)
        self.assertIn('height="84.000mm"', svg)
        self.assertIn('fill="#ffffff"', svg)
        self.assertIn('data:image/png;base64,', svg)
        dimensions = calibration.board_dimensions_mm('charuco', params)
        self.assertEqual(dimensions['quietZoneSquares'], 1.0)
        self.assertEqual(dimensions['widthMm'], 108.0)
        self.assertEqual(dimensions['heightMm'], 84.0)
        image = calibration.render_charuco_board_image(params)
        self.assertEqual(int(image.min()), 0)
        self.assertEqual(int(image.max()), 255)
        # White quiet zone is at least one square wide/large around the board.
        self.assertGreaterEqual(dimensions['quietZoneMm'], params['squareSizeMm'])
        self.assertGreater(dimensions['widthMm'], dimensions['boardWidthMm'])
        self.assertGreater(dimensions['heightMm'], dimensions['boardHeightMm'])

        client = stereo_app.app.test_client()
        response = client.get('/calibration-target.svg?target=charuco&squaresAcross=7&squaresDown=5&squareSizeMm=12&markerRatio=0.72&dictionary=DICT_4X4_50')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, 'image/svg+xml')
        self.assertIn(b'width="108.000mm"', response.data)
        response = client.get('/api/calibration-target/meta?target=charuco')
        self.assertEqual(response.status_code, 200)
        meta = response.get_json()
        self.assertEqual(meta['targetType'], 'charuco')
        self.assertEqual(meta['widthMm'], 108.0)
        self.assertEqual(meta['heightMm'], 84.0)
        self.assertIn('target=charuco', meta['svgUrl'])
        response = client.get('/calibration-target-view?target=charuco')
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        for token in ('50 mm reference', 'scaleSlider', 'fullscreenButton', 'Reset scale'):
            self.assertIn(token, page)

    def test_checkerboard_target_and_pdf_remain_backward_compatible(self):
        client = stereo_app.app.test_client()
        response = client.get('/calibration-target.svg?columns=9&rows=6&squareSizeMm=18')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'width="180.0mm"', response.data)
        self.assertIn(b'height="126.0mm"', response.data)
        response = client.get('/calibration-target.pdf?columns=9&rows=6&squareSizeMm=18')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, 'application/pdf')
        self.assertTrue(response.data.startswith(b'%PDF'))
        response = client.get('/calibration-target.pdf?target=charuco')
        self.assertEqual(response.status_code, 400)

    def test_detects_partial_board_and_rejects_blur_or_glare(self):
        params = calibration.DEFAULT_CHARUCO_PARAMS
        board_image = calibration.render_charuco_board_image(params, 80)
        height, width = board_image.shape
        canvas = np.full((480, 640), 255, np.uint8)
        resized = cv2.resize(board_image, (int(width * 2.2), int(height * 2.2)), interpolation=cv2.INTER_NEAREST)
        rheight, rwidth = resized.shape
        source = np.float32([[0, 0], [rwidth, 0], [rwidth, rheight], [0, rheight]])
        destination = np.float32([[150, 90], [500, 100], [490, 400], [140, 380]])
        homography = cv2.getPerspectiveTransform(source, destination)
        warped = cv2.warpPerspective(resized, homography, (640, 480), borderValue=255)
        frame = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
        detection = calibration.detect_charuco(frame, params)
        self.assertIsNotNone(detection)
        self.assertGreaterEqual(detection['corner_count'], calibration.CHARUCO_MIN_CORNERS)
        self.assertTrue(detection['quality']['accepted'])
        self.assertEqual(detection['quality']['level'], 'green')

        partial = frame.copy()
        partial[:, :330] = 255
        partial_detection = calibration.detect_charuco(partial, params)
        self.assertIsNotNone(partial_detection)
        self.assertGreaterEqual(partial_detection['corner_count'], calibration.CHARUCO_MIN_CORNERS)
        self.assertLess(partial_detection['corner_count'], detection['corner_count'])

        blurred = cv2.GaussianBlur(frame, (9, 9), 4)
        blurred_detection = calibration.detect_charuco(blurred, params)
        if blurred_detection is not None:
            self.assertFalse(blurred_detection['quality']['accepted'])
            self.assertEqual(blurred_detection['quality']['level'], 'red')

        glare_gray = np.full((480, 640), 255, np.uint8)
        glare_quality = calibration.corner_quality(
            glare_gray, np.array([[200, 150], [250, 180], [220, 240]], np.float32)
        )
        self.assertFalse(glare_quality['accepted'])
        self.assertEqual(glare_quality['level'], 'red')
        self.assertIn('glare', glare_quality['message'].lower())


class CalibrationPipelineTests(unittest.TestCase):
    def test_geometry_agnostic_pipeline_with_outlier_rejection_and_rectification(self):
        params = calibration.DEFAULT_CHARUCO_PARAMS
        object_points = calibration.charuco_object_points(params)
        views = synthetic_views(object_points, count=10, seed=5, outlier_index=7)
        result = calibration.calibrate_stereo_views(
            views, (640, 480), target_type='charuco', board_params=params,
            max_skew_ms=50.0, max_iterations=8,
        )
        active = result['active']
        self.assertIn(107, active['outlier_view_indices'])
        self.assertNotIn(107, active['inlier_view_indices'])
        baseline_error = np.linalg.norm(active['t'] - T_TRUE)
        self.assertLess(baseline_error, 4.0)
        rotation_error = math.degrees(math.acos(float(np.clip(
            (np.trace(R_TRUE.T @ active['R']) - 1.0) / 2.0, -1.0, 1.0
        ))))
        self.assertLess(rotation_error, 2.0)
        self.assertLess(active['rms_error'], 1.5)
        self.assertGreater(active['inlier_ratio'], 0.8)
        self.assertGreaterEqual(active['iterations'], 2)
        self.assertEqual(active['robust_loss'], 'cauchy')
        self.assertEqual(active['target_type'], 'charuco')
        self.assertEqual(active['targetType'], 'charuco')
        self.assertEqual(active['image_size'], (640, 480))
        self.assertEqual(active['map_left'][0].shape, (480, 640))
        self.assertEqual(active['map_right'][1].shape, (480, 640))
        self.assertTrue(np.isfinite(active['map_left'][0]).all())
        self.assertIsNotNone(active['q'])
        self.assertEqual(len(active['per_view_rms']), len(active['inlier_view_indices']))
        description = calibration.describe_active_calibration(active)
        self.assertEqual(description['targetType'], 'charuco')
        for key in ('R', 't', 'baselineMm', 'eulerDeg', 'rmsError', 'inlierRatio'):
            self.assertIn(key, description['extrinsics'])
        self.assertEqual(set(description['extrinsics']['eulerDeg']), {'roll', 'pitch', 'yaw'})
        self.assertAlmostEqual(
            description['extrinsics']['baselineMm'], float(np.linalg.norm(active['t'])), places=2
        )

    def test_pose_diversity_and_max_skew_exclusion(self):
        params = calibration.DEFAULT_CHARUCO_PARAMS
        object_points = calibration.charuco_object_points(params)
        views = synthetic_views(object_points, count=9, seed=4, outlier_index=99)
        metas = [
            calibration.pose_metrics(view['left_object'], view['left_image'], (640, 480))
            for view in views
        ]
        diversity = calibration.diversity_summary(metas, 8)
        self.assertGreater(diversity['score'], 50.0)
        self.assertGreater(diversity['quadrants']['coverage'], 0.5)
        self.assertGreater(diversity['tilt']['coverage'], 0.5)
        self.assertGreater(diversity['distance']['coverage'], 0.0)
        self.assertTrue(any(meta['tiltDeg'] > 5.0 for meta in metas))

        skewed = [dict(view) for view in views]
        skewed[0]['skew_ms'] = 500.0
        result = calibration.calibrate_stereo_views(
            skewed, (640, 480), target_type='charuco', board_params=params,
            max_skew_ms=50.0, max_iterations=4,
        )
        self.assertIn(100, result['active']['skew_excluded_view_indices'])
        self.assertNotIn(100, result['active']['inlier_view_indices'])

    def test_legacy_checkerboard_build_uses_new_pipeline(self):
        columns, rows, square_mm = 9, 6, 18.0
        object_points = stereo_app.calibration_object_points(columns, rows, square_mm)
        views = synthetic_views(object_points, count=8, seed=5, outlier_index=99)
        captures = [
            (view['left_image'], view['right_image']) for view in views
        ]
        active = stereo_app.build_stereo_calibration(captures, (columns, rows, square_mm), (640, 480))
        self.assertEqual(active['target_type'], 'checkerboard')
        self.assertEqual(active['columns'], columns)
        self.assertEqual(active['rows'], rows)
        self.assertAlmostEqual(active['square_size_mm'], square_mm)
        self.assertIn('camera_left', active)
        self.assertIn('projection_left', active)
        self.assertIn('q', active)
        self.assertIsNotNone(active['q'])
        self.assertLess(np.linalg.norm(active['t'] - T_TRUE), 6.0)

    def test_describe_active_calibration_safe_defaults_for_old_configs(self):
        legacy = {
            'image_size': (640, 480),
            'baseline_mm': 77.7,
            'metric': True,
        }
        description = calibration.describe_active_calibration(legacy)
        self.assertEqual(description['targetType'], 'checkerboard')
        self.assertEqual(description['extrinsics']['R'], np.eye(3).tolist())
        self.assertEqual(description['extrinsics']['t'], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(description['extrinsics']['baselineMm'], 77.7)
        self.assertEqual(description['extrinsics']['rmsError'], 0.0)
        self.assertEqual(description['extrinsics']['inlierRatio'], 1.0)
        self.assertEqual(description['extrinsics']['eulerDeg'], {'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0})
        charuco = calibration.describe_active_calibration({'target_type': 'charuco', 'R': R_TRUE, 't': T_TRUE})
        self.assertEqual(charuco['targetType'], 'charuco')
        self.assertAlmostEqual(charuco['extrinsics']['baselineMm'], float(np.linalg.norm(T_TRUE)), places=2)


class CalibrationApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs = warped_target_pairs(8, seed=7)

    def setUp(self):
        self.client = stereo_app.app.test_client()
        self.client.delete('/api/stereo-calibration')

    def tearDown(self):
        self.client.delete('/api/stereo-calibration')

    def test_index_exposes_charuco_modal_overlays_diversity_and_outlier_controls(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        for token in (
            'ChArUco board (metric distance, phone-friendly)',
            'id="charucoSquaresAcross"', 'id="charucoSquaresDown"', 'id="charucoSquareSizeMm"',
            'id="charucoMarkerRatio"', 'id="charucoDictionary"', 'id="charucoBoardTarget"',
            'id="calibrationLeftQuality"', 'id="calibrationRightQuality"',
            'id="calibrationDiversityScore"', 'id="diversityQuadrants"', 'id="diversityTilts"',
            'id="diversityDistances"', 'id="inspectOutliers"', 'id="calibrationViewsPanel"',
            'id="calibrationMetrics"', 'id="showOnPhoneTarget"',
        ):
            self.assertIn(token, page)

    def test_charuco_detect_capture_calibrate_and_drop_flow(self):
        left_frame, right_frame = self.pairs[0]
        response = self.client.post(
            '/api/stereo-calibration/detect',
            data={
                'left': (jpeg_bytes(left_frame), 'left.jpg'),
                'right': (jpeg_bytes(right_frame), 'right.jpg'),
                'method': 'charuco',
                'squaresAcross': '7', 'squaresDown': '5', 'squareSizeMm': '12',
                'markerRatio': '0.72', 'dictionary': 'DICT_4X4_50',
            },
            content_type='multipart/form-data',
        )
        self.assertEqual(response.status_code, 200)
        detection = response.get_json()
        self.assertTrue(detection['ready'])
        self.assertGreaterEqual(detection['commonCorners'], calibration.CHARUCO_MIN_CORNERS)
        self.assertTrue(detection['left']['found'])
        self.assertTrue(detection['right']['found'])
        self.assertTrue(detection['left']['corners'])
        self.assertTrue(detection['left']['ids'])
        self.assertIn(detection['left']['quality']['level'], ('green', 'amber'))

        # Blurred capture must be rejected by the corner sharpness/glare check.
        blurred_left = cv2.GaussianBlur(left_frame, (9, 9), 4)
        response = self.client.post(
            '/api/stereo-calibration',
            data={
                'left': (jpeg_bytes(blurred_left), 'left.jpg'),
                'right': (jpeg_bytes(right_frame), 'right.jpg'),
                'method': 'charuco',
                'squaresAcross': '7', 'squaresDown': '5', 'squareSizeMm': '12',
                'markerRatio': '0.72', 'dictionary': 'DICT_4X4_50',
            },
            content_type='multipart/form-data',
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn('error', response.get_json())
        self.assertEqual(self.client.get('/api/stereo-calibration').get_json()['captures'], 0)

        status = None
        for left_frame, right_frame in self.pairs:
            response = self.client.post(
                '/api/stereo-calibration',
                data={
                    'left': (jpeg_bytes(left_frame), 'left.jpg'),
                    'right': (jpeg_bytes(right_frame), 'right.jpg'),
                    'method': 'charuco',
                    'squaresAcross': '7', 'squaresDown': '5', 'squareSizeMm': '12',
                    'markerRatio': '0.72', 'dictionary': 'DICT_4X4_50',
                    'maxSkewMs': '50',
                },
                content_type='multipart/form-data',
            )
            self.assertEqual(response.status_code, 200, response.get_json())
            status = response.get_json()
        self.assertTrue(status['calibrated'])
        self.assertEqual(status['captures'], 8)
        self.assertEqual(status['requiredCaptures'], 8)
        self.assertEqual(status['targetType'], 'charuco')
        self.assertEqual(status['method'], 'charuco')
        extrinsics = status['extrinsics']
        for key in ('R', 't', 'baselineMm', 'eulerDeg', 'rmsError', 'inlierRatio'):
            self.assertIn(key, extrinsics)
        self.assertGreater(len(extrinsics['R']), 0)
        self.assertLess(abs(extrinsics['baselineMm'] - float(np.linalg.norm(T_TRUE))), 10.0)
        self.assertGreater(status['diversity']['score'], 0)
        self.assertEqual(len(status['views']), 8)
        self.assertEqual(len(status['perViewRms']), len(status['inlierViewIndices']))
        self.assertIn('inlierRatio', status['views'][0])

        # Updated rectification maps feed the live disparity pipeline.
        left_frame, right_frame = self.pairs[0]
        response = self.client.post(
            '/api/disparity',
            data={'left': (jpeg_bytes(left_frame), 'left.jpg'), 'right': (jpeg_bytes(right_frame), 'right.jpg')},
            content_type='multipart/form-data',
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, 'image/jpeg')
        self.assertTrue(response.data.startswith(b'\xff\xd8'))

        view_id = status['views'][-1]['id']
        response = self.client.delete(f'/api/stereo-calibration/views/{view_id}')
        self.assertEqual(response.status_code, 200)
        dropped = response.get_json()
        self.assertEqual(dropped['dropped'], view_id)
        self.assertEqual(dropped['captures'], 7)
        self.assertTrue(dropped['recalculated'])
        self.assertTrue(dropped['calibrated'])
        self.assertEqual(len(dropped['views']), 7)

        response = self.client.post('/api/stereo-calibration/drop', json={'viewId': dropped['views'][0]['id']})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['captures'], 6)

        response = self.client.delete('/api/stereo-calibration')
        reset = response.get_json()
        self.assertFalse(reset['calibrated'])
        self.assertEqual(reset['captures'], 0)

    def test_checkerboard_capture_endpoint_remains_compatible(self):
        columns, rows, square_mm = 9, 6, 18.0
        square_px = 36
        board = np.full((480, 640), 255, np.uint8)
        board_top = (480 - (rows + 1) * square_px) // 2
        board_left = (640 - (columns + 1) * square_px) // 2
        for row in range(rows + 1):
            for column in range(columns + 1):
                if (row + column) % 2 == 0:
                    top = board_top + row * square_px
                    left = board_left + column * square_px
                    board[top:top + square_px, left:left + square_px] = 0
        frame = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
        response = self.client.post(
            '/api/stereo-calibration',
            data={
                'left': (jpeg_bytes(frame), 'left.jpg'),
                'right': (jpeg_bytes(frame), 'right.jpg'),
                'method': 'checkerboard',
                'columns': str(columns), 'rows': str(rows), 'squareSizeMm': str(square_mm),
            },
            content_type='multipart/form-data',
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        status = response.get_json()
        self.assertTrue(status['accepted'])
        self.assertEqual(status['captures'], 1)
        self.assertEqual(status['method'], 'checkerboard')
        self.assertEqual(status['targetType'], 'checkerboard')
        self.assertEqual(status['requiredCaptures'], 8)
        self.assertEqual(len(status['views']), 1)
        self.assertEqual(status['views'][0]['cornerCount'], columns * rows)

    def test_old_active_calibration_status_gets_safe_extrinsics_defaults(self):
        legacy = {
            'image_size': (640, 480),
            'map_left': (np.zeros((480, 640), np.float32), np.zeros((480, 640), np.float32)),
            'map_right': (np.zeros((480, 640), np.float32), np.zeros((480, 640), np.float32)),
            'camera_left': K_LEFT, 'distortion_left': DIST_LEFT.reshape(-1, 1),
            'camera_right': K_RIGHT, 'distortion_right': DIST_RIGHT.reshape(-1, 1),
            'rect_left': np.eye(3), 'projection_left': K_LEFT,
            'rect_right': np.eye(3), 'projection_right': K_RIGHT,
            'q': None, 'baseline_mm': 77.7, 'focal_length_px': 620.0,
            'square_size_mm': 18.0, 'columns': 9, 'rows': 6, 'metric': True,
        }
        with stereo_app.calibration_lock:
            stereo_app.reset_calibration_state_locked()
            stereo_app.calibration_state.update({
                'active': legacy, 'method': 'checkerboard',
                'board': (9, 6, 18.0),
            })
        response = self.client.get('/api/stereo-calibration')
        self.assertEqual(response.status_code, 200)
        status = response.get_json()
        self.assertTrue(status['calibrated'])
        self.assertEqual(status['targetType'], 'checkerboard')
        self.assertEqual(status['extrinsics']['R'], np.eye(3).tolist())
        self.assertEqual(status['extrinsics']['t'], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(status['extrinsics']['baselineMm'], 77.7)
        self.assertEqual(status['extrinsics']['rmsError'], 0.0)
        self.assertEqual(status['extrinsics']['inlierRatio'], 1.0)
        self.assertEqual(status['columns'], 9)
        self.assertEqual(status['rows'], 6)


if __name__ == '__main__':
    unittest.main()
