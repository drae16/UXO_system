#!/usr/bin/env python3

import time
import math
import os
import threading
import datetime
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from sensor_msgs.msg import Image, CompressedImage
from geometry_msgs.msg import Vector3Stamped
from tf2_ros import Buffer, TransformListener
from nav_search.action import DetectTarget
from ultralytics import YOLO
from ament_index_python.packages import get_package_share_directory
import cv2 as cv
import cameratransform as ct
import numpy as np
import subprocess


def euler_from_quaternion(x, y, z, w):
        """
        Convert a quaternion into euler angles (roll, pitch, yaw)
        roll is rotation around x in radians (counterclockwise)
        pitch is rotation around y in radians (counterclockwise)
        yaw is rotation around z in radians (counterclockwise)
        """
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = math.atan2(t0, t1)

        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = math.asin(t2)

        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = math.atan2(t3, t4)
        return roll_x, pitch_y, yaw_z # in radians


SFM_START = "sfm_start"
SFM_STOP = "sfm_stop"


class YoloDetectNode(Node):
    def __init__(self):
        super().__init__("yolo_node")


        #Chenge on dog
        model_path = os.path.join(
        get_package_share_directory("nav_search"),
        "models",
        "pipe_2048_11_14.onnx"
        )
        self.model = YOLO(model_path)

        #REMOVE ON DOG
        self.date_time = datetime.datetime.now()
        #self.save_path = f"/home/drl/Data/3D_const_images/{self.date_time}"
        self.img_num = 0
        #REMOVE ON DOG


        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Capture at full sensor resolution, held for the whole run.
        # Keep the aspect ratio ~4:3 to match the calibration (IMAGE_SIZE). Verify against
        # the actual resolution printed in set_cameras — the driver silently substitutes
        # a mode it supports if the request isn't available.

        self.eo_cam = None
        self.ir_cam = None

        self.EO_DEVICE = "/dev/arm_cam"

        self.BURST_SIZE = 5
        self.DETECT_ATTEMPTS = 1
        self.SHARP_SCALE = 0.5
        self.FOCUS = 535.0
        self.FOCUS_SETTLE = 0.5
        self.EXPOSURE = None      # None = auto; else exposure_absolute in 100 us units (50 = 5 ms)

        # exposure bracketing + Mertens fusion; auto exposure is restored after each capture
        self.USE_HDR = True
        self.CAPTURE_SETTLE = 1.0            # s; wait before every capture so arm/body vibration decays after motion
        # (exposure_absolute in 100 us units, gain 0-100). Brightness above 16 ms comes from gain,
        # not longer exposure, so the bright frames don't pick up vibration blur.
        self.HDR_BRACKETS = [(10, 0), (40, 0), (90, 0)]
        self.HDR_BURST = 2                   # frames per bracket; sharpest is kept
        self.EXPOSURE_SETTLE_FRAMES = 2      # frames discarded after an exposure change
        self.EXPOSURE_MODE_SETTLE = 0.3      # s; wait after switching to manual before writing exposure
        self.HDR_MAX_SHIFT = 20              # px; larger alignment shifts are treated as errors
        self.merge_mertens = cv.createMergeMertens()
        self.align_mtb = cv.createAlignMTB()

        self.DET_SCALE = 1.0
        self.DET_JPEG_QUALITY = 100

        self.CAPTURE_WIDTH = 4656          # full 16 MP sensor
        self.CAPTURE_HEIGHT = 3496
        self.IMAGE_SIZE = (2048,1536)      # output size: center crop (zoom) or downscaled full frame
        self.zoom = False                  # set per goal; only "move_zoom" uses the crop
        self._t_capture_start = time.time()

        self.CAPTURE_WIDTH_2 = 640
        self.CAPTURE_HEIGHT_2 = 512
        self.IMAGE_SIZE_2 = (640,512)

        self.initialize = False


        self.img_pub = self.create_publisher(CompressedImage, "sfm_img", 10)

        self.location_pub = self.create_publisher(Vector3Stamped,"target_location", 10)

        self.ir_pub = self.create_publisher(CompressedImage, "ir_img", 10)

        self.det_pub = self.create_publisher(CompressedImage, "/detection_img", 10)

        self.server = ActionServer(
            self,
            DetectTarget,
            "detect_target",
            self.execute_cb,
        )

        self.FOCAL_LENGTH_2048 = 1626.56   # calibrated focal length (px) at the full-FOV 2048 mode
        self.FOCAL_LENGTH_ZOOM = self.FOCAL_LENGTH_2048   # center crop; rescaled to the capture width in set_cameras
        self.FOCAL_LENGTH = self.FOCAL_LENGTH_2048        # active value, set per goal by _set_zoom
        self.lens = ct.BrownLensDistortion(0.0510, -0.386, 0.0)
        self.POS_X = 0 # x location of camera in meters (relative frame of reference for image info)
        self.POS_Y = 0
        self.ELEVATION = None # Camera elevation in meters
        self.TILT = 90 # Tilt angle in degrees, 0 is facing ground, 90 is parallel to ground, 180 is facing upward
        self.HEADING = 0
        self.ROLL = 0
        self.objheight = 0

        #remove from dog
        #os.mkdir(self.save_path)



    def set_cameras(self):
        # frame-timing controls are rejected while streaming; set them before opening
        self.set_exposure()
        self._v4l2_set_any("focus_automatic_continuous=0", "focus_auto=0")
        self._v4l2_set(f"focus_absolute={int(self.FOCUS)}")

        self.eo_cam = cv.VideoCapture(self.EO_DEVICE, cv.CAP_V4L2)
        self.ir_cam = cv.VideoCapture("/dev/boson", cv.CAP_V4L2)

        self.eo_cam.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
        self.eo_cam.set(cv.CAP_PROP_FRAME_WIDTH,  self.CAPTURE_WIDTH)
        self.eo_cam.set(cv.CAP_PROP_FRAME_HEIGHT, self.CAPTURE_HEIGHT)
        self.eo_cam.set(cv.CAP_PROP_BUFFERSIZE, 1)

        self.ir_cam.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
        self.ir_cam.set(cv.CAP_PROP_FRAME_WIDTH,  self.CAPTURE_WIDTH_2)
        self.ir_cam.set(cv.CAP_PROP_FRAME_HEIGHT, self.CAPTURE_HEIGHT_2)
        self.ir_cam.set(cv.CAP_PROP_BUFFERSIZE, 1)

        if not self.eo_cam.isOpened():
            self.get_logger().error('Failed to set cameras')
            return

        actual_w = self.eo_cam.get(cv.CAP_PROP_FRAME_WIDTH)
        actual_h = self.eo_cam.get(cv.CAP_PROP_FRAME_HEIGHT)
        actual_w_ir = self.ir_cam.get(cv.CAP_PROP_FRAME_WIDTH)
        actual_h_ir = self.ir_cam.get(cv.CAP_PROP_FRAME_HEIGHT)
        self.get_logger().info(f"Capture resolution: {actual_w} x {actual_h}")
        # cropping keeps pixel scale, so the crop's focal length is the full-resolution one
        self.FOCAL_LENGTH_ZOOM = self.FOCAL_LENGTH_2048 * actual_w / 2048.0
        self.get_logger().info(f"Focal length: full frame {self.FOCAL_LENGTH_2048:.1f} px, "
                               f"zoom crop {self.FOCAL_LENGTH_ZOOM:.1f} px")
        self.get_logger().info(f"Capture resolution: {actual_w_ir} x {actual_h_ir}")

        self.set_focus_man()
        self.get_logger().info(f"EO fps: {self.eo_cam.get(cv.CAP_PROP_FPS)}")
        self.initialize = True

    def _v4l2_set(self, *ctrls):
        for c in ctrls:
            r = subprocess.run(["v4l2-ctl", "-d", self.EO_DEVICE, "-c", c],
                               capture_output=True, text=True)
            if r.returncode != 0:
                self.get_logger().warn(f"v4l2-ctl {c} failed: {r.stderr.strip()}")

    def _v4l2_set_any(self, *candidates):
        # control names differ between kernel versions; set the first one that exists
        for c in candidates:
            r = subprocess.run(["v4l2-ctl", "-d", self.EO_DEVICE, "-c", c],
                               capture_output=True, text=True)
            if r.returncode == 0:
                return True
        self.get_logger().warn(f"v4l2-ctl failed for all of: {', '.join(candidates)}")
        return False

    def set_focus_man(self):
        # Manual focus via v4l2 after the stream is open; toggling auto makes the firmware
        # drop its own focus loop. Startup nudge so the lens actually moves.
        try:
            self.eo_cam.read()                             # prime the stream
        except cv.error:
            pass
        self._v4l2_set_any("focus_automatic_continuous=1", "focus_auto=1")
        self._v4l2_set_any("focus_automatic_continuous=0", "focus_auto=0")
        self._v4l2_set(f"focus_absolute={int(self.FOCUS) - 20}")   # nudge off target
        time.sleep(0.3)
        self._v4l2_set(f"focus_absolute={int(self.FOCUS)}")        # land on target
        time.sleep(self.FOCUS_SETTLE)                               # let the lens finish travelling
        self.get_logger().info(f"focus readback: {self._v4l2_get_any('focus_absolute')}")

    def set_exposure(self):
        # stop the camera from dropping frame rate to lengthen exposure in low light
        self._v4l2_set_any("exposure_dynamic_framerate=0", "exposure_auto_priority=0")
        if self.EXPOSURE is not None:
            self._v4l2_set_any("auto_exposure=1", "exposure_auto=1")
            self._v4l2_set_any(f"exposure_time_absolute={self.EXPOSURE}",
                               f"exposure_absolute={self.EXPOSURE}")

    def camera_reset(self):
        self.eo_cam.release()
        self.ir_cam.release()
        self.set_cameras()

    def _set_zoom(self, zoom):
        self.zoom = zoom
        self.FOCAL_LENGTH = self.FOCAL_LENGTH_ZOOM if zoom else self.FOCAL_LENGTH_2048

    def _crop(self, frame):
        # zoom: center crop to IMAGE_SIZE. otherwise: full field of view
        # (trimmed to exactly 4:3) downscaled to IMAGE_SIZE, same as the old 2048 mode.
        if frame is None:
            return None
        h, w = frame.shape[:2]
        cw, ch = self.IMAGE_SIZE
        if self.zoom:
            if w < cw or h < ch:
                self.get_logger().warn(f"frame {w}x{h} smaller than crop {cw}x{ch}; not cropping")
                return frame
            x0, y0 = (w - cw) // 2, (h - ch) // 2
            return frame[y0:y0 + ch, x0:x0 + cw].copy()
        th = round(w * ch / cw)
        if th <= h:
            y0 = (h - th) // 2
            frame = frame[y0:y0 + th]
        else:
            tw = round(h * cw / ch)
            x0 = (w - tw) // 2
            frame = frame[:, x0:x0 + tw]
        if frame.shape[1] == cw:
            return frame.copy()
        return cv.resize(frame, (cw, ch), interpolation=cv.INTER_AREA)

    def read_fresh_frame(self):
        # Drain frames queued in the V4L2 buffers (captured while the arm was moving).
        # Queued frames return immediately; a grab that blocks means the queue is empty.
        fps = self.eo_cam.get(cv.CAP_PROP_FPS)
        period = 1.0 / fps if fps > 0 else 0.1
        try:
            for _ in range(10):
                t0 = time.time()
                if not self.eo_cam.grab():
                    return False, None
                if time.time() - t0 > 0.5 * period:
                    break
            ret, frame = self.eo_cam.read()
            return ret, (self._crop(frame) if ret else None)
        except cv.error as e:
            self.get_logger().warning(f"camera read failed: {e}")
            return False, None

    def _drain(self):
        # Same queue drain as read_fresh_frame, but grab-only (no decode) since the frame is discarded.
        fps = self.eo_cam.get(cv.CAP_PROP_FPS)
        period = 1.0 / fps if fps > 0 else 0.1
        try:
            for _ in range(10):
                t0 = time.time()
                if not self.eo_cam.grab():
                    return False
                if time.time() - t0 > 0.5 * period:
                    return True
            return True
        except cv.error as e:
            self.get_logger().warning(f"camera grab failed: {e}")
            return False

    def sharpness(self, frame):
        # Laplacian variance; only meaningful relative to other frames of the same scene
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        gray = cv.resize(gray, None, fx=self.SHARP_SCALE, fy=self.SHARP_SCALE,
                         interpolation=cv.INTER_AREA)
        return cv.Laplacian(gray, cv.CV_64F).var()

    def capture_ranked(self):
        # One fresh frame plus BURST_SIZE-1 consecutive frames, returned sharpest first.
        ret, frame = self.read_fresh_frame()
        if not ret or frame is None:
            self.camera_reset()
            ret, frame = self.read_fresh_frame()
        if not ret or frame is None:
            return []

        frames = [frame]
        for _ in range(self.BURST_SIZE - 1):
            try:
                ret, frame = self.eo_cam.read()
            except cv.error:
                ret = False
            if ret and frame is not None:
                frames.append(self._crop(frame))

        ranked = sorted(((self.sharpness(f), f) for f in frames), key=lambda x: x[0], reverse=True)
        self.get_logger().info("burst sharpness: " + ", ".join(f"{s:.0f}" for s, _ in ranked))
        return [f for _, f in ranked]


    # Inputs:
    #   pos - an array [x,y] of the center of the object, in pixels. [0,0] is at top left of image.
    #       x and y are # of pixels right and down, respectively
    #   pitch, roll, yaw - pitch, roll, yaw of the camera in degrees
    #   knownParamType - the known parameter of the object
            # Acceptable inputs: "Z", "D"
    #   knownParamValue - The value of the known parameter, in meters
    # Outputs: [x,y,z] of the object (ndarray)
    #   (0,0,0) is the point directly underneath the camera (i.e. z=0 is ground)
    # Note: HEADING for camera should be compass heading (world frame), clockwise is positive, 0 degrees faces north
    #   Then, x and y from the output tell you how far east and north the object is from the camera, respectively

    def _v4l2_get_any(self, *names):
        for n in names:
            r = subprocess.run(["v4l2-ctl", "-d", self.EO_DEVICE, "-C", n],
                               capture_output=True, text=True)
            if r.returncode == 0 and ":" in r.stdout:
                tail = r.stdout.split(":", 1)[1].strip()
                if tail.lstrip("-").isdigit():
                    return int(tail)
        return None

    def _set_manual_mode(self):
        # Switch to manual once per capture. This camera ignores an exposure value
        # written immediately after the mode change, so wait before writing one.
        self._v4l2_set_any("exposure_auto=1", "auto_exposure=1")
        time.sleep(self.EXPOSURE_MODE_SETTLE)

    def _set_manual_exposure(self, value, gain=0):
        self._v4l2_set_any(f"exposure_absolute={value}", f"exposure_time_absolute={value}")
        self._v4l2_set(f"gain={gain}")
        return self._v4l2_get_any("exposure_absolute", "exposure_time_absolute")

    def _set_auto_exposure(self):
        self._v4l2_set_any("exposure_auto=3", "auto_exposure=3")

    def _burst(self, n):
        frames = []
        for _ in range(n):
            try:
                ret, frame = self.eo_cam.read()
            except cv.error:
                ret = False
            if ret and frame is not None:
                frames.append(self._crop(frame))
        return frames

    def capture_hdr(self):
        # One sharpest frame per bracketed exposure, aligned and fused.
        # Returns [fused, mid-exposure frame]; the mid frame is the detection fallback.
        brackets = []
        readback = []
        t_start = time.time()
        try:
            self._set_manual_mode()
            for exp, gain in self.HDR_BRACKETS:
                readback.append(self._set_manual_exposure(exp, gain))
                if not self._drain():                     # drop frames taken at the old exposure
                    return []
                for _ in range(self.EXPOSURE_SETTLE_FRAMES):
                    try:
                        self.eo_cam.grab()
                    except cv.error:
                        pass
                frames = self._burst(self.HDR_BURST)
                if not frames:
                    return []
                scores = [self.sharpness(f) for f in frames]
                brackets.append(frames[int(np.argmax(scores))])
        finally:
            self._v4l2_set("gain=0")
            self._set_auto_exposure()

        t_brackets = time.time()
        ref = cv.cvtColor(brackets[len(brackets) // 2], cv.COLOR_BGR2GRAY)
        shifts = []
        for i, b in enumerate(brackets):
            shift = self.align_mtb.calculateShift(ref, cv.cvtColor(b, cv.COLOR_BGR2GRAY))
            shifts.append(tuple(shift))
            if max(abs(shift[0]), abs(shift[1])) <= self.HDR_MAX_SHIFT:   # reject spurious shifts on low-texture scenes
                brackets[i] = self.align_mtb.shiftMat(b, shift)

        fused = self.merge_mertens.process(brackets)
        fused = np.clip(fused * 255.0, 0, 255).astype(np.uint8)
        t_fused = time.time()

        self.get_logger().info(
            "hdr sharpness: " + ", ".join(f"{self.sharpness(b):.0f}" for b in brackets)
            + f" -> fused {self.sharpness(fused):.0f} | shifts px: {shifts}"
            + f" | exposure readback: {readback}")
        self.get_logger().info(f"timing: brackets {t_brackets - t_start:.2f} s, "
                               f"align+fuse {t_fused - t_brackets:.2f} s")
        return [fused, brackets[len(brackets) // 2]]

    def capture(self):
        if self._v4l2_get_any("focus_absolute") != int(self.FOCUS):
            self.get_logger().warn("focus drifted; re-locking")
            self.set_focus_man()
        time.sleep(self.CAPTURE_SETTLE)
        self._t_capture_start = time.time()
        if self.USE_HDR:
            frames = self.capture_hdr()
            if frames:
                return frames
            self.get_logger().warn("hdr capture failed, falling back to single exposure")
        return self.capture_ranked()

    def get_ir_image(self):
        try:
            ret, frame = self.ir_cam.read()
        except cv.error:
            return None

        if ret:
            return frame

    def spatial_transformation(self, points, knownParamType, knownParamValue):
        # points: either a single [u, v] or a list of [u, v] points
        cam = ct.Camera(ct.RectilinearProjection(focallength_px=self.FOCAL_LENGTH,
                                                 image=self.IMAGE_SIZE),
                        lens=self.lens,
                        orientation=ct.SpatialOrientation(pos_x_m=self.POS_X,
                                               pos_y_m=self.POS_Y,
                                               elevation_m=self.ELEVATION,
                                               tilt_deg=self.TILT,
                                               roll_deg=self.ROLL,
                                               heading_deg=self.HEADING))

        pts = np.array(points)

        if knownParamType == "Z":
            objectPos = cam.spaceFromImage(pts, Z=knownParamValue)
        elif knownParamType == "D":
            objectPos = cam.spaceFromImage(pts, D=knownParamValue)
        else:
            objectPos = np.full(pts.shape[:-1] + (3,), -999.0)

        return objectPos

    def _best_box(self, boxes, min_conf):
        best, best_conf = None, 0.0
        if boxes is None:
            return best, best_conf
        for b in boxes:
            conf = float(b.conf[0])
            if conf > min_conf and conf > best_conf:
                best, best_conf = b, conf
        return best, best_conf

    def _detect(self, frames, min_conf):
        # Try the sharpest frames in order until one yields a detection.
        for img in frames[:self.DETECT_ATTEMPTS]:
            t0 = time.time()
            results = self.model.predict(img, conf=min_conf, imgsz=(1536, 2048), iou=0.20, show=False)[0]
            self.get_logger().info(f"timing: detection {time.time() - t0:.2f} s "
                                   f"(capture started {t0 - self._t_capture_start:.2f} s earlier)")
            self._publish_detection(results)
            best, best_conf = self._best_box(results.boxes, min_conf)
            if best is not None:
                return best, best_conf
        return None, 0.0

    def _publish_detection(self, results):
        annotated = results.plot()
        if self.DET_SCALE != 1.0:
            annotated = cv.resize(annotated, None, fx=self.DET_SCALE, fy=self.DET_SCALE,
                                  interpolation=cv.INTER_AREA)
        ok, buf = cv.imencode(".jpg", annotated, [cv.IMWRITE_JPEG_QUALITY, self.DET_JPEG_QUALITY])
        if not ok:
            self.get_logger().warn("detection_img: JPEG encode failed")
            return
        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "vx300s/camera_link"
        msg.format = "jpeg"
        msg.data = buf.tobytes()
        self.det_pub.publish(msg)

    # ---- Dispatch on goal.mode: "move" | "move_zoom" | "cal" | "img" ----
    def execute_cb(self, goal_handle):
        if not self.initialize:
            self.set_cameras()
        mode = goal_handle.request.mode
        self.get_logger().info(f"execute_cb mode='{mode}'")

        if mode == "move":
            return self._do_move(goal_handle, zoom=False)
        elif mode == "move_zoom":
            return self._do_move(goal_handle, zoom=True)
        elif mode == "cal":
            return self._do_cal(goal_handle)
        elif mode == "img":
            return self._do_img(goal_handle)
        elif mode == "start":
            return self._do_start(goal_handle)
        elif mode == "stop":
            return self._do_stop(goal_handle)
        else:
            self.get_logger().error(f"unknown mode '{mode}'")
            result = self._blank_result()
            goal_handle.abort()
            return result

    # Union result with every field zeroed; each mode fills what it needs.
    def _blank_result(self):
        result = DetectTarget.Result()
        result.found = False
        result.x_base = 0.0
        result.y_base = 0.0
        result.confidence = 0.0
        result.coverage = 0.0
        result.near_x1 = 0.0
        result.near_y1 = 0.0
        result.near_x2 = 0.0
        result.near_y2 = 0.0
        result.box_px = 0.0
        result.focal_px = 0.0
        result.ray_x = 0.0
        result.ray_y = 0.0
        result.ray_z = 0.0
        return result

    # ---- move: metric detection + nearest corners (arm base frame) ----
    def _do_move(self, goal_handle, zoom=False):
        self._set_zoom(zoom)
        min_conf = goal_handle.request.min_confidence
        feedback = DetectTarget.Feedback()
        feedback.progress = 0.0
        goal_handle.publish_feedback(feedback)

        result = self._blank_result()

        frames = self.capture()
        if not frames:
            self.get_logger().info(f"failure")
            goal_handle.abort()
            return result

        self.get_logger().info(f"image received")

        try:
            tf = self.tf_buffer.lookup_transform(
                "base_footprint", "vx300s/camera_link", rclpy.time.Time())
            q = tf.transform.rotation
            position = tf.transform.translation
            qx, qy, qz, qw = q.x, q.y, q.z, q.w

            roll, tilt, heading = euler_from_quaternion(qx, qy, qz, qw)
            self.ROLL = -roll * 180/math.pi
            self.TILT = 90 - (tilt *180/math.pi)
            self.HEADING= heading *-180/math.pi
            self.ELEVATION = position.z
            self.POS_X = -position.y
            self.POS_Y = position.x

        except Exception as e:
            self.get_logger().warn(f"TF lookup failed: {e}")
            goal_handle.succeed()
            return result


        #dog
        best, best_conf = self._detect(frames, min_conf)

        if best is None:
            goal_handle.succeed()
            return result


        x_min, y_min, x_max, y_max = best.xyxy[0].tolist()
        u = (x_min + x_max) / 2.0
        v = (y_min + y_max) / 2.0

        all_points_px = [
            [u, v],           # center
            [x_min, y_max],   # bottom-left
            [x_max, y_max],   # bottom-right
            [x_min, y_min],   # top-left
            [x_max, y_min],   # top-right
        ]

        all_positions = self.spatial_transformation(all_points_px, "Z", 0)

        x_base, y_base, z_base = all_positions[0]
        result.found = True
        result.x_base = float(y_base)
        result.y_base = float(-1 * x_base)

        msg = Vector3Stamped()
        msg.header._stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_footprint"
        msg.vector.x = float(y_base)
        msg.vector.y = float(-1 * x_base)
        msg.vector.z = v

        self.location_pub.publish(msg)


        dist = math.sqrt(result.x_base**2 + result.y_base**2)
        self.get_logger().info(f"Coordinates found distance= {dist}")
        result.confidence = best_conf
        # angular box size for the arm node's range prior: longer side over the active focal length
        result.box_px = float(max(x_max - x_min, y_max - y_min))
        result.focal_px = float(self.FOCAL_LENGTH)

        # Pixel ray of the box centre: the point 1 m from the camera along it, minus the camera
        # position, converted from the cameratransform frame back to base_footprint (the inverse
        # of POS_X = -y, POS_Y = x). Valid for targets above the horizon, where the Z = 0
        # ground point above does not exist.
        p1 = self.spatial_transformation([[u, v]], "D", 1.0)[0]
        d = np.array([p1[0] - self.POS_X, p1[1] - self.POS_Y, p1[2] - self.ELEVATION])
        n = float(np.linalg.norm(d))
        if np.all(np.isfinite(d)) and n > 1e-6:
            result.ray_x = float(d[1] / n)
            result.ray_y = float(-d[0] / n)
            result.ray_z = float(d[2] / n)
            # consistency check: the ground point should lie on the same ray
            g = np.array([x_base - self.POS_X, y_base - self.POS_Y, z_base - self.ELEVATION])
            if np.all(np.isfinite(g)) and np.linalg.norm(g) > 1e-6:
                ang = math.degrees(math.acos(float(np.clip(np.dot(d / n, g / np.linalg.norm(g)), -1.0, 1.0))))
                self.get_logger().info(f"ray vs ground-point direction: {ang:.3f} deg")
        else:
            self.get_logger().warn("ray direction not finite; arm node falls back to the ground point")

        corner_candidates = []
        for (cx_base, cy_base, cz_base) in all_positions[1:]:
            out_x = float(cy_base)
            out_y = float(-1 * cx_base)
            c_dist = math.sqrt(out_x**2 + out_y**2)
            corner_candidates.append((c_dist, out_x, out_y))

        corner_candidates.sort(key=lambda c: c[0])

        result.near_x1 = corner_candidates[0][1]
        result.near_y1 = corner_candidates[0][2]
        result.near_x2 = corner_candidates[1][1]
        result.near_y2 = corner_candidates[1][2]

        feedback.progress = 100.0
        goal_handle.publish_feedback(feedback)
        goal_handle.succeed()
        return result

    # ---- cal: pixel center + frame coverage ----
    def _do_cal(self, goal_handle):
        self._set_zoom(False)
        min_conf = goal_handle.request.min_confidence
        feedback = DetectTarget.Feedback()
        feedback.progress = 0.0
        goal_handle.publish_feedback(feedback)

        result = self._blank_result()

        frames = self.capture()
        if not frames:
            self.get_logger().info(f"failure")
            goal_handle.abort()
            return result

        self.get_logger().info(f"image received")

        ##Change in dog
        best, best_conf = self._detect(frames, min_conf)

        if best is None:
            goal_handle.succeed()
            return result

        x_min, y_min, x_max, y_max = best.xyxy[0].tolist()
        w_px, h_px = self.IMAGE_SIZE
        coverage = ((x_max - x_min) * (y_max - y_min)) / (w_px * h_px)
        print("PIxel Coverage:",(x_max - x_min) ,(y_max - y_min))
        u = (x_min + x_max) / 2.0
        v = (y_min + y_max) / 2.0

        result.found = True
        result.x_base = float(u)          # pixel u (see .action note)
        result.y_base = float(v)          # pixel v
        result.confidence = best_conf
        result.coverage = float(coverage)

        self.get_logger().info(f"target in frame, center at u= {u}, v = {v}")
        self.get_logger().info(f"Target consuming {coverage} of frame")

        feedback.progress = 100.0
        goal_handle.publish_feedback(feedback)
        goal_handle.succeed()
        return result

    # ---- img: grab the sharpest frame of a burst, PNG-compress, publish on sfm_img ----
    def _do_img(self, goal_handle):
        self._set_zoom(False)
        feedback = DetectTarget.Feedback()
        feedback.progress = 0.0
        goal_handle.publish_feedback(feedback)

        result = self._blank_result()

        frames = self.capture()
        img = frames[0] if frames else None
        ir_img = self.get_ir_image()

        if img is None:
            self.get_logger().info("No Image collected")
            goal_handle.abort()
            return result

        seq = self.img_num  # index for THIS frame; advanced only on success

        #Change in dog
        #cv.imwrite(f"{self.save_path}/img{seq}.png", img)


        ok, buf = cv.imencode(".png", img)

        try:
            ir_ok, buf_ir = cv.imencode(".png",ir_img)

            if ir_ok:
                msg_ir = CompressedImage()
                msg_ir.header.stamp = self.get_clock().now().to_msg()
                msg_ir.header.frame_id = str(seq)
                msg_ir.format = "png"
                msg_ir.data = buf_ir.tobytes()
                self.ir_pub.publish(msg_ir)

        except:
            self.get_logger().info('No IR image available')

        if not ok:
            self.get_logger().error("img: PNG encode failed")
            goal_handle.abort()
            return result

        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = str(seq)
        msg.format = "png"
        msg.data = buf.tobytes()
        self.img_pub.publish(msg)


        self.img_num += 1
        result.found = True
        self.get_logger().info(f"img: published seq={seq}, {len(msg.data)} bytes on sfm_img")

        feedback.progress = 100.0
        goal_handle.publish_feedback(feedback)
        goal_handle.succeed()
        return result

    # ---- start: reset the per-target counter, signal a new collection ----
    def _do_start(self, goal_handle):
        self.img_num = 0
        self._publish_control(SFM_START)
        result = self._blank_result()
        result.found = True
        self.get_logger().info("start: published sfm_start on sfm_img")
        goal_handle.succeed()
        return result

    # ---- stop: signal end of collection so the GCS reconstructs ----
    def _do_stop(self, goal_handle):
        self._publish_control(SFM_STOP)
        result = self._blank_result()
        result.found = True
        self.get_logger().info("stop: published sfm_stop on sfm_img")
        goal_handle.succeed()
        return result

    # blank control frame; the GCS branches on frame_id before touching data.
    def _publish_control(self, frame_id):
        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.format = "png"
        self.img_pub.publish(msg)

    def destroy_node(self):
        self.running = False
        if self.eo_cam != None:
            self.eo_cam.release()
        if self.ir_cam != None:
            self.ir_cam.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = YoloDetectNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()