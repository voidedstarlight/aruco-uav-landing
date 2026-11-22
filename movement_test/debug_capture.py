"""Save full-resolution Basler images during armed sessions."""
from pathlib import Path
from threading import Event, Thread
from time import monotonic, time_ns
from uuid import uuid4

import cv2
from px4_msgs.msg import VehicleStatus
from pypylon import pylon
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from .vision import BaslerCamera


class DebugCapture(Node):
    def __init__(self):
        super().__init__("debug_capture")

        def param(name, default):
            return self.declare_parameter(name, default).value

        self.camera = BaslerCamera(param, param("camera_fps", 5.))
        self.root = Path(param("output_dir", str(Path.home() / "debug_frames"))).expanduser()
        self.session = None
        self.last_status = 0
        self.deadline = 0.
        self.stop = Event()
        self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status_v4",
                                 self.status_update, qos_profile_sensor_data)
        self.worker = Thread(target=self.run)
        self.worker.start()

    def status_update(self, msg):
        now = monotonic()
        age = (self.get_clock().now().nanoseconds / 1000 - msg.timestamp) / 1e6
        if not -0.05 <= age < 1.5 or (now < self.deadline and msg.timestamp <= self.last_status):
            return
        if msg.arming_state != VehicleStatus.ARMING_STATE_ARMED:
            self.session = None
        elif self.session is None or now >= self.deadline:
            self.session = self.root / f"{time_ns()}-{uuid4().hex[:8]}"
        self.last_status = msg.timestamp
        self.deadline = now + 1.5 - max(age, 0.)

    def active(self, session):
        return not self.stop.is_set() and self.session == session and monotonic() < self.deadline

    def run(self):
        while not self.stop.is_set():
            session = self.session
            if session is None or not self.active(session):
                self.stop.wait(.05)
                continue
            try:
                self.capture(session)
            except Exception as exc:
                self.get_logger().error(f"Image capture failed: {exc}")
                self.stop.wait(1.)

    def capture(self, session):
        session.mkdir(parents=True, exist_ok=True)
        cam = self.camera.configured_device()
        cam.Open()
        try:
            self.camera.configure_acquisition(cam)
            converter = pylon.ImageFormatConverter()
            converter.OutputPixelFormat = pylon.PixelType_BGR8packed
            if not self.active(session):
                return
            cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            self.get_logger().info(f"Recording to {session}")
            while self.active(session):
                grab = cam.RetrieveResult(350, pylon.TimeoutHandling_Return)
                if grab is None:
                    continue
                try:
                    stamp = time_ns()
                    if grab.GrabSucceeded() and self.active(session):
                        image = converter.Convert(grab).GetArray()
                        path = session / f"{stamp}.jpg"
                        if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                            raise OSError(f"Could not write {path}")
                finally:
                    grab.Release()
        finally:
            cam.Close()

    def destroy_node(self):
        self.stop.set()
        self.worker.join()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DebugCapture()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
