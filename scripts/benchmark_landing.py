#!/usr/bin/env python3
"""Time live ArUco and NLMS with a ROS timer and an in-memory command sink.

From a sourced workspace, use the ROS Python interpreter with pypylon visible:
    python3 scripts/benchmark_landing.py --rates 5 8 10 12 14 16 18 20 --seconds 30

Each JSON line describes one independent camera run. No PX4 topics are created.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np
from pypylon import pylon
import rclpy
from rclpy.node import Node
import yaml

from aruco_uav_landing.landing import pad_relative_position
from aruco_uav_landing.model import LandingModel
from aruco_uav_landing.vision import PadCamera


@dataclass
class Frame:
    index: int
    stamp: float
    xyz: object


def stats(values):
    if not values:
        return None
    ms = np.asarray(values) * 1000
    return dict(zip(("median", "p95", "p99", "max"),
                    np.round(np.percentile(ms, [50, 95, 99, 100]), 3).tolist()))


def measure(node, params, fps, seconds):
    period = 1 / fps
    pose = PadCamera(params.get, fps, node.get_logger())
    model = LandingModel(np.reshape(params["initial_weights"], (4, 17)), period, params["nlms_mu"],
                         mu_max=params.get("nlms_mu_max"),
                         prediction_steps=params.get("prediction_steps", 0),
                         command_regularization=params.get("xy_command_regularization", 0.05),
                         approach_time_s=params.get("xy_approach_time_s", 1.5))
    mount = np.reshape(params["camera_to_body"], (3, 3))
    lever = np.asarray(params["camera_offset_body_m"])
    zero_v = np.zeros(2)
    level_q = np.array([1., 0., 0., 0.])
    stop, lock = Event(), Lock()
    camera_times, loop_times = defaultdict(list), defaultdict(list)
    camera_counts, counts = Counter(), Counter()
    errors = []
    latest = None
    last_index = 0
    last_stamp = last_update = None
    accept_after = 0.
    faulted = False
    start = end = math.inf
    metadata = {}

    def acquire():
        nonlocal latest, start, end
        cam = pose.configured_device()
        try:
            cam.Open()
            pose.configure_acquisition(cam)
            metadata.update(serial=cam.GetDeviceInfo().GetSerialNumber(), width=cam.Width.Value,
                            height=cam.Height.Value, exposure_us=cam.ExposureTime.Value,
                            pixel_format=cam.PixelFormat.Value, gain_auto=cam.GainAuto.Value)
            converter = pylon.ImageFormatConverter()
            converter.OutputPixelFormat = pylon.PixelType_BGR8packed
            cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            start = monotonic() + max(2., 6 * period)
            end = start + seconds
            index = 0
            previous = None
            while not stop.is_set():
                grab = cam.RetrieveResult(max(250, math.ceil(2500 / fps)), pylon.TimeoutHandling_Return)
                receive = monotonic()
                scoring = start <= receive < end
                if grab is None:
                    camera_counts["timeouts"] += int(scoring)
                    with lock:
                        latest = None
                    continue
                try:
                    index += 1
                    xyz = None
                    if grab.GrabSucceeded():
                        image = converter.Convert(grab).GetArray()
                        converted = monotonic()
                        xyz = pose.locate(image)
                        finished = monotonic()
                        if scoring:
                            camera_times["convert"].append(converted - receive)
                            camera_times["pose"].append(finished - converted)
                            camera_times["conversion_plus_pose"].append(finished - receive)
                    if scoring:
                        camera_counts["frames"] += 1
                        camera_counts["invalid_pose"] += int(xyz is None)
                        camera_counts["pylon_skips"] += grab.GetNumberOfSkippedImages()
                        if previous is not None:
                            camera_times["delivery_interval"].append(receive - previous)
                    previous = receive
                    with lock:
                        latest = Frame(index, receive - pose.exposure / 2e6, xyz)
                finally:
                    grab.Release()
        except Exception as exc:
            errors.append(str(exc))
        finally:
            if cam.IsOpen():
                cam.Close()

    def discard_command(xy, down):
        pass

    def tick():
        nonlocal last_index, last_stamp, last_update, accept_after, faulted
        now = monotonic()
        scoring = start <= now < end
        with lock:
            frame = latest
        if (faulted or frame is None or frame.xyz is None or frame.stamp < accept_after
                or now - frame.stamp > 1.5 * period):
            counts["hold_ticks"] += int(scoring)
            if last_stamp is not None:
                accept_after = now
                model.reset()
                last_stamp = None
            return
        if frame.index == last_index:
            return
        if scoring and last_index:
            counts["unconsumed_frames"] += frame.index - last_index - 1
        last_index = frame.index
        reset_gap = last_stamp is not None and not 0.5 * period <= frame.stamp - last_stamp <= 1.5 * period
        last_stamp = frame.stamp
        if scoring:
            counts["interval_resets"] += int(reset_gap)
        # Time the full adapted path separately from warmup and first command.
        full = model.pending is not None and not reset_gap
        try:
            position = pad_relative_position(frame.xyz, mount, lever, level_q)
            begin = monotonic()
            model.step(frame.stamp, position, zero_v, discard_command)
            done = monotonic()
        except (ValueError, np.linalg.LinAlgError) as exc:
            counts["faults"] += int(scoring)
            if scoring:
                metadata["last_fault"] = str(exc)
            faulted = True
            model.reset()
            return
        if scoring and full:
            counts["updates"] += 1
            loop_times["lms"].append(done - begin)
            loop_times["age_at_update"].append(done - frame.stamp)
            if last_update is not None:
                loop_times["update_interval"].append(done - last_update)
        if full:
            last_update = done

    timer = node.create_timer(min(.05, period / 4), tick)
    worker = Thread(target=acquire, daemon=True)
    worker.start()
    deadline = monotonic() + seconds + 20
    try:
        while worker.is_alive() and monotonic() < min(end, deadline):
            rclpy.spin_once(node, timeout_sec=.05)
    finally:
        stop.set()
        worker.join()
        node.destroy_timer(timer)
    if errors or not math.isfinite(end):
        raise RuntimeError(errors or "Camera did not start")
    timings = {k: stats(v) for k, v in (camera_times | loop_times).items()}
    rate = counts["updates"] / seconds
    clean = not any([camera_counts["invalid_pose"], camera_counts["timeouts"],
                     camera_counts["pylon_skips"], counts["unconsumed_frames"],
                     counts["hold_ticks"], counts["interval_resets"], counts["faults"]])
    enough = counts["updates"] >= 10 and rate >= fps * .98
    cpu_budget = False
    if enough:
        cpu_budget = timings["conversion_plus_pose"]["p99"] + timings["lms"]["p99"] <= 800 / fps
    # Immediately before the next pose becomes available, the previous
    # exposure midpoint is one delivery interval + next-frame processing
    # + half an exposure old. Bound this age for arbitrary polling phase.
    margin_ms = None
    if timings.get("delivery_interval") and timings.get("conversion_plus_pose"):
        margin_ms = (1500 / fps - timings["delivery_interval"]["max"]
                     - timings["conversion_plus_pose"]["max"] - pose.exposure / 2000)
    return dict(freshness_margin_ms=None if margin_ms is None else round(margin_ms, 3),
                requested_hz=fps, seconds=seconds, full_update_hz=round(rate, 3),
                passed=bool(clean and enough and cpu_budget and margin_ms is not None and margin_ms > 0), camera=dict(camera_counts),
                loop=dict(counts), timings_ms=timings, settings=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", type=float, nargs="+")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config")
    args = parser.parse_args()
    params = {}
    for name in ("landing", "lms"):
        params.update(yaml.safe_load((args.config / f"{name}.yaml").read_text())["/**"]["ros__parameters"])
    rates = args.rates or [params["camera_fps"]]
    if not all(math.isfinite(x) and x > 0 for x in [*rates, args.seconds]):
        parser.error("Duration and rates must be finite and positive")
    rclpy.init()
    node = Node("lms_bench", enable_rosout=False)
    try:
        for rate in rates:
            result = measure(node, params, rate, args.seconds)
            print(json.dumps(result), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
