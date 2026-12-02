#!/usr/bin/env python3
"""
Step 1 check: record overhead image + wrist image + joint angles at 10 Hz for a few seconds.
The robot does NOT move. Used to check that all three arrive together and on time.

    python3 record_check.py                 10 s, saves to recordings/check_<time>/
    python3 record_check.py --seconds 5

Needs running: RealSense node (1280x720), robot driver (/joint_states). Wrist camera plugged in.
Output folder:
    overhead/000000.jpg ...   640x360
    wrist/000000.jpg ...      640x360
    data.csv                  one row per snapshot: time, joint angles, age of each source (ms)
"""
import argparse
import csv
import os
import subprocess
import threading
import time

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from cv_bridge import CvBridge

# ---- wrist camera: fill in YOUR values -------------------------------------------------------
WRIST_DEVICE = "/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0"
WRIST_SETTINGS = {                       # fixed values (tune once, then never change during the dataset)
    "brightness": 0,
    "white_balance_automatic": 0,
    "white_balance_temperature": 5500,   # image too blue -> try 5500; too yellow -> lower
    "auto_exposure": 1,                  # 1 = manual
    "exposure_time_absolute": 130,       # 0.1 ms units: 157 = 15.7 ms (what auto chose); darker/brighter -> change
    "gain": 0,                           # if still dark at exposure ~300, raise this instead
    "exposure_dynamic_framerate": 0,
    "backlight_compensation": 0,
}
OVERHEAD_TOPIC = "/camera/camera/color/image_raw"
RATE_HZ = 10.0
SAVE_SIZE = (640, 360)                   # width, height of saved images (both cameras are 16:9)


class WristCamera:
    """Reads the wrist camera in its own thread and always keeps only the newest frame."""

    def __init__(self, device):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError("cannot open wrist camera %s" % device)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        # opening the camera can reset controls, so apply our fixed settings now
        args = ["v4l2-ctl", "-d", device]
        for k, v in WRIST_SETTINGS.items():
            args += ["-c", "%s=%s" % (k, v)]
        subprocess.run(args, check=False)
        for _ in range(30):                 # warm-up frames (the first ones come slowly)
            self.cap.read()
        self.frame, self.stamp = None, 0.0
        self.count, self.t_start = 0, time.time() 
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.count += 1
                    self.frame, self.stamp = f, time.time()

    def latest(self):
        with self.lock:
            return self.frame, self.stamp

    def close(self):
        self.running = False
        time.sleep(0.1)
        self.cap.release()


class Recorder(Node):
    def __init__(self, out_dir, seconds, wrist):
        super().__init__("record_check")
        self.out, self.seconds, self.wrist = out_dir, seconds, wrist
        os.makedirs(os.path.join(out_dir, "overhead"))
        os.makedirs(os.path.join(out_dir, "wrist"))
        self.bridge = CvBridge()
        self.overhead, self.overhead_t = None, 0.0     # newest overhead image + arrival time
        self.joints, self.joints_t = None, 0.0         # newest joint angles + arrival time
        self.create_subscription(Image, OVERHEAD_TOPIC, self.on_overhead, qos_profile_sensor_data)
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        self.rows, self.t0, self.done = [], None, False
        self.create_timer(1.0 / RATE_HZ, self.tick)

    def on_overhead(self, msg):
        self.overhead, self.overhead_t = msg, time.time()

    def on_joints(self, msg):
        names = [n for n in msg.name if n.startswith("joint")]
        pos = dict(zip(msg.name, msg.position))
        self.joint_names = sorted(names)
        self.joints, self.joints_t = [pos[n] for n in self.joint_names], time.time()

    def tick(self):
        wrist, wrist_t = self.wrist.latest()
        if self.overhead is None or self.joints is None or wrist is None:
            self.get_logger().info("waiting for data: overhead %s, joints %s, wrist %s" % (
                self.overhead is not None, self.joints is not None, wrist is not None),
                throttle_duration_sec=1.0)
            return
        now = time.time()
        if self.t0 is None:
            self.t0 = now
        i = len(self.rows)
        over = self.bridge.imgmsg_to_cv2(self.overhead, desired_encoding="bgr8")
        cv2.imwrite(os.path.join(self.out, "overhead", "%06d.jpg" % i), cv2.resize(over, SAVE_SIZE))
        cv2.imwrite(os.path.join(self.out, "wrist", "%06d.jpg" % i), cv2.resize(wrist, SAVE_SIZE))
        self.rows.append([i, round(now - self.t0, 3)] + [round(j, 5) for j in self.joints] +
                         [round((now - self.overhead_t) * 1000), round((now - wrist_t) * 1000),
                          round((now - self.joints_t) * 1000)])
        if now - self.t0 >= self.seconds:
            self.done = True

    def save_and_report(self):
        header = ["index", "t"] + self.joint_names + ["age_overhead_ms", "age_wrist_ms", "age_joints_ms"]
        with open(os.path.join(self.out, "data.csv"), "w", newline="") as f:
            csv.writer(f).writerows([header] + self.rows)
        n = len(self.rows)
        if n < 2:
            print("too few snapshots")
            return
        dt = [b[1] - a[1] for a, b in zip(self.rows, self.rows[1:])]
        print("\nsnapshots      : %d in %.1f s  ->  %.1f Hz (target %.0f)" % (n, self.rows[-1][1], (n - 1) / self.rows[-1][1], RATE_HZ))
        print("gap between    : max %.3f s" % max(dt))
        for k, name in [(-3, "overhead"), (-2, "wrist"), (-1, "joints")]:
            ages = [r[k] for r in self.rows]
            print("age %-9s  : mean %4.0f ms, max %4.0f ms" % (name, sum(ages) / n, max(ages)))
        w = self.wrist
        print("wrist camera   : %.1f fps received by the reading thread" % (w.count / (time.time() - w.t_start)))
        print("saved to       : %s" % self.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    out = os.path.join("recordings", time.strftime("check_%Y%m%d_%H%M%S"))
    wrist = WristCamera(WRIST_DEVICE)
    rclpy.init()
    node = Recorder(out, a.seconds, wrist)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    node.save_and_report()
    wrist.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
