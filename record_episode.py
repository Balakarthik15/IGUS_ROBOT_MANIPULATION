#!/usr/bin/env python3
"""
Step 2: record ONE demonstration episode at 10 Hz.

    terminal 1:  python3 record_episode.py --goal red
                 -> press Enter to START recording
    terminal 2:  python3 pick_block.py --color red --step direct      (robot does the pick)
    terminal 1:  -> press Enter to STOP when the pick is finished
                 -> answer: keep this episode? y/n

Every 0.1 s one snapshot is stored:
    overhead image, wrist image, 6 joint angles, last gripper command, goal colour
Output: recordings/episode_000/ (next free number); --root recordings_corr  writes into another folder
        (phase 1b: recordings = normal demos, recordings_corr = correction demos, recordings_test = test)
    overhead/000000.jpg ...  640x360
    wrist/000000.jpg ...     640x360
    data.csv                 index, t, joint1..joint6, gripper, goal, ages of the 3 sources (ms)
    meta.json                goal, date, number of snapshots, rates, camera settings

The ACTION is not stored separately: action(t) = joints and gripper of snapshot t+1.
That is computed later when converting to the LeRobot format.

Needs in the same folder: record_check.py (wrist camera code and settings).
Needs running: RealSense node (1280x720), robot driver, and goto_block.py with /gripper_cmd.
"""
import argparse
import csv
import json
import os
import shutil
import threading
import time

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float32
from cv_bridge import CvBridge

from record_check import WristCamera, WRIST_DEVICE, WRIST_SETTINGS, OVERHEAD_TOPIC, RATE_HZ, SAVE_SIZE

GOALS = ["red", "green", "yellow", "white", "lightblue"]
ROOT = "recordings"


def next_episode_dir(root=ROOT):
    os.makedirs(root, exist_ok=True)
    i = 0
    while os.path.exists(os.path.join(root, "episode_%03d" % i)):
        i += 1
    return os.path.join(root, "episode_%03d" % i)


class EpisodeRecorder(Node):
    def __init__(self, out_dir, goal, gripper_start, wrist):
        super().__init__("record_episode")
        self.out, self.goal, self.wrist = out_dir, goal, wrist
        self.bridge = CvBridge()
        self.overhead, self.overhead_t = None, 0.0
        self.joints, self.joints_t, self.joint_names = None, 0.0, []
        self.gripper = gripper_start                     # last gripper command: 1.0 closed, 0.0 open
        self.create_subscription(Image, OVERHEAD_TOPIC, self.on_overhead, qos_profile_sensor_data)
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        self.create_subscription(Float32, "/gripper_cmd", self.on_gripper, 10)
        self.recording = False
        self.rows, self.t0 = [], None
        self.create_timer(1.0 / RATE_HZ, self.tick)

    # ---- incoming data: only store the newest
    def on_overhead(self, msg):
        self.overhead, self.overhead_t = msg, time.time()

    def on_joints(self, msg):
        pos = dict(zip(msg.name, msg.position))
        self.joint_names = sorted(n for n in msg.name if n.startswith("joint"))
        self.joints, self.joints_t = [pos[n] for n in self.joint_names], time.time()

    def on_gripper(self, msg):
        self.gripper = float(msg.data)
        self.get_logger().info("gripper command: %s" % ("CLOSE" if self.gripper > 0.5 else "OPEN"))

    def ready(self):
        return self.overhead is not None and self.joints is not None and self.wrist.latest()[0] is not None

    def start(self):
        os.makedirs(os.path.join(self.out, "overhead"))
        os.makedirs(os.path.join(self.out, "wrist"))
        self.rows, self.t0 = [], None
        self.wrist.count, self.wrist.t_start = 0, time.time()
        self.recording = True

    # ---- one snapshot every 0.1 s
    def tick(self):
        if not self.recording:
            return
        wrist, wrist_t = self.wrist.latest()
        now = time.time()
        if self.t0 is None:
            self.t0 = now
        i = len(self.rows)
        over = self.bridge.imgmsg_to_cv2(self.overhead, desired_encoding="bgr8")
        cv2.imwrite(os.path.join(self.out, "overhead", "%06d.jpg" % i), cv2.resize(over, SAVE_SIZE))
        cv2.imwrite(os.path.join(self.out, "wrist", "%06d.jpg" % i), cv2.resize(wrist, SAVE_SIZE))
        self.rows.append([i, round(now - self.t0, 3)] + [round(j, 5) for j in self.joints] +
                         [self.gripper, self.goal,
                          round((now - self.overhead_t) * 1000), round((now - wrist_t) * 1000),
                          round((now - self.joints_t) * 1000)])
        if i % 50 == 0:
            self.get_logger().info("recording ... %d snapshots (%.0f s)" % (i, now - self.t0))

    # ---- after stop
    def save(self):
        self.recording = False
        header = (["index", "t"] + self.joint_names +
                  ["gripper", "goal", "age_overhead_ms", "age_wrist_ms", "age_joints_ms"])
        with open(os.path.join(self.out, "data.csv"), "w", newline="") as f:
            csv.writer(f).writerows([header] + self.rows)
        n = len(self.rows)
        dur = self.rows[-1][1] if n else 0.0
        wrist_fps = self.wrist.count / max(time.time() - self.wrist.t_start, 1e-6)
        meta = {"goal": self.goal, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "snapshots": n,
                "duration_s": dur, "rate_hz": round((n - 1) / dur, 2) if n > 1 else 0,
                "wrist_fps": round(wrist_fps, 1), "joint_names": self.joint_names,
                "image_size": list(SAVE_SIZE), "wrist_device": WRIST_DEVICE, "wrist_settings": WRIST_SETTINGS,
                "gripper_values": "1.0 = close command, 0.0 = open command (last command sent)"}
        with open(os.path.join(self.out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        return n, dur, wrist_fps

    def report(self, n, dur, wrist_fps):
        print("\n---- episode summary ----")
        print("goal           : %s" % self.goal)
        print("snapshots      : %d in %.1f s  ->  %.1f Hz" % (n, dur, (n - 1) / dur if n > 1 else 0))
        if n < 2:
            return False
        dt = [b[1] - a[1] for a, b in zip(self.rows, self.rows[1:])]
        print("max gap        : %.3f s" % max(dt))
        problems = []
        for k, name in [(-3, "overhead"), (-2, "wrist"), (-1, "joints")]:
            ages = [r[k] for r in self.rows]
            late = sum(a > 100 for a in ages)
            print("age %-9s  : mean %4.0f ms, max %4.0f ms, %d snapshots older than 100 ms" % (
                name, sum(ages) / n, max(ages), late))
            if late > 0.05 * n:
                problems.append("%s often late" % name)
        grip = [r[2 + len(self.joint_names)] for r in self.rows]
        changes = sum(1 for a, b in zip(grip, grip[1:]) if a != b)
        print("gripper        : %d changes (a pick normally has 2: open, close)" % changes)
        print("wrist camera   : %.1f fps" % wrist_fps)
        if wrist_fps < 15:
            problems.append("wrist fps low (hub port?)")
        if max(dt) > 0.2:
            problems.append("gaps over 0.2 s")
        print("saved to       : %s" % self.out)
        if problems:
            print("WARNINGS       : " + ", ".join(problems))
        return not problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", required=True, choices=GOALS, help="target colour of this episode")
    ap.add_argument("--root", default=ROOT, help="folder for the episodes (default %(default)s)")
    ap.add_argument("--gripper-start", type=float, default=1.0,
                    help="gripper state at the start: 1.0 closed (after go_home, default), 0.0 open")
    a = ap.parse_args()

    out = next_episode_dir(a.root)
    wrist = WristCamera(WRIST_DEVICE)
    rclpy.init()
    node = EpisodeRecorder(out, a.goal, a.gripper_start, wrist)

    # Enter key is read in a separate thread, so ROS keeps running meanwhile
    pressed = threading.Event()

    def wait_enter(text):
        pressed.clear()

        def f():
            input(text)
            pressed.set()
        threading.Thread(target=f, daemon=True).start()

    try:
        while rclpy.ok() and not node.ready():                 # 1) wait for all 3 sources
            node.get_logger().info("waiting for overhead / joints / wrist ...", throttle_duration_sec=2.0)
            rclpy.spin_once(node, timeout_sec=0.05)
        wait_enter("\nAll sources OK. Goal = %s. Put the blocks, arm at home.\n"
                   ">> press Enter to START recording " % a.goal)
        while rclpy.ok() and not pressed.is_set():
            rclpy.spin_once(node, timeout_sec=0.05)
        node.start()                                            # 2) record until Enter again
        wait_enter(">> RECORDING. Run the pick in the other terminal. Press Enter to STOP ")
        while rclpy.ok() and not pressed.is_set():
            rclpy.spin_once(node, timeout_sec=0.01)
    except KeyboardInterrupt:
        print("\nstopped with Ctrl-C")

    if node.recording:                                          # 3) save, report, keep or delete
        n, dur, fps = node.save()
        node.report(n, dur, fps)
        ans = input("\nkeep this episode? [y/n] ").strip().lower()
        if ans != "y":
            shutil.rmtree(out)
            print("deleted %s" % out)
        else:
            print("kept %s" % out)
    wrist.close()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
