#!/usr/bin/env python3
"""
Phase 1b: WHERE to put the block for each demo, and which ones are already recorded.

    python3 demo_positions.py --new              make a new plan (40 train + 5 test positions), saved in demo_plan.json
    python3 demo_positions.py                    window with the plan (no ROS needed)
    python3 demo_positions.py --live             same, drawn on the LIVE overhead camera image, with the detected
                                                 block and the placement error (ROS env, camera + detector running)
    python3 demo_positions.py --list             print the plan as a table

The plan (demo_plan.json, next to this script):
  * The area (default: the calibrated area, 3 cm smaller on every side so the whole block lies inside) is cut
    into a grid of --rows x --cols cells. Every cell gets ONE train position, at a random place inside the cell
    (jittered grid): the positions cover the whole area evenly, and still are not on a fixed raster.
  * Block angle: the long side's direction in the robot base frame, 90 deg (= along base y, as in phase 1a)
    plus a random -45..+45 deg (--yaw-range).
  * Every second train position also asks for a CORRECTION demo (pick_block.py --perturb): the arm first goes
    to a slightly wrong pre-grasp, then the recording shows how it corrects. See pick_block.py.
  * 5 extra TEST positions (--test) lie between the train positions; record them into recordings_test/.
  * The order is shuffled, so neighbouring demos are far apart, and a half-finished plan already covers the area.
  * Fixed random seed (--seed): the same command makes the same plan.

Window (keys): n / p = next / previous position     d = normal demo done     c = correction demo done
               s = skip this position (unreachable)  u = undo marks of this position     h = hide/show the
               other open positions (less crowded)   q = save + quit
  Colours: GREEN = current target, BLUE = still to do, GREY = done, RED cross = skipped, ORANGE = test position.
  With --live: the detected block is drawn in WHITE; the top line shows the error to the current target.
  "PLACED OK" when the block is within 8 mm and 5 deg. Then start the recording.
"""
import argparse
import json
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

from homography_calib import (H, NADIR_XY, CAM_HEIGHT, BLOCK_TOP_H, CAL_AREA, IMAGE_SIZE,
                              pixel_to_base, image_angle_to_base_yaw, fold90)

PLAN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_plan.json")
BLOCK_L, BLOCK_W = 0.064, 0.032          # block size (m): 2x4 brick, long and short side
SCALE = 1.0                              # shapes are drawn on the full camera image, then ZOOMED to the area
WIN_W, WIN_H = 1000, 780                 # largest size of the zoomed picture (pixels)
PANEL_W = 900                            # minimum window width, for the text lines
OK_POS, OK_YAW = 0.008, 5.0              # "placed OK" limits (m, deg)
OVERHEAD_TOPIC = "/camera/camera/color/image_raw"
DET_TOPIC = "/detector/detections"
H_INV = np.linalg.inv(H)


# ---------------- geometry
def base_to_pixel(x, y, h=BLOCK_TOP_H):
    """inverse of pixel_to_base: base x, y (at height h above the table) -> camera pixel u, v"""
    xy = np.array([x, y])
    table = NADIR_XY + (xy - NADIR_XY) / (1.0 - h / CAM_HEIGHT)    # undo the parallax correction
    p = H_INV @ np.array([table[0], table[1], 1.0])
    return p[:2] / p[2]


def block_corners_px(x, y, yaw_deg):
    """4 corners (pixels) of a block lying at x, y with its long side at yaw_deg (base frame)"""
    a = math.radians(yaw_deg)
    ul = np.array([math.cos(a), math.sin(a)]) * BLOCK_L / 2
    us = np.array([-math.sin(a), math.cos(a)]) * BLOCK_W / 2
    c = np.array([x, y])
    return np.array([base_to_pixel(*(c + sl * ul + ss * us)) for sl, ss in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def yaw_diff(a, b):
    """difference of two LINE directions (deg), in -90..90 (a block turned by 180 deg is the same block)"""
    return (a - b + 90.0) % 180.0 - 90.0


# ---------------- plan
def make_plan(a):
    rng = np.random.default_rng(a.seed)
    (x0, x1), (y0, y1) = a.area
    dx, dy = (x1 - x0) / a.rows, (y1 - y0) / a.cols
    train = []
    for r in range(a.rows):
        for c in range(a.cols):
            # jitter: anywhere in the middle 70 % of the cell (keeps neighbours at least a few cm apart)
            x = x0 + (r + 0.5 + rng.uniform(-0.35, 0.35)) * dx
            y = y0 + (c + 0.5 + rng.uniform(-0.35, 0.35)) * dy
            train.append([x, y])
    test = []
    for _ in range(a.test):          # test positions: on cell corners (between train positions), inside the area
        r, c = rng.integers(1, a.rows), rng.integers(1, a.cols)
        test.append([x0 + r * dx, y0 + c * dy])
    order = rng.permutation(len(train))
    targets = []
    for k, i in enumerate(order):
        x, y = train[i]
        targets.append({"id": k + 1, "kind": "train", "x": round(float(x), 4), "y": round(float(y), 4),
                        "yaw": round(float(90.0 + rng.uniform(-a.yaw_range, a.yaw_range)), 1),
                        "want_correction": k % 2 == 0, "normal": False, "correction": False, "skipped": False})
    for k, (x, y) in enumerate(test):
        targets.append({"id": len(train) + k + 1, "kind": "test", "x": round(float(x), 4), "y": round(float(y), 4),
                        "yaw": round(float(90.0 + rng.uniform(-a.yaw_range, a.yaw_range)), 1),
                        "want_correction": False, "normal": False, "correction": False, "skipped": False})
    return {"created": time.strftime("%Y-%m-%d %H:%M"), "seed": a.seed, "area": a.area,
            "rows": a.rows, "cols": a.cols, "yaw_range": a.yaw_range, "current": 0, "targets": targets}


def load_plan():
    with open(PLAN_FILE) as f:
        return json.load(f)


def save_plan(plan):
    tmp = PLAN_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(plan, f, indent=1)
    os.replace(tmp, PLAN_FILE)                 # never a half-written file


def status(t):
    if t["skipped"]:
        return "skipped"
    need = [t["normal"]] + ([t["correction"]] if t["want_correction"] else [])
    return "done" if all(need) else "todo"


def print_list(plan):
    print("id  kind   x (m)   y (m)  yaw   normal  correction")
    for t in plan["targets"]:
        corr = ("done" if t["correction"] else "TODO") if t["want_correction"] else "-"
        print("%2d  %-5s  %.3f  %+.3f  %4.0f  %-6s  %-10s %s" % (
            t["id"], t["kind"], t["x"], t["y"], t["yaw"], "done" if t["normal"] else "TODO", corr,
            "SKIPPED" if t["skipped"] else ""))
    n = sum(status(t) == "done" for t in plan["targets"])
    print("\n%d of %d positions complete" % (n, len(plan["targets"])))


# ---------------- live camera + detector (optional)
class Live:
    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from std_msgs.msg import String
        from cv_bridge import CvBridge
        rclpy.init()
        self.rclpy = rclpy
        self.node = Node("demo_positions")
        self.bridge = CvBridge()
        self.img, self.det, self.lock = None, None, threading.Lock()
        self.node.create_subscription(Image, OVERHEAD_TOPIC, self.on_img, qos_profile_sensor_data)
        self.node.create_subscription(String, DET_TOPIC, self.on_det, 10)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    def on_img(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        with self.lock:
            self.img = img

    def on_det(self, msg):
        with self.lock:
            self.det = (time.time(), json.loads(msg.data))

    def latest(self):
        with self.lock:
            return self.img, self.det

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


def detected_block(det, color):
    """most confident block of this colour from the last detector message (only if under 1 s old)"""
    if det is None or time.time() - det[0] > 1.0:
        return None
    blocks = [b for b in det[1].get("blocks", []) if b["name"] == color]
    if not blocks:
        return None
    b = max(blocks, key=lambda b: b["conf"])
    x, y = pixel_to_base(b["u"], b["v"])
    yaw = math.degrees(fold90(image_angle_to_base_yaw(b["u"], b["v"], b["angle_img"])))
    return x, y, yaw


# ---------------- drawing
def px(p):
    return tuple(int(round(v * SCALE)) for v in p)


def draw(plan, live_img, block, show_all=True):
    w, h = IMAGE_SIZE
    if live_img is not None:
        canvas = cv2.resize(live_img, (w, h)) if live_img.shape[1] != w else live_img.copy()
        canvas = (canvas * 0.6).astype(np.uint8)                 # darker, so the drawings stand out
    else:
        canvas = np.full((h, w, 3), 235, np.uint8)
    # plan area and calibrated area
    for (xa, ya), col, name in ((plan["area"], (120, 120, 120), "plan area"), (CAL_AREA, (0, 150, 220), "calibrated")):
        (x0, x1), (y0, y1) = xa, ya
        poly = np.array([px(base_to_pixel(x, y, 0.0)) for x, y in ((x0, y0), (x0, y1), (x1, y1), (x1, y0))], np.int32)
        cv2.polylines(canvas, [poly], True, col, 1, cv2.LINE_AA)
        cv2.putText(canvas, name, tuple(poly[0] + [3, -4]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    # robot base direction (x = 0, y = 0 may be outside the image: draw an arrow towards it)
    cur = plan["targets"][plan["current"]]
    for i, t in enumerate(plan["targets"]):
        corners = np.array([px(c) for c in block_corners_px(t["x"], t["y"], t["yaw"])], np.int32)
        centre = px(base_to_pixel(t["x"], t["y"]))
        st = status(t)
        if i == plan["current"] or (not show_all and st != "done"):
            continue
        col = (170, 170, 170) if st == "done" else ((0, 140, 255) if t["kind"] == "test" else (200, 110, 40))
        cv2.polylines(canvas, [corners], True, col, 1, cv2.LINE_AA)
        cv2.putText(canvas, str(t["id"]), (centre[0] - 6, centre[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1,
                    cv2.LINE_AA)
        if st == "skipped":
            cv2.line(canvas, tuple(corners[0]), tuple(corners[2]), (0, 0, 220), 1)
            cv2.line(canvas, tuple(corners[1]), tuple(corners[3]), (0, 0, 220), 1)
    # current target on top, thick green, with its long-side line
    corners = np.array([px(c) for c in block_corners_px(cur["x"], cur["y"], cur["yaw"])], np.int32)
    cv2.polylines(canvas, [corners], True, (0, 210, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, str(cur["id"]), tuple(corners[0] + [4, -4]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 210, 0), 1,
                cv2.LINE_AA)
    # detected block (live)
    line2 = "live: no camera (start with --live)" if live_img is None else "live: no red block detected"
    ok = False
    if block is not None:
        bx, by, byaw = block
        bc = np.array([px(c) for c in block_corners_px(bx, by, byaw)], np.int32)
        cv2.polylines(canvas, [bc], True, (255, 255, 255), 1, cv2.LINE_AA)
        e_pos = math.hypot(bx - cur["x"], by - cur["y"])
        e_yaw = yaw_diff(byaw, cur["yaw"])
        ok = e_pos < OK_POS and abs(e_yaw) < OK_YAW
        line2 = "live: block is %.0f mm off (dx %+.0f dy %+.0f mm), angle %+.0f deg   %s" % (
            1000 * e_pos, 1000 * (bx - cur["x"]), 1000 * (by - cur["y"]), e_yaw,
            "PLACED OK -> record" if ok else "move the block onto the green rectangle")
    # zoom: cut out the part of the image around both areas (+ margin), scale it to the window width
    pts = []
    for (x0, x1), (y0, y1) in (plan["area"], CAL_AREA):
        pts += [base_to_pixel(x, y, 0.0) for x, y in ((x0, y0), (x0, y1), (x1, y1), (x1, y0))]
    pts = np.array(pts)
    u0, v0 = np.maximum(pts.min(axis=0) - 70, 0).astype(int)
    u1, v1 = np.minimum(pts.max(axis=0) + 70, [w, h]).astype(int)
    crop = canvas[v0:v1, u0:u1]
    zoom = min(WIN_W / crop.shape[1], WIN_H / crop.shape[0])
    canvas = cv2.resize(crop, (int(crop.shape[1] * zoom), int(crop.shape[0] * zoom)), interpolation=cv2.INTER_LINEAR)
    bg = canvas[0, 0].tolist()
    pad = max(PANEL_W - canvas.shape[1], 0)                      # keep room for the text lines
    canvas = cv2.copyMakeBorder(canvas, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=bg)
    w, h = canvas.shape[1], canvas.shape[0] + 44
    canvas = np.vstack([np.zeros((44, w, 3), np.uint8), canvas])
    # text panel
    done = sum(status(t) == "done" for t in plan["targets"])
    need = "normal %s" % ("DONE" if cur["normal"] else "TODO")
    if cur["want_correction"]:
        need += "   correction %s" % ("DONE" if cur["correction"] else "TODO")
    line1 = "target %d (%s)  x %.3f y %+.3f  angle %.0f deg  |  %s  |  %d/%d complete%s" % (
        cur["id"], cur["kind"], cur["x"], cur["y"], cur["yaw"], need, done, len(plan["targets"]),
        "   SKIPPED" if cur["skipped"] else "")
    cv2.rectangle(canvas, (0, 0), (w, 44), (30, 30, 30), -1)
    cv2.putText(canvas, line1, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0) if ok else (0, 200, 255), 1,
                cv2.LINE_AA)
    cv2.putText(canvas, "n/p next/prev  d normal done  c correction done  s skip  u undo  h hide/show others  q quit", (8, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60) if live_img is None else (220, 220, 220), 1, cv2.LINE_AA)
    return canvas


def next_open(plan, start, step=1):
    n = len(plan["targets"])
    for k in range(1, n + 1):
        i = (start + step * k) % n
        if status(plan["targets"][i]) == "todo":
            return i
    return (start + step) % n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", action="store_true", help="make a new plan (refuses to overwrite one with progress)")
    ap.add_argument("--force", action="store_true", help="with --new: overwrite a plan that has progress")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--live", action="store_true", help="draw on the live overhead image + detected block (ROS)")
    ap.add_argument("--color", default="red", help="block colour to look for with --live (default red)")
    ap.add_argument("--rows", type=int, default=5, help="grid rows along x (default 5)")
    ap.add_argument("--cols", type=int, default=8, help="grid columns along y (default 8) -> 5 x 8 = 40 positions")
    ap.add_argument("--test", type=int, default=5, help="number of test positions (default 5)")
    ap.add_argument("--yaw-range", type=float, default=45.0, help="block angle = 90 +- this (deg, default 45)")
    ap.add_argument("--margin", type=float, default=0.03, help="plan area = calibrated area minus this (m)")
    ap.add_argument("--area", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"), default=None,
                    help="own plan area in base_link (m), e.g. --area 0.20 0.55 -0.30 0.25 (may leave the "
                         "calibrated area: pick_block.py allows it, positions there are less exact)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    if a.new:
        if os.path.exists(PLAN_FILE) and not a.force:
            old = load_plan()
            if any(t["normal"] or t["correction"] for t in old["targets"]):
                print("%s already has recorded demos. Use --new --force to replace it." % PLAN_FILE)
                return
        if a.area is None:
            (x0, x1), (y0, y1) = CAL_AREA
            a.area = [x0 + a.margin, x1 - a.margin, y0 + a.margin, y1 - a.margin]
        a.area = [[a.area[0], a.area[1]], [a.area[2], a.area[3]]]
        plan = make_plan(a)
        save_plan(plan)
        print("new plan: %d train + %d test positions in x %.2f..%.2f, y %.2f..%.2f -> %s" % (
            a.rows * a.cols, a.test, a.area[0][0], a.area[0][1], a.area[1][0], a.area[1][1], PLAN_FILE))
        print_list(plan)
        return
    if not os.path.exists(PLAN_FILE):
        print("no plan yet: run  python3 demo_positions.py --new")
        return
    plan = load_plan()
    if a.list:
        print_list(plan)
        return

    live = Live() if a.live else None
    show_all = True
    cv2.namedWindow("demo positions", cv2.WINDOW_NORMAL)
    try:
        while True:
            img, det = live.latest() if live else (None, None)
            block = detected_block(det, a.color) if live else None
            cv2.imshow("demo positions", draw(plan, img, block, show_all))
            k = cv2.waitKey(60) & 0xFF
            cur = plan["targets"][plan["current"]]
            if k == ord("q"):
                break
            elif k == ord("h"):
                show_all = not show_all
                continue
            elif k == ord("n"):
                plan["current"] = next_open(plan, plan["current"], 1)
            elif k == ord("p"):
                plan["current"] = (plan["current"] - 1) % len(plan["targets"])
            elif k == ord("d"):
                cur["normal"] = True
            elif k == ord("c"):
                if cur["want_correction"] or cur["kind"] == "train":
                    cur["correction"] = True
                    cur["want_correction"] = True
            elif k == ord("s"):
                cur["skipped"] = True
                plan["current"] = next_open(plan, plan["current"], 1)
            elif k == ord("u"):
                cur["normal"] = cur["correction"] = cur["skipped"] = False
            else:
                continue
            save_plan(plan)                           # every change is saved at once
    except KeyboardInterrupt:
        pass
    finally:
        save_plan(plan)
        cv2.destroyAllWindows()
        if live:
            live.close()
    print_list(plan)


if __name__ == "__main__":
    main()
