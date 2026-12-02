#!/usr/bin/env python3
"""
Overview of all recorded episodes on one page (runs in any venv with opencv + numpy, no ROS, no LeRobot).

    python3 dataset_overview.py                      all recordings/episode_*
    python3 dataset_overview.py --out overview.jpg

For each episode one row:
    [overhead at the start]  [wrist when the gripper closes]  [wrist 2 s later (block lifted?)]
    label: episode, goal, duration, gripper changes, warnings
Check on the picture:
    - start layouts differ from episode to episode, target block in different places and angles
    - in the "gripper closes" image the block between the fingers has the GOAL colour
    - in the "lifted" image the block is still in the gripper
Prints a table + goal balance + timing warnings.
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

W, H = 320, 180


def tile(path, text, color=(0, 0, 0)):
    img = cv2.imread(path) if path else None
    img = cv2.resize(img, (W, H)) if img is not None else np.full((H, W, 3), 200, np.uint8)
    bar = np.full((20, W, 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="recordings/overview.jpg")
    a = ap.parse_args()
    eps = sorted(e for e in glob.glob("recordings/episode_*") if os.path.exists(os.path.join(e, "data.csv")))
    if not eps:
        print("no episodes in recordings/")
        return
    rows_img, goals = [], {}
    print("%-12s %-10s %6s %7s %8s %9s  %s" % ("episode", "goal", "snaps", "dur s", "gripper", "close t", "notes"))
    for ep in eps:
        with open(os.path.join(ep, "data.csv")) as f:
            rows = list(csv.DictReader(f))
        meta = json.load(open(os.path.join(ep, "meta.json")))
        goal = meta.get("goal", "?")
        goals[goal] = goals.get(goal, 0) + 1
        t = np.array([float(r["t"]) for r in rows])
        g = np.array([float(r["gripper"]) for r in rows])
        idx = [int(r["index"]) for r in rows]
        changes = [i for i in range(1, len(g)) if g[i] != g[i - 1]]
        closes = [i for i in changes if g[i] > 0.5]
        notes = []
        if len(changes) != 2:
            notes.append("gripper changes %d (expected 2)" % len(changes))
        for k in ["age_wrist_ms", "age_overhead_ms"]:
            late = sum(float(r[k]) > 100 for r in rows)
            if late > 0.05 * len(rows):
                notes.append("%s late %d%%" % (k.split("_")[1], 100 * late // len(rows)))
        if meta.get("wrist_fps", 30) < 15:
            notes.append("wrist fps %.0f" % meta["wrist_fps"])
        c = closes[0] if closes else None
        later = None
        if c is not None:
            later = min(range(c, len(t)), key=lambda i: abs(t[i] - (t[c] + 4.0)))   # ~4 s after close: lifted
        print("%-12s %-10s %6d %7.1f %8d %9s  %s" % (os.path.basename(ep), goal, len(rows), t[-1], len(changes),
              "%.1f" % t[c] if c is not None else "-", ", ".join(notes) or "ok"))
        col = (0, 0, 200) if notes else (0, 0, 0)
        row = [tile(os.path.join(ep, "overhead", "%06d.jpg" % idx[0]),
                    "%s  goal %s  start" % (os.path.basename(ep), goal), col),
               tile(os.path.join(ep, "wrist", "%06d.jpg" % idx[c]) if c is not None else None,
                    "wrist: gripper CLOSE command (t=%.1f)" % t[c] if c is not None else "no close command", col),
               tile(os.path.join(ep, "wrist", "%06d.jpg" % idx[later]) if later is not None else None,
                    "wrist: ~4 s later (lifted?)", col)]
        rows_img.append(np.hstack(row))
    # two episodes per line, so the page is not too long
    if len(rows_img) % 2:
        rows_img.append(np.full_like(rows_img[0], 255))
    sep = np.full((rows_img[0].shape[0], 12, 3), 255, np.uint8)
    page = np.vstack([np.hstack([rows_img[i], sep, rows_img[i + 1]]) for i in range(0, len(rows_img), 2)])
    cv2.imwrite(a.out, page, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("\ngoals: " + ", ".join("%s %d" % kv for kv in sorted(goals.items())))
    print("overview image: %s" % a.out)


if __name__ == "__main__":
    main()
