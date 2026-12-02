#!/usr/bin/env python3
"""
Step 3: look at one recorded episode.

    python3 view_episode.py recordings/episode_000
    python3 view_episode.py recordings/episode_000 --every 1.0     (a pair every 1 s instead of 2 s)

Writes into the episode folder:
    contact_sheet.jpg   overhead | wrist image pairs every --every seconds, with time and gripper state
    joints.png          6 joint angles (deg) + gripper over time, idle parts shaded
Prints: moving time, idle time at start and end, gripper change times.
"""
import argparse
import csv
import json
import math
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")                    # draw into a file, no window needed
import matplotlib.pyplot as plt

MOVE_THRESHOLD = 0.001                   # rad per snapshot (0.1 s): above this a joint counts as moving


def load(ep):
    with open(os.path.join(ep, "data.csv")) as f:
        rows = list(csv.DictReader(f))
    meta = {}
    if os.path.exists(os.path.join(ep, "meta.json")):
        with open(os.path.join(ep, "meta.json")) as f:
            meta = json.load(f)
    jnames = [k for k in rows[0] if k.startswith("joint")]
    t = np.array([float(r["t"]) for r in rows])
    q = np.array([[float(r[j]) for j in jnames] for r in rows])        # rad, shape (N, 6)
    g = np.array([float(r["gripper"]) for r in rows])
    idx = [int(r["index"]) for r in rows]
    return rows, meta, jnames, t, q, g, idx


def moving_mask(q, g):
    """True where the robot moves (any joint changes more than the threshold) or the gripper changes."""
    dq = np.zeros(len(q))
    dq[1:] = np.abs(np.diff(q, axis=0)).max(axis=1)
    dg = np.zeros(len(g))
    dg[1:] = np.abs(np.diff(g))
    return (dq > MOVE_THRESHOLD) | (dg > 0)


def contact_sheet(ep, t, g, idx, every, out):
    picks, next_t = [], 0.0
    for i, ti in enumerate(t):
        if ti >= next_t:
            picks.append(i)
            next_t = ti + every
    if picks[-1] != len(t) - 1:
        picks.append(len(t) - 1)                       # always show the last frame
    tiles = []
    for i in picks:
        o = cv2.imread(os.path.join(ep, "overhead", "%06d.jpg" % idx[i]))
        w = cv2.imread(os.path.join(ep, "wrist", "%06d.jpg" % idx[i]))
        if o is None or w is None:
            continue
        pair = np.hstack([cv2.resize(o, (320, 180)), cv2.resize(w, (320, 180))])
        label = "t=%5.1fs  #%d  gripper %s" % (t[i], idx[i], "CLOSED" if g[i] > 0.5 else "OPEN")
        bar = np.full((24, 640, 3), 255, np.uint8)
        cv2.putText(bar, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(np.vstack([bar, pair]))
    cols = 3
    blank = np.full_like(tiles[0], 255)
    while len(tiles) % cols:
        tiles.append(blank)
    rows = [np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return len(picks)


def joint_plot(t, q, g, jnames, moving, goal, out):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for k, n in enumerate(jnames):
        ax1.plot(t, np.degrees(q[:, k]), label=n)
    ax1.set_ylabel("joint angle (deg)")
    ax1.legend(ncol=6, fontsize=8, loc="upper center")
    ax1.grid(alpha=0.3)
    ax2.step(t, g, where="post", color="k")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["open", "close"])
    ax2.set_ylabel("gripper cmd")
    ax2.set_xlabel("time (s)")
    ax2.grid(alpha=0.3)
    for ax in (ax1, ax2):                                # shade the idle (not moving) parts
        start = None
        for i, m in enumerate(list(moving) + [True]):
            if not m and start is None:
                start = i
            elif m and start is not None:
                ax.axvspan(t[start], t[min(i, len(t) - 1)], color="grey", alpha=0.15, lw=0)
                start = None
    ax1.set_title("episode: goal %s   (grey = robot not moving)" % goal)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", help="episode folder, e.g. recordings/episode_000")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between image pairs (default 2)")
    a = ap.parse_args()
    rows, meta, jnames, t, q, g, idx = load(a.episode)
    moving = moving_mask(q, g)
    goal = meta.get("goal", rows[0].get("goal", "?"))

    n_pairs = contact_sheet(a.episode, t, g, idx, a.every, os.path.join(a.episode, "contact_sheet.jpg"))
    joint_plot(t, q, g, jnames, moving, goal, os.path.join(a.episode, "joints.png"))

    mv = np.where(moving)[0]
    print("episode        : %s   goal %s   %d snapshots, %.1f s" % (a.episode, goal, len(t), t[-1]))
    if len(mv):
        first, last = mv[0], mv[-1]
        print("robot moves    : from t=%.1f s to t=%.1f s  (%.1f s)" % (t[first], t[last], t[last] - t[first]))
        print("idle at start  : %.1f s  (%d snapshots)" % (t[first], first))
        print("idle at end    : %.1f s  (%d snapshots)" % (t[-1] - t[last], len(t) - 1 - last))
    else:
        print("robot moves    : NEVER (all joints still)")
    for i in range(1, len(g)):
        if g[i] != g[i - 1]:
            print("gripper        : t=%5.1f s -> %s" % (t[i], "CLOSE" if g[i] > 0.5 else "OPEN"))
    span = np.degrees(q.max(axis=0) - q.min(axis=0))
    print("joint range    : " + "  ".join("%s %.0f deg" % (n.replace("joint", "j"), s) for n, s in zip(jnames, span)))
    print("written        : contact_sheet.jpg (%d pairs), joints.png" % n_pairs)


if __name__ == "__main__":
    main()
