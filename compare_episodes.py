#!/usr/bin/env python3
"""
Compare all recorded episodes with each other: are the demos consistent, and how long do the fingers move
after the CLOSE command?

    python3 compare_episodes.py                         all recordings/episode_*
    python3 compare_episodes.py --episodes recordings/episode_000 recordings/episode_003

Runs in either venv (needs numpy, opencv, matplotlib). Writes into recordings/:

  compare_joints.png   6 joint angles (deg) of every episode on top of each other, time 0 = first motion,
                       a dot at the CLOSE command. Lines on top of each other = consistent demos.
  compare_path.png     the same joints, but over PATH PROGRESS (0 = start, 1 = close) instead of time.
                       This removes speed differences: if the lines still spread here, the arm took
                       DIFFERENT PATHS (e.g. OMPL planned each demo differently).
  compare_fingers.png  how much the wrist image changes from frame to frame around the CLOSE command.
                       The arm stands still there, so a change = the fingers moving.

Prints per episode:
  path spread  : largest difference (deg) between this episode's path and the average path, per joint
  stop after close : frames the arm stands still after CLOSE before it lifts
  fingers move : frames after CLOSE in which the wrist image still changes (the fingers are closing)
"""
import argparse
import glob
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from convert_to_lerobot import load_episode, MOVE_THRESHOLD, FPS

N_PATH = 200            # points on the common path-progress axis
SMALL = (160, 90)       # wrist images are compared at this size (enough to see the fingers, less noise)


def still_mask(q):
    s = np.zeros(len(q), bool)
    s[1:] = np.abs(np.diff(q, axis=0)).max(axis=1) <= MOVE_THRESHOLD
    return s


def approach_path(q, t0, tc):
    """joints from the first motion t0 to the close tc, resampled over normalised path length 0..1"""
    seg = q[t0:tc + 1]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    if d[-1] <= 0:
        return None
    s = d / d[-1]
    s_new = np.linspace(0, 1, N_PATH)
    return np.stack([np.interp(s_new, s, seg[:, j]) for j in range(q.shape[1])], axis=1)


def wrist_change(ep, idx, frames):
    """mean absolute difference (0..255) of each wrist frame to the one before it"""
    out, prev = [], None
    for t in frames:
        img = cv2.imread(os.path.join(ep, "wrist", "%06d.jpg" % idx[t]), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        out.append(np.nan if prev is None else float(np.abs(img - prev).mean()))
        prev = img
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", nargs="*", default=None)
    ap.add_argument("--out", default="recordings")
    a = ap.parse_args()
    eps = a.episodes or sorted(glob.glob("recordings/episode_*"))
    eps = [e for e in eps if os.path.exists(os.path.join(e, "data.csv"))]
    if not eps:
        print("no episodes found")
        return

    data = []
    for ep in eps:
        goal, q, g, idx = load_episode(ep)
        st = still_mask(q)
        moving = np.where(~st)[0]
        closes = [c for c in range(1, len(g)) if g[c] > 0.5 and g[c - 1] <= 0.5]
        if len(moving) == 0 or not closes:
            print("%s: no motion or no CLOSE command, skipped" % ep)
            continue
        t0, tc = moving[0], closes[0]
        # stop after the close: still frames from the close until the arm moves again
        t = tc
        while t + 1 < len(q) and st[t + 1]:
            t += 1
        lift = t + 1                                   # first moving frame after the close
        frames = list(range(max(tc - 3, 0), min(lift + 3, len(q))))
        ch = wrist_change(ep, idx, frames)
        data.append(dict(ep=os.path.basename(ep), q=q, t0=t0, tc=tc, lift=lift, frames=frames, ch=ch,
                         path=approach_path(q, t0, tc)))

    # ---- path spread
    paths = np.array([d["path"] for d in data if d["path"] is not None])
    mean_path = paths.mean(axis=0)
    names = ["j1", "j2", "j3", "j4", "j5", "j6"]
    print("\nepisode       path spread vs average (max deg per joint)      stop after close   fingers move")
    for d in data:
        spread = np.degrees(np.abs(d["path"] - mean_path).max(axis=0)) if d["path"] is not None else [np.nan] * 6
        # fingers: the noise level = the quietest part of the stop (last frames before the lift)
        rel = np.array(d["frames"]) - d["tc"]
        after = (rel >= 1) & (np.array(d["frames"]) < d["lift"])
        ch_after = d["ch"][after]
        if len(ch_after) >= 6:
            noise = np.median(np.sort(ch_after)[:len(ch_after) // 2])     # the calmer half of the stop
            busy = np.where(ch_after > 3 * noise + 0.5)[0]
            fingers = int(busy[-1] + 1) if len(busy) else 0
        else:
            fingers = -1
        d["fingers"] = fingers
        print("%-12s  %s     %3d frames (%.1f s)   %s" % (
            d["ep"], "  ".join("%s %4.1f" % (n, v) for n, v in zip(names, spread)),
            d["lift"] - d["tc"], (d["lift"] - d["tc"]) / FPS,
            ("%2d frames (%.1f s)" % (fingers, fingers / FPS)) if fingers >= 0 else "stop too short"))
    total = np.degrees(np.abs(paths - mean_path).max(axis=(0, 1)))
    print("\nlargest path spread over all episodes (deg): " + "  ".join(
        "%s %.1f" % (n, v) for n, v in zip(names, total)))
    print("  below ~2 deg: the demos follow the same path.  Several deg: the paths differ (planner randomness)")
    f = [d["fingers"] for d in data if d["fingers"] >= 0]
    if f:
        print("fingers move after CLOSE: %d .. %d frames (median %d). Use about the largest value + 2 as"
              " --grip-frames in convert_to_lerobot.py" % (min(f), max(f), int(np.median(f))))

    # ---- plots
    os.makedirs(a.out, exist_ok=True)
    fig, axs = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for d in data:
        tt = (np.arange(len(d["q"])) - d["t0"]) / FPS
        for j, ax in enumerate(axs.flat):
            line, = ax.plot(tt, np.degrees(d["q"][:, j]), lw=1, label=d["ep"])
            ax.plot(tt[d["tc"]], np.degrees(d["q"][d["tc"], j]), "o", color=line.get_color(), ms=4)
    for j, ax in enumerate(axs.flat):
        ax.set_title(names[j] + " (deg)")
        ax.grid(alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("time since first motion (s)   dot = CLOSE")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "compare_joints.png"), dpi=90)

    fig, axs = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    s = np.linspace(0, 1, N_PATH)
    for d in data:
        if d["path"] is None:
            continue
        for j, ax in enumerate(axs.flat):
            ax.plot(s, np.degrees(d["path"][:, j]), lw=1, label=d["ep"])
    for j, ax in enumerate(axs.flat):
        ax.plot(s, np.degrees(mean_path[:, j]), "k--", lw=1.5)
        ax.set_title(names[j] + " (deg) over path progress, black = average")
        ax.grid(alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("path progress (0 = first motion, 1 = CLOSE)")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "compare_path.png"), dpi=90)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for d in data:
        rel = np.array(d["frames"]) - d["tc"]
        line, = ax.plot(rel, d["ch"], lw=1, label=d["ep"])
        ax.axvline(d["lift"] - d["tc"], color=line.get_color(), ls=":", lw=1)
    ax.axvline(0, color="k", lw=1.5)
    ax.set_xlabel("frames after the CLOSE command (0.1 s each)   dotted = lift starts")
    ax.set_ylabel("wrist image change")
    ax.set_title("wrist image change around CLOSE (arm still: a change means the fingers move)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "compare_fingers.png"), dpi=90)
    print("\nwritten: %s" % ", ".join(os.path.join(a.out, n) for n in
                                      ("compare_joints.png", "compare_path.png", "compare_fingers.png")))


if __name__ == "__main__":
    main()
