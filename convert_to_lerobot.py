#!/usr/bin/env python3
"""
Step 4: turn recorded episodes (recordings/episode_XXX) into ONE LeRobot dataset for ACT training.

    python3 convert_to_lerobot.py                                    all recordings/episode_* -> datasets/rebel_pick_pilot
    python3 convert_to_lerobot.py --episodes recordings/episode_000  only one episode (test)
    python3 convert_to_lerobot.py --out datasets/test --overwrite    replace an existing output folder
    python3 convert_to_lerobot.py --images                           store PNG images instead of MP4 videos
    python3 convert_to_lerobot.py --size 640x360                     image size (default 320x180, see below)

Run it in the LeRobot venv (~/lerobot_env), NOT the ROS venv: LeRobot needs NumPy 2, ROS cv_bridge needs NumPy 1.
No ROS needed for this script.

What it does per episode:
  1. trim: drop the idle snapshots at the start and the end (robot not moving), keep MARGIN of them
     (--start-margin 1: at the start keep only the last standing frame, so no "stay" labels before the motion)
  2. state(t)  = 6 joints (rad) + gripper (0 open / 1 close) + goal as one-hot (5)        -> 12 numbers
  3. action(t) = 6 joints + gripper of the NEXT snapshot (t+1); last snapshot: its own values -> 7 numbers
     --delta-actions: the 6 joint values become the CHANGE to the next snapshot instead:
         action joints(t) = joints(t+1) - joints(t)      (radians, e.g. +0.0098 = +0.56 deg)
         action gripper(t) = gripper(t+1)                (stays absolute: 0 open / 1 close)
     The policy then says "move j1 by +0.5 deg from where you are" instead of "go to j1 = -90 deg", so a
     wrong idea of WHERE the arm is cannot send it backwards. Live: target = joints now + sum of the changes.
  4. images: overhead + wrist, resized to --size (default 320x180) RGB.
     320x180 makes the policy about 3x faster than 640x360 (needed for live control on the laptop CPU).
     The live script must resize its camera images to the SAME size.
  5. task text: "pick the red block" (LeRobot needs a text per frame; ACT ignores it, a VLA could use it)
  6. (default on, --keep-waits to switch off) remove WAITING frames in the middle of the episode.
     A frame where the arm stands still looks the same as the one before it, but most of those frames
     say 'stay' and only the last says 'go on', so the policy can learn to stay forever (pilot 1: hover).
       - a stop with NO gripper command (e.g. at pre-grasp while MoveIt plans): keep only its last frame
       - a stop BEFORE a gripper command: keep only the frame right before the command
       - the wait AFTER a gripper command: keep the command frame + --grip-frames frames (the fingers are
         still moving there, so the wrist image changes and the policy can see it must wait). The rest of
         the wait is dropped: those frames all look the same (fingers already closed), and most of them
         said 'stay', so the policy stayed forever after closing (phase 1a live test).
         --grip-frames -1 keeps the whole wait (old behaviour). Measure the value with compare_episodes.py.
     The idle frames at the very start and end (MARGIN) are not touched.
"""
import argparse
import csv
import glob
import json
import os
import shutil

import cv2
import numpy as np

GOALS = ["red", "green", "yellow", "white", "lightblue"]
FPS = 10
MOVE_THRESHOLD = 0.001          # rad per snapshot: a joint above this counts as moving (same as view_episode.py)
MARGIN = 5                      # idle snapshots kept before the first and after the last motion (0.5 s)
JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


def features(h, w, use_videos, delta=False):
    img = {"dtype": "video" if use_videos else "image", "shape": (h, w, 3),
           "names": ["height", "width", "channels"], "info": {"is_depth_map": False}}
    return {
        "observation.state": {"dtype": "float32", "shape": (12,),
                              "names": JOINTS + ["gripper"] + ["goal_" + g for g in GOALS]},
        # the names show later which kind of action a dataset (and a policy trained on it) uses
        "action": {"dtype": "float32", "shape": (7,),
                   "names": (["delta_" + j for j in JOINTS] if delta else JOINTS) + ["gripper"]},
        "observation.images.overhead": dict(img),
        "observation.images.wrist": dict(img),
    }


def load_episode(ep):
    with open(os.path.join(ep, "data.csv")) as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(ep, "meta.json")) as f:
        goal = json.load(f)["goal"]
    q = np.array([[float(r[j]) for j in JOINTS] for r in rows], np.float32)
    g = np.array([float(r["gripper"]) for r in rows], np.float32)
    idx = [int(r["index"]) for r in rows]
    return goal, q, g, idx


def trim_range(q, g, start_margin=None):
    """first and last snapshot to keep: around the part where the robot moves or the gripper changes.
    start_margin = standing frames kept at the START (default MARGIN = 5). 1 = only the last standing frame,
    whose action is already the first motion ("standing here -> start moving"), no "stay" frames at all."""
    start_margin = MARGIN if start_margin is None else max(int(start_margin), 1)
    moving = np.zeros(len(q), bool)
    moving[1:] = (np.abs(np.diff(q, axis=0)).max(axis=1) > MOVE_THRESHOLD) | (np.diff(g) != 0)
    m = np.where(moving)[0]
    if len(m) == 0:
        return None
    return max(m[0] - start_margin, 0), min(m[-1] + MARGIN, len(q) - 1)


def start_margin_for(ep, start_margin, only):
    """the start margin for this episode: --start-margin, but only for paths containing --start-margin-only"""
    if start_margin is None or (only and only not in ep):
        return None
    return start_margin


GRIP_FRAMES = 12          # frames kept after a gripper command (fingers moving), see compare_episodes.py


def drop_waits(q, g, a0, a1, keep=1, grip_frames=GRIP_FRAMES):
    """indices to keep in a0..a1. Looks at every stop between the first and the last motion:
      stop without a gripper change  -> keep only its last `keep` frames
      stop with a gripper change     -> drop the frames before the command except the last `keep`,
                                        keep the command frame + grip_frames frames after it (fingers
                                        moving), drop the rest of the stop (grip_frames < 0: keep all)"""
    still = np.zeros(len(q), bool)
    still[1:] = np.abs(np.diff(q, axis=0)).max(axis=1) <= MOVE_THRESHOLD
    moving = [t for t in range(a0 + 1, a1 + 1) if not still[t]]
    if not moving:
        return list(range(a0, a1 + 1))
    first, last = moving[0], moving[-1]
    drop = set()
    t = first
    while t <= last:
        if not still[t]:
            t += 1
            continue
        s = t                                       # a stop: frames s..e stand still
        while t <= last and still[t]:
            t += 1
        e = t - 1
        changes = [c for c in range(s, e + 2) if g[c] != g[c - 1]]
        end_before = changes[0] - 1 if changes else e   # last frame before the command (or of the stop)
        drop.update(range(s, end_before - keep + 1))    # keep the last `keep` frames before it
        if changes and grip_frames >= 0:
            drop.update(range(changes[0] + grip_frames + 1, e + 1))   # wait after the command, fingers done
    return [t for t in range(a0, a1 + 1) if t not in drop]


drop_waits_before_gripper = drop_waits      # old name, so older scripts still import it


def read_rgb(path, size=None):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    if size is not None and (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)   # INTER_AREA = best for shrinking
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)        # OpenCV loads BGR, LeRobot expects RGB


def parse_size(s):
    w, h = s.lower().split("x")
    return int(w), int(h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", nargs="*", default=None, help="episode folders (default recordings/episode_*)")
    ap.add_argument("--out", default="datasets/rebel_pick_pilot")
    ap.add_argument("--repo-id", default="local/rebel_pick_pilot", help="dataset name stored in the metadata")
    ap.add_argument("--images", action="store_true", help="store images instead of videos")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--size", default="320x180", help="image size WxH stored in the dataset (default 320x180)")
    ap.add_argument("--keep-waits", action="store_true",
                    help="keep all standing-still frames (no removal)")
    ap.add_argument("--start-margin", type=int, default=None,
                    help="standing frames kept at the start of an episode (default %d). 1 = none that say 'stay': "
                         "the episode starts with the last standing frame, whose action is the first motion" % MARGIN)
    ap.add_argument("--start-margin-only", default=None, metavar="TEXT",
                    help="apply --start-margin only to episodes whose path contains TEXT (e.g. recordings_corr)")
    ap.add_argument("--delta-actions", action="store_true",
                    help="joint actions = change to the next snapshot (relative) instead of the next joints (absolute)")
    ap.add_argument("--grip-frames", type=int, default=GRIP_FRAMES,
                    help="frames kept after a gripper command (default %d, -1 = keep the whole wait)" % GRIP_FRAMES)
    a = ap.parse_args()
    size = parse_size(a.size)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset   # imported here so --help works without it

    eps = a.episodes or sorted(glob.glob("recordings/episode_*"))
    eps = [e for e in eps if os.path.exists(os.path.join(e, "data.csv"))]
    if not eps:
        print("no episodes found")
        return
    if os.path.exists(a.out):
        if not a.overwrite:
            print("%s exists. Use --overwrite to replace it." % a.out)
            return
        shutil.rmtree(a.out)

    first = read_rgb(glob.glob(os.path.join(eps[0], "wrist", "*.jpg"))[0], size)
    h, w = first.shape[:2]
    print("image size in the dataset: %dx%d   actions: %s" % (
        w, h, "RELATIVE (joint change to the next frame)" if a.delta_actions else "ABSOLUTE (next joints)"))
    ds = LeRobotDataset.create(repo_id=a.repo_id, fps=FPS, root=a.out, robot_type="igus_rebel",
                               features=features(h, w, not a.images, a.delta_actions), use_videos=not a.images,
                               image_writer_threads=4)

    print("episode               goal       recorded  kept  (trimmed start/end)  gripper changes  waits removed")
    total = 0
    for ep in eps:
        goal, q, g, idx = load_episode(ep)
        if goal not in GOALS:
            print("%-20s  unknown goal %s, skipped" % (ep, goal))
            continue
        rng = trim_range(q, g, start_margin_for(ep, a.start_margin, a.start_margin_only))
        if rng is None:
            print("%-20s  robot never moves, skipped" % ep)
            continue
        a0, a1 = rng
        onehot = np.zeros(len(GOALS), np.float32)
        onehot[GOALS.index(goal)] = 1.0
        frames = list(range(a0, a1 + 1)) if a.keep_waits else drop_waits(q, g, a0, a1, grip_frames=a.grip_frames)
        for k, t in enumerate(frames):
            nxt = frames[min(k + 1, len(frames) - 1)]         # action = the next KEPT snapshot
            ds.add_frame({
                "observation.state": np.concatenate([q[t], [g[t]], onehot]).astype(np.float32),
                "action": np.concatenate([q[nxt] - q[t] if a.delta_actions else q[nxt],
                                          [g[nxt]]]).astype(np.float32),
                "observation.images.overhead": read_rgb(os.path.join(ep, "overhead", "%06d.jpg" % idx[t]), size),
                "observation.images.wrist": read_rgb(os.path.join(ep, "wrist", "%06d.jpg" % idx[t]), size),
                "task": "pick the %s block" % goal,
            })
        ds.save_episode()
        kept = len(frames)
        total += kept
        changes = int((np.diff(g[a0:a1 + 1]) != 0).sum())
        print("%-20s  %-9s  %6d  %6d   (%d / %d)              %d                %d" % (
            os.path.basename(ep), goal, len(q), kept, a0, len(q) - 1 - a1, changes, (a1 - a0 + 1) - kept))
    ds.finalize()
    print("\nsaved %d frames to %s" % (total, a.out))

    # read it back once, to be sure the dataset is valid
    check = LeRobotDataset(a.repo_id, root=a.out)
    s = check[0]
    print("check: %d episodes, %d frames, fps %d" % (check.num_episodes, check.num_frames, check.fps))
    for k in ["observation.state", "action", "observation.images.overhead", "observation.images.wrist"]:
        print("   %-28s %s" % (k, tuple(s[k].shape)))
    print("   task: %s" % s["task"])


if __name__ == "__main__":
    main()
