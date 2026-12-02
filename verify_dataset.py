#!/usr/bin/env python3
"""
Check a converted LeRobot dataset against the original recordings.

    python3 verify_dataset.py --dataset datasets/test --repo-id local/rebel_pick_pilot
    (run in ~/lerobot_env, from the folder that contains recordings/ and convert_to_lerobot.py)

For every episode in the dataset it:
  1. finds the original recording (same order as the converter used: sorted recordings/episode_*)
  2. compares the numbers: state = recorded joints + gripper + goal, action = next state
  3. decodes some video frames and compares them with the original JPG images (PSNR, higher = closer)
  4. saves verify_epXXX.jpg: decoded frames from the dataset next to the original images
"""
import argparse
import glob
import os

import cv2
import numpy as np

from convert_to_lerobot import GOALS, GRIP_FRAMES, load_episode, trim_range, drop_waits, start_margin_for


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def to_bgr_uint8(t):
    """dataset image (3, H, W) float 0..1 RGB -> (H, W, 3) uint8 BGR for OpenCV"""
    img = (t.numpy().transpose(1, 2, 0) * 255).round().clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="datasets/rebel_pick_pilot")
    ap.add_argument("--repo-id", default="local/rebel_pick_pilot")
    ap.add_argument("--episodes", nargs="*", default=None,
                    help="the recording folders given to the converter (default recordings/episode_*)")
    ap.add_argument("--samples", type=int, default=5, help="video frames compared per episode")
    ap.add_argument("--keep-waits", action="store_true", help="use if the dataset was converted with --keep-waits")
    ap.add_argument("--grip-frames", type=int, default=GRIP_FRAMES, help="same value as used in the conversion")
    ap.add_argument("--delta-actions", action="store_true", help="use if the dataset was converted with --delta-actions")
    ap.add_argument("--start-margin", type=int, default=None, help="same value as used in the conversion")
    ap.add_argument("--start-margin-only", default=None, help="same value as used in the conversion")
    a = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(a.repo_id, root=a.dataset)
    recs = a.episodes or sorted(glob.glob("recordings/episode_*"))
    recs = [r for r in recs if os.path.exists(os.path.join(r, "data.csv"))]
    print("dataset: %d episodes, %d frames, fps %d  |  recordings found: %d" % (
        ds.num_episodes, ds.num_frames, ds.fps, len(recs)))
    if len(recs) != ds.num_episodes:
        print("NOTE: number of recordings differs from the dataset (skipped episodes?). Pairing in order anyway.")

    ep_index = np.array([int(x) for x in ds.hf_dataset["episode_index"]])
    all_ok = True
    for e in range(min(ds.num_episodes, len(recs))):
        rec = recs[e]
        goal, q, g, idx = load_episode(rec)
        a0, a1 = trim_range(q, g, start_margin_for(rec, a.start_margin, a.start_margin_only))
        frames = list(range(a0, a1 + 1)) if a.keep_waits else drop_waits(q, g, a0, a1, grip_frames=a.grip_frames)
        rows = np.where(ep_index == e)[0]
        n = len(rows)
        ok = n == len(frames)
        print("\nepisode %d  <->  %s  (goal %s)" % (e, rec, goal))
        print("  frames: dataset %d, recording after trim %d  %s" % (n, len(frames), "OK" if ok else "MISMATCH"))
        if not ok:
            all_ok = False
            continue

        # numbers: compare every frame
        st = np.stack([ds.hf_dataset[int(r)]["observation.state"] for r in rows])
        ac = np.stack([ds.hf_dataset[int(r)]["action"] for r in rows])
        exp_state = np.concatenate([q[frames], g[frames, None]], axis=1)
        onehot = np.zeros(len(GOALS)); onehot[GOALS.index(goal)] = 1
        err_state = np.abs(st[:, :7] - exp_state).max()
        err_goal = np.abs(st[:, 7:] - onehot).max()
        if a.delta_actions:
            # joints: action(t) = state(t+1) - state(t); gripper: action(t) = gripper(t+1)
            exp_act = np.concatenate([st[1:, :6] - st[:-1, :6], st[1:, 6:7]], axis=1)
            err_action = np.abs(ac[:-1] - exp_act).max()
            # adding up all changes from the first frame must land on the last frame (no drift)
            err_sum = np.abs(st[0, :6] + ac[:-1, :6].sum(axis=0) - st[-1, :6]).max()
            print("  delta: sum of changes = last joints : max diff %.2e  %s" % (
                err_sum, "OK" if err_sum < 1e-4 else "WRONG"))
            print("  largest change per frame (deg)      : %s" % "  ".join(
                "j%d %.2f" % (j + 1, v) for j, v in enumerate(np.degrees(np.abs(ac[:, :6]).max(axis=0)))))
            err_action = max(err_action, err_sum)
        else:
            err_action = np.abs(ac[:-1] - st[1:, :7]).max()      # action(t) must equal state(t+1)
        print("  state  vs recording : max diff %.2e  %s" % (err_state, "OK" if err_state < 1e-4 else "WRONG"))
        print("  goal one-hot        : max diff %.2e  %s" % (err_goal, "OK" if err_goal < 1e-6 else "WRONG"))
        print("  action %s : max diff %.2e  %s" % ("= next - now" if a.delta_actions else "= next state",
                                                   err_action, "OK" if err_action < 1e-4 else "WRONG"))
        ok = ok and err_state < 1e-4 and err_goal < 1e-6 and err_action < 1e-4

        # images: decode a few frames from the videos and compare with the original JPGs
        picks = np.linspace(0, n - 1, a.samples).round().astype(int)
        tiles, scores = [], []
        for k in picks:
            item = ds[int(rows[k])]
            orig_i = idx[frames[k]]
            row_imgs = []
            for cam in ["overhead", "wrist"]:
                dec = to_bgr_uint8(item["observation.images.%s" % cam])
                org = cv2.imread(os.path.join(rec, cam, "%06d.jpg" % orig_i))
                if org.shape[:2] != dec.shape[:2]:              # dataset stored smaller: compare at that size
                    org = cv2.resize(org, (dec.shape[1], dec.shape[0]), interpolation=cv2.INTER_AREA)
                scores.append(psnr(dec, org))
                row_imgs += [cv2.resize(org, (320, 180)), cv2.resize(dec, (320, 180))]
            bar = np.full((22, 1280, 3), 255, np.uint8)
            cv2.putText(bar, "frame %d (recording #%d):  overhead original | dataset    wrist original | dataset"
                        % (k, orig_i), (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            tiles.append(np.vstack([bar, np.hstack(row_imgs)]))
        out = os.path.join(a.dataset, "verify_ep%03d.jpg" % e)
        cv2.imwrite(out, np.vstack(tiles))
        good_img = min(scores) > 25
        print("  images (PSNR, dB)   : min %.1f  mean %.1f  %s   -> %s" % (
            min(scores), np.mean(scores), "OK" if good_img else "LOW", out))
        all_ok = all_ok and ok and good_img

    print("\nRESULT: %s" % ("dataset matches the recordings" if all_ok else "PROBLEMS found, see above"))


if __name__ == "__main__":
    main()
