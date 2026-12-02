#!/usr/bin/env python3
"""
Step 7a: offline check of a trained ACT policy on recorded episodes. The robot does NOT move.

    python3 offline_eval.py --policy policies/act_pilot_020000 \
        --episodes recordings/episode_000 recordings_test/episode_000 recordings_test/episode_001

Run in ~/lerobot_env, from the folder with convert_to_lerobot.py (same trimming and state layout).

For every frame of an episode the policy gets exactly what it would get live:
    overhead image, wrist image, state = 6 joints + gripper + goal one-hot
and predicts a chunk of the next 20 actions. We compare with what the scripted pick really did.

Important: this is "open-loop on recorded data". The policy always sees the TRUE robot state of the demo,
so its own errors cannot add up here. It shows how well it predicts; the live test (7b) shows
whether it can also recover from its own mistakes.

Output per episode (in --out, default eval/<policy name>/):
    <episode>.png   per joint: true trajectory vs predicted next action; gripper: true command vs prediction
Printed: error per joint in degrees (next step and end of chunk), gripper agreement, inference time.
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from convert_to_lerobot import GOALS, load_episode, trim_range

JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


def load_policy(path, device):
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    policy = ACTPolicy.from_pretrained(path)
    policy.config.device = device
    policy.to(device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    return policy, pre, post


def image_tensor(path, size):
    """JPG -> float tensor (3, H, W) RGB in 0..1, resized like the training data (size = (W, H))"""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    if (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0


def train_dataset_name(path):
    """repo_id of the dataset the policy was trained on (from train_config.json), or '' if unknown"""
    import json
    for f in (os.path.join(path, "train_config.json"), os.path.join(path, "..", "train_config.json")):
        try:
            with open(f) as fh:
                return json.load(fh)["dataset"]["repo_id"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return ""


def to_absolute(chunk, q_now):
    """RELATIVE policy (--delta): chunk joints are changes from one step to the next.
    Add them up from the joints now: target k = joints now + change 1 + ... + change k. Gripper stays as it is."""
    out = np.array(chunk, dtype=np.float64, copy=True)
    out[:, :6] = np.asarray(q_now)[None, :6] + np.cumsum(out[:, :6], axis=0)
    return out


def policy_image_size(policy):
    """(W, H) of the images the policy was trained on, from its config"""
    c, h, w = policy.config.input_features["observation.images.wrist"].shape
    return int(w), int(h)


def evaluate_episode(ep, policy, pre, post, every, images="normal", swap_from=None, delta=False):
    """images: 'normal' = the episode's own images, 'gray' = plain gray images (policy sees nothing),
    'swap' = images from the episode swap_from (other layout) at the same relative time, joints unchanged"""
    size = policy_image_size(policy)
    goal, q, g, idx = load_episode(ep)
    a0, a1 = trim_range(q, g)
    if images == "swap":
        _, sq, sg, sidx = load_episode(swap_from)
        s0, s1 = trim_range(sq, sg)
    gray = torch.full((3, size[1], size[0]), 0.5)
    onehot = np.zeros(len(GOALS), np.float32)
    onehot[GOALS.index(goal)] = 1.0
    true_act = np.concatenate([q, g[:, None]], axis=1)          # action(t) = state(t+1), see converter
    frames, preds, times = [], [], []
    for t in range(a0, a1 + 1, every):
        if images == "gray":
            img_o, img_w = gray, gray
        elif images == "swap":                                   # same relative position in the other episode
            ts = s0 + int(round((t - a0) / max(a1 - a0, 1) * (s1 - s0)))
            img_o = image_tensor(os.path.join(swap_from, "overhead", "%06d.jpg" % sidx[ts]), size)
            img_w = image_tensor(os.path.join(swap_from, "wrist", "%06d.jpg" % sidx[ts]), size)
        else:
            img_o = image_tensor(os.path.join(ep, "overhead", "%06d.jpg" % idx[t]), size)
            img_w = image_tensor(os.path.join(ep, "wrist", "%06d.jpg" % idx[t]), size)
        obs = {
            "observation.state": torch.from_numpy(np.concatenate([q[t], [g[t]], onehot]).astype(np.float32)),
            "observation.images.overhead": img_o,
            "observation.images.wrist": img_w,
        }
        t0 = time.time()
        with torch.no_grad():
            batch = pre(obs)
            chunk = policy.predict_action_chunk(batch)              # (1, 20, 7), normalised
            chunk = post(chunk)                                      # back to radians / gripper
        times.append(time.time() - t0)
        frames.append(t)
        c = chunk[0].cpu().numpy()
        preds.append(to_absolute(c, q[t]) if delta else c)       # always compare ABSOLUTE joint targets
    return goal, a0, a1, true_act, np.array(frames), np.stack(preds), np.array(times)


def errors(true_act, a1, frames, preds):
    """mean absolute error per joint (deg) for the first predicted step and for the last step of the chunk.
    Also the same errors for a 'lazy' baseline that predicts: stay where you are (action = current state).
    The policy is only useful where it is clearly better than this baseline."""
    k = preds.shape[1]
    e1, ek, b1, bk, grip = [], [], [], [], []
    for f, p in zip(frames, preds):
        now = true_act[f]                                   # state at f (true_act[f] = joints of snapshot f)
        tgt1 = true_act[min(f + 1, a1)]
        tgtk = true_act[min(f + k, a1)]
        e1.append(np.abs(p[0, :6] - tgt1[:6]))
        ek.append(np.abs(p[k - 1, :6] - tgtk[:6]))
        b1.append(np.abs(now[:6] - tgt1[:6]))
        bk.append(np.abs(now[:6] - tgtk[:6]))
        grip.append((p[0, 6] > 0.5) == (tgt1[6] > 0.5))
    d = lambda x: np.degrees(np.mean(x, axis=0))
    return d(e1), d(ek), float(np.mean(grip)), d(b1), d(bk)


def plot(name, goal, a0, a1, true_act, frames, preds, out):
    tt = np.arange(a0, a1 + 1)
    fig, axes = plt.subplots(7, 1, figsize=(11, 13), sharex=True)
    for j in range(6):
        ax = axes[j]
        ax.plot(tt / 10.0, np.degrees(true_act[tt, j]), color="k", lw=2, label="demo (true)")
        ax.plot((frames + 1) / 10.0, np.degrees(preds[:, 0, j]), color="tab:orange", lw=1.2,
                label="policy: next action")
        for s in range(0, len(frames), max(len(frames) // 6, 1)):      # a few whole chunks, thin lines
            f = frames[s]
            ax.plot((f + 1 + np.arange(preds.shape[1])) / 10.0, np.degrees(preds[s, :, j]),
                    color="tab:blue", lw=0.8, alpha=0.6, label="policy: 2 s chunk" if s == 0 else None)
        ax.set_ylabel("%s (deg)" % JOINTS[j], fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=3, loc="upper right")
    ax = axes[6]
    ax.step(tt / 10.0, true_act[tt, 6], where="post", color="k", lw=2, label="demo command")
    ax.plot((frames + 1) / 10.0, preds[:, 0, 6], color="tab:orange", label="policy (>0.5 = close)")
    ax.axhline(0.5, color="grey", ls=":", lw=1)
    ax.set_ylabel("gripper", fontsize=8)
    ax.set_xlabel("time in recording (s)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.suptitle("%s   goal %s" % (name, goal))
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)


def start_bias(true_act, a0, frames, preds, deg_range=10.0):
    """signed error at the START of the episode: first predicted action minus the joints NOW (deg),
    averaged over the frames while j1 is still within deg_range of its start value.
    Same number as 'first action vs now' printed by policy_run.py. The demo itself gives the true value."""
    j1_0 = true_act[a0, 0]
    sel = [i for i, f in enumerate(frames) if abs(np.degrees(true_act[f, 0] - j1_0)) < deg_range]
    if not sel:
        return None, None
    pol = np.degrees(np.mean([preds[i, 0, :6] - true_act[frames[i], :6] for i in sel], axis=0))
    dem = np.degrees(np.mean([true_act[min(frames[i] + 1, len(true_act) - 1), :6] - true_act[frames[i], :6]
                              for i in sel], axis=0))
    return pol, dem


def replay_live(run, policy, pre, post, images_from=None, delta=False):
    """feed the observations SAVED by policy_run.py (images + joints of every plan) through the policy again.
    images_from = a demo episode: use its FIRST overhead/wrist image instead of the live images
    (live joints kept). Answers: do the live IMAGES or the live JOINTS make the first action go backwards?"""
    import csv
    size = policy_image_size(policy)
    with open(os.path.join(run, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    goal = [l.split()[1] for l in open(os.path.join(run, "info.txt")) if l.startswith("goal")][0]
    onehot = np.zeros(len(GOALS), np.float32)
    onehot[GOALS.index(goal)] = 1.0
    if images_from:
        _, dq, dg, didx = load_episode(images_from)
        d0, _ = trim_range(dq, dg)
        img_o = image_tensor(os.path.join(images_from, "overhead", "%06d.jpg" % didx[d0]), size)
        img_w = image_tensor(os.path.join(images_from, "wrist", "%06d.jpg" % didx[d0]), size)
    print("\nreplay of %s (goal %s), images: %s" % (run, goal,
          "LIVE (as saved)" if not images_from else "first frame of " + images_from))
    print("plan   joints now j1 (deg)   first action vs now (deg) j1    j2    j6")
    out = []
    for r in rows:
        n = int(r["cycle"])
        q = np.array([float(r[j]) for j in JOINTS], np.float32)
        if not images_from:
            img_o = image_tensor(os.path.join(run, "overhead", "%05d.jpg" % n), size)
            img_w = image_tensor(os.path.join(run, "wrist", "%05d.jpg" % n), size)
        obs = {"observation.state": torch.from_numpy(np.concatenate([q, [float(r["gripper_cmd"])], onehot])
                                                     .astype(np.float32)),
               "observation.images.overhead": img_o, "observation.images.wrist": img_w}
        with torch.no_grad():
            chunk = post(policy.predict_action_chunk(pre(obs)))[0].cpu().numpy()
        if delta:
            chunk = to_absolute(chunk, q)
        d = np.degrees(chunk[0, :6] - q)
        out.append(d)
        print("%4d   %8.2f              %+6.2f %+6.2f %+6.2f" % (n, np.degrees(q[0]), d[0], d[1], d[5]))
    out = np.array(out)
    print("mean first action vs now: j1 %+.2f  j2 %+.2f  j6 %+.2f deg" % tuple(out[:, [0, 1, 5]].mean(axis=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="folder with config.json + model.safetensors")
    ap.add_argument("--episodes", nargs="*", default=[])
    ap.add_argument("--live-run", default=None,
                    help="policy_runs/<run>: replay the observations saved during a live run")
    ap.add_argument("--images-from", default=None,
                    help="with --live-run: use the first images of this demo episode instead of the live ones")
    ap.add_argument("--delta", action="store_true",
                    help="the policy was trained with --delta-actions (relative joint actions)")
    ap.add_argument("--every", type=int, default=1, help="evaluate every n-th frame (faster)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--images", choices=["normal", "gray", "swap"], default="normal",
                    help="normal; gray = policy sees nothing; swap = images of --swap-from (other layout)")
    ap.add_argument("--swap-from", default=None, help="episode whose images are used with --images swap")
    a = ap.parse_args()
    if a.images == "swap" and not a.swap_from:
        ap.error("--images swap needs --swap-from <episode folder>")
    out = a.out or os.path.join("eval", os.path.basename(os.path.normpath(a.policy)) +
                                ("" if a.images == "normal" else "_" + a.images))
    os.makedirs(out, exist_ok=True)

    policy, pre, post = load_policy(a.policy, a.device)
    trained_on = train_dataset_name(a.policy)
    print("trained on dataset: %s   actions used here: %s" % (trained_on or "unknown",
          "RELATIVE (--delta)" if a.delta else "ABSOLUTE"))
    if trained_on and ("delta" in trained_on) != a.delta:
        print("!! WARNING: the dataset name %s the policy uses relative actions, but --delta is %s. "
              "Check the flag." % ("says" if "delta" in trained_on else "does not say", "ON" if a.delta else "OFF"))
    print("policy %s  chunk %d  images %dx%d  device %s  threads %d  |  IMAGES GIVEN: %s%s" % (
        a.policy, policy.config.chunk_size, *policy_image_size(policy), a.device, torch.get_num_threads(),
        a.images.upper(), (" from " + a.swap_from) if a.images == "swap" else ""))
    print("\n%-30s %-6s %5s  %-36s %-36s %5s %7s" % ("episode", "goal", "frm",
          "next-step error j1..j6 (deg)", "end-of-chunk (2 s) error j1..j6", "grip", "infer"))
    print("%-30s %-6s %5s  %-36s %-36s" % ("", "", "", "  [lazy baseline: stay where you are]",
                                           "  [lazy baseline]"))
    summary = []
    if a.live_run:
        replay_live(a.live_run, policy, pre, post, a.images_from, a.delta)
        if not a.episodes:
            return
    for ep in a.episodes:
        goal, a0, a1, true_act, frames, preds, times = evaluate_episode(ep, policy, pre, post, a.every,
                                                                        a.images, a.swap_from, a.delta)
        e1, ek, grip, b1, bk = errors(true_act, a1, frames, preds)
        pol, dem = start_bias(true_act, a0, frames, preds)
        if pol is not None:
            print("   start (first 10 deg of j1): first action vs now j1 %+.2f j2 %+.2f j6 %+.2f deg"
                  "   | demo: j1 %+.2f j2 %+.2f j6 %+.2f" % (pol[0], pol[1], pol[5], dem[0], dem[1], dem[5]))
        summary.append((ep, ek.mean(), bk.mean()))
        name = ep.strip("/").replace("/", "_")
        plot(name, goal, a0, a1, true_act, frames, preds, os.path.join(out, name + ".png"))
        f6 = lambda v: " ".join("%5.1f" % x for x in v)
        print("%-30s %-6s %5d  %-36s %-36s %4.0f%% %4.0f ms" % (
            ep[-30:], goal, len(frames), f6(e1), f6(ek), 100 * grip,
            1000 * np.median(times[1:] if len(times) > 1 else times)))
        print("%-30s %-6s %5s  %-36s %-36s" % ("", "", "", "[" + f6(b1) + "]", "[" + f6(bk) + "]"))
    print("\nend-of-chunk error, mean over joints: policy vs lazy baseline (smaller ratio = better)")
    for ep, e, b in summary:
        print("   %-34s policy %5.2f deg   baseline %5.2f deg   ratio %.2f" % (ep, e, b, e / max(b, 1e-9)))
    print("\nplots in %s/" % out)
    print("infer = median time for one prediction on %s (must be well under 100 ms for 10 Hz live)" % a.device)


if __name__ == "__main__":
    main()
