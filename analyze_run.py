#!/usr/bin/env python3
"""
E1: was a bad live run caused by the POLICY or by our EXECUTION (time mapping, 1.5 deg limit, blending)?

    python3 analyze_run.py policy_runs/20261201_xxxxxx_red

Needs in the run folder: raw_chunks.npy (every chunk exactly as the policy gave it) and info.txt.
Any venv with numpy + matplotlib (no ROS, no LeRobot).

For every plan it compares three things (deg, per joint):
  WANTED   what the policy itself asked for over the executed part (first --exec-steps actions):
           relative policy: sum of its first changes;  absolute policy: its target minus the joints now
  ALLOWED  the same after our 1.5 deg/step limit (what the limit lets through)
  REACHED  how far the arm really moved until the next plan (joints at the next plan minus joints now)

Verdict per plan:
  hover        the policy WANTED almost nothing (all joints < 0.5 deg)        -> policy decision
  clipped      the limit cut more than 30 % of what it WANTED                 -> execution changed it
  lost         the arm REACHED less than 50 % of what was ALLOWED             -> execution/controller
  ok           otherwise: the arm did what the policy asked                    -> any failure is the policy's
Writes analysis.png into the run folder:
  top: WANTED vs REACHED for j1, j2, j5 per plan;  middle: gripper prediction;  bottom: the raw j1/j2 chunks.
"""
import argparse
import ast
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ["j1", "j2", "j3", "j4", "j5", "j6"]


def read_info(run):
    """args of the live run from info.txt (delta, exec_steps, max_step, step mode)"""
    path = os.path.join(run, "info.txt")
    args = {}
    if os.path.exists(path):
        txt = open(path).read()
        m = re.search(r"args (\{.*\})", txt)
        if m:
            try:
                args = ast.literal_eval(m.group(1))
            except (ValueError, SyntaxError):
                pass
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="policy_runs/<folder>")
    ap.add_argument("--delta", choices=["auto", "yes", "no"], default="auto",
                    help="relative policy? auto = read from info.txt")
    ap.add_argument("--exec-steps", type=int, default=None, help="default: from info.txt (else 10)")
    ap.add_argument("--max-step", type=float, default=None, help="deg per step, default: from info.txt (else 1.5)")
    a = ap.parse_args()

    info = read_info(a.run)
    delta = info.get("delta", False) if a.delta == "auto" else a.delta == "yes"
    n_exec = a.exec_steps or info.get("exec_steps", 10)
    lim = a.max_step or info.get("max_step", 1.5)
    raw = np.load(os.path.join(a.run, "raw_chunks.npy"))
    t, q = raw[:, 0], raw[:, 1:7]
    chunks = raw[:, 7:].reshape(len(raw), -1, 7)
    print("run %s: %d plans, %s policy, mode %s, exec %d steps, limit %.1f deg/step" % (
        a.run, len(raw), "RELATIVE" if delta else "ABSOLUTE", "step" if info.get("step") else "continuous",
        n_exec, lim))

    # absolute joint targets of every chunk (deg), from the joints at the photo
    if delta:
        targets = q[:, None, :] + np.cumsum(chunks[:, :, :6], axis=1)
    else:
        targets = chunks[:, :, :6]
    tq = np.degrees(targets)                      # (plans, 20, 6)
    qd = np.degrees(q)                            # (plans, 6)
    wanted = tq[:, n_exec - 1] - qd               # what the policy asked for over the executed part
    # what our per-step limit lets through: walk the steps, each at most lim deg from the previous one
    allowed = np.zeros_like(wanted)
    clipped_steps = np.zeros(len(raw), int)
    for i in range(len(raw)):
        prev = qd[i].copy()
        for k in range(n_exec):
            step = np.clip(tq[i, k] - prev, -lim, lim)
            clipped_steps[i] += int(np.any(np.abs(tq[i, k] - prev) > lim + 1e-9))
            prev = prev + step
        allowed[i] = prev - qd[i]
    reached = np.full_like(wanted, np.nan)
    reached[:-1] = qd[1:] - qd[:-1]
    grip_first, grip_max = chunks[:, 0, 6], chunks[:, :n_exec, 6].max(axis=1)

    print("\nplan     t   WANTED j1   j2    j5    j6 | ALLOWED j1 | REACHED j1   j2    j5 | grip 1st/max | verdict")
    verdicts = []
    for i in range(len(raw)):
        w, al, re_ = wanted[i], allowed[i], reached[i]
        big = np.abs(w).max()
        if big < 0.5:
            v = "hover"
        elif np.abs(w - al).max() > 0.3 * big:
            v = "clipped"
        elif not np.isnan(re_[0]) and np.abs(re_).max() < 0.5 * np.abs(al).max():
            v = "lost"
        else:
            v = "ok"
        verdicts.append(v)
        print("%4d %6.1f  %+6.1f %+5.1f %+5.1f %+5.1f | %+6.1f    | %s | %5.2f / %4.2f | %s%s" % (
            i + 1, t[i], w[0], w[1], w[4], w[5], al[0],
            "   (end)          " if np.isnan(re_[0]) else "%+6.1f %+5.1f %+5.1f" % (re_[0], re_[1], re_[4]),
            grip_first[i], grip_max[i], v, "  (%d steps cut)" % clipped_steps[i] if clipped_steps[i] else ""))

    # ---- summary
    counts = {v: verdicts.count(v) for v in ("ok", "hover", "clipped", "lost")}
    print("\nplans: ok %(ok)d   hover %(hover)d   clipped %(clipped)d   lost %(lost)d" % counts)
    valid = ~np.isnan(reached[:, 0])
    if valid.sum() > 2:
        err = np.abs(reached[valid] - allowed[valid])
        print("REACHED vs ALLOWED (all joints, plans with a next plan): mean %.2f deg, max %.2f deg" % (
            err.mean(), err.max()))
    print("\nhow to read this:")
    print("  mostly 'ok' and 'hover'  -> the arm did what the policy asked; the failure is the POLICY's decision")
    print("  many 'clipped'           -> the policy asked for big jumps; our 1.5 deg limit reshaped the motion")
    print("  many 'lost'              -> the controller/timing did not execute the plans: EXECUTION problem")

    # ---- plots
    fig, axs = plt.subplots(3, 1, figsize=(12, 10))
    x = np.arange(1, len(raw) + 1)
    for j, c in ((0, "C0"), (1, "C1"), (4, "C2")):
        axs[0].plot(x, wanted[:, j], "-", color=c, label="%s wanted" % NAMES[j])
        axs[0].plot(x, reached[:, j], "--", color=c, label="%s reached" % NAMES[j])
    for i, v in enumerate(verdicts):
        if v != "ok":
            axs[0].axvspan(i + 0.5, i + 1.5, color={"hover": "0.85", "clipped": "orange", "lost": "red"}[v],
                           alpha=0.4, lw=0)
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set_ylabel("deg per plan")
    axs[0].set_title("WANTED by the policy (solid) vs REACHED by the arm (dashed)   grey = hover, orange = clipped, "
                     "red = lost")
    axs[0].legend(fontsize=7, ncol=3)
    axs[1].plot(x, grip_first, "o-", label="first action")
    axs[1].plot(x, grip_max, "s--", label="max over executed part")
    axs[1].axhline(0.5, color="k", ls=":", lw=1)
    axs[1].set_ylabel("gripper prediction")
    axs[1].legend(fontsize=7)
    cmap = plt.get_cmap("viridis")
    for i in range(len(raw)):
        col = cmap(i / max(len(raw) - 1, 1))
        axs[2].plot(np.arange(1, tq.shape[1] + 1), tq[i, :, 0] - qd[i, 0], color=col, lw=1)
    axs[2].axvline(n_exec, color="k", ls=":", lw=1)
    axs[2].set_xlabel("action in the chunk (dotted line = end of the executed part)")
    axs[2].set_ylabel("j1 target - j1 now (deg)")
    axs[2].set_title("every raw chunk for j1, from the joints at its photo (dark = early plans, yellow = late)")
    for ax in axs[:2]:
        ax.set_xlabel("plan")
        ax.grid(alpha=0.3)
    axs[2].grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(a.run, "analysis.png")
    fig.savefig(out, dpi=90)
    print("\nwritten: %s" % out)


if __name__ == "__main__":
    main()
