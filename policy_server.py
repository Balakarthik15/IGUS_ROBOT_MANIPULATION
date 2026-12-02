#!/usr/bin/env python3
"""
Step 7b, part 1: the policy server. Runs in ~/lerobot_env (NumPy 2, LeRobot), NO ROS here.
It loads the trained ACT policy and answers requests from policy_run.py (which runs in the ROS environment)
over a local connection (localhost only, with a password).

    python3 policy_server.py --policy policies/act_pilot_320_020000

Needs in the same folder: offline_eval.py and convert_to_lerobot.py (it reuses their loading code).

One request  = {"overhead": JPEG bytes, "wrist": JPEG bytes, "state": [12 floats]}
One answer   = {"chunk": [[7 floats] x 20], "infer_ms": float}
Images arrive at 640x360 (like in the recordings) and are resized here to the policy's training size,
with the same method as the converter (INTER_AREA), so the policy sees exactly what it was trained on.
Only plain Python types are sent (bytes, lists, floats), never NumPy arrays: the two sides use different
NumPy versions, and plain types work with both.
"""
import argparse
import time
from multiprocessing.connection import Listener

import cv2
import numpy as np
import torch

from offline_eval import load_policy, policy_image_size

PORT = 6000
AUTHKEY = b"rebel-act"


def decode(jpeg_bytes, size):
    img = cv2.imdecode(np.frombuffer(jpeg_bytes, np.uint8), cv2.IMREAD_COLOR)     # BGR
    if (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args()
    policy, pre, post = load_policy(a.policy, "cpu")
    size = policy_image_size(policy)
    print("policy %s loaded: chunk %d, images %dx%d, %d CPU threads" % (
        a.policy, policy.config.chunk_size, size[0], size[1], torch.get_num_threads()))

    with Listener(("localhost", a.port), authkey=AUTHKEY) as listener:
        while True:
            print("waiting for policy_run.py on localhost:%d ..." % a.port)
            conn = listener.accept()
            print("connected")
            n, total = 0, 0.0
            try:
                while True:
                    msg = conn.recv()
                    if msg.get("cmd") == "info":
                        conn.send({"chunk_size": policy.config.chunk_size, "image_size": list(size),
                                   "policy": a.policy})
                        continue
                    if msg.get("cmd") == "reset":
                        policy.reset()
                        conn.send({"ok": True})
                        continue
                    t0 = time.time()
                    obs = {"observation.state": torch.tensor(msg["state"], dtype=torch.float32),
                           "observation.images.overhead": decode(msg["overhead"], size),
                           "observation.images.wrist": decode(msg["wrist"], size)}
                    with torch.inference_mode():
                        chunk = post(policy.predict_action_chunk(pre(obs)))[0].cpu().numpy()
                    ms = (time.time() - t0) * 1000
                    n, total = n + 1, total + ms
                    conn.send({"chunk": chunk.astype(float).tolist(), "infer_ms": ms})
                    if n % 50 == 0:
                        print("  %d predictions, mean %.0f ms" % (n, total / n))
            except (EOFError, ConnectionResetError):
                print("policy_run.py disconnected (%d predictions)" % n)


if __name__ == "__main__":
    main()
