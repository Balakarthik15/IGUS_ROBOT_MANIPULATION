#!/usr/bin/env python3
"""
Step 7b, part 2: run the trained policy on the robot. Runs in the ROS environment (NOT lerobot_env).
policy_server.py must already run in a second terminal (lerobot_env).

    python3 policy_run.py --goal red --dry                     predict live, robot does NOT move (do this first)
    python3 policy_run.py --goal red --step --time-scale 2     move, Enter before every new plan, half speed
    python3 policy_run.py --goal red --time-scale 2            move continuously, half speed
Ctrl-C at any time: the arm holds where it is.

Before starting: arm at home (the gripper closed, like at the start of every demo), blocks on the board,
detector node OFF, RViz closed (CPU), RealSense node with colour only. MoveIt (move_group) running:
the workspace check uses its /compute_fk service.

When a new plan is made:
  --step      : after the last plan has fully finished, and you pressed Enter
  continuous  : when the running plan has only --replan-left seconds left (default 0.5 s). So every plan is
                executed almost completely and the next one takes over smoothly, without stopping.
                (Before: a new plan every 0.2-0.3 s, so only the slow, uncertain START of every chunk was
                ever executed -> the arm went back and forth near home.)

What happens every cycle:
  1. take the newest overhead image, wrist image and joint angles; state = joints + last gripper command + goal
  2. send them to the policy server -> 20 future actions (joints + gripper), one per 0.1 s (x --time-scale)
  3. drop actions that are already in the past (the prediction took some time)
  4. blend with the previous plan (smoother), limit every step to --max-step deg per joint
  5. workspace check with forward kinematics (link6 not too low, not outside the board area)
  6. send the first --exec-steps actions as one trajectory to the arm controller (it replaces the old one)
  7. gripper: if the predicted gripper value crosses 0.5, switch the gripper (same outputs as goto_block.py)
Stops on: Ctrl-C, --max-time, workspace violation, or "pick done" (gripper closed and link6 lifted).
"""
import argparse
import os
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from cv_bridge import CvBridge
from multiprocessing.connection import Client

from record_check import WristCamera, WRIST_DEVICE, OVERHEAD_TOPIC
from homography_calib import CAL_AREA

GOALS = ["red", "green", "yellow", "white", "lightblue"]
JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
TRAJ_TOPIC = "/rebel_arm_trajectory_controller/joint_trajectory"
OUT_CLOSE, OUT_OPEN = 30, 31          # gripper digital outputs, as in goto_block.py
GRIP_TIME = 3.0
REC_SIZE = (640, 360)                 # recordings were saved at this size; the server shrinks further
DT = 0.1                              # one action = 0.1 s in the demos (10 Hz)
MIN_Z = 0.125                         # link6 never lower than this (grasp height is 0.140)
LOW_Z = 0.200                         # below this height link6 must be above the board area:
AREA_MARGIN = 0.06                    # x, y at most this far outside the calibrated area.
                                      # Above LOW_Z the arm may travel anywhere (home is outside the area).
DONE_Z = 0.200                        # gripper closed and link6 above this -> pick done


def deg(x):
    return np.degrees(x)


class Runner(Node):
    def __init__(self):
        super().__init__("policy_run")
        cb = ReentrantCallbackGroup()
        self.bridge = CvBridge()
        self.joints, self.joints_t, self.overhead, self.overhead_t = None, 0.0, None, 0.0
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10, callback_group=cb)
        self.create_subscription(Image, OVERHEAD_TOPIC, self.on_overhead, qos_profile_sensor_data,
                                 callback_group=cb)
        self.traj_pub = self.create_publisher(JointTrajectory, TRAJ_TOPIC, 10)
        from moveit_msgs.srv import GetPositionFK
        from igus_rebel_msgs.srv import SetDigitalOutput
        self.GetPositionFK, self.SetDigitalOutput = GetPositionFK, SetDigitalOutput
        self.fk = self.create_client(GetPositionFK, "/compute_fk", callback_group=cb)
        self.io = self.create_client(SetDigitalOutput, "/set_digital_output", callback_group=cb)

    def on_joints(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos for j in JOINTS):
            self.joints = np.array([pos[j] for j in JOINTS])
            self.joints_t = time.time()

    def on_overhead(self, msg):
        self.overhead, self.overhead_t = msg, time.time()

    # ---- forward kinematics: joints -> link6 position (x, y, z) in base_link
    def link6_xyz(self, q):
        req = self.GetPositionFK.Request()
        req.header.frame_id = "base_link"
        req.fk_link_names = ["link6"]
        req.robot_state.joint_state.name = JOINTS
        req.robot_state.joint_state.position = [float(v) for v in q]
        res = self.fk.call(req)
        if res is None or res.error_code.val != 1 or not res.pose_stamped:
            return None
        p = res.pose_stamped[0].pose.position
        return np.array([p.x, p.y, p.z])

    # ---- arm commands
    def send_trajectory(self, points, t_rel):
        """points: joint targets; t_rel: seconds from NOW for each point (must be > 0 and increasing)"""
        msg = JointTrajectory()
        msg.joint_names = JOINTS                       # header.stamp = 0 -> start now, replaces the old one
        last = 0.0
        for q, t in zip(points, t_rel):
            t = max(float(t), last + 0.02)             # never negative, never going back in time
            last = t
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            ns = int(round(t * 1e9))
            pt.time_from_start = Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
            msg.points.append(pt)
        self.traj_pub.publish(msg)

    def hold(self):
        if self.joints is not None:
            self.send_trajectory([self.joints.copy()], [0.3])

    # ---- gripper (runs in its own thread, takes GRIP_TIME seconds, like in the demos)
    def _set(self, output, on):
        req = self.SetDigitalOutput.Request()
        req.output.output = output
        req.output.is_on = on
        res = self.io.call(req)
        if res is None or not res.success:
            self.get_logger().error("setting output %d failed" % output)

    def gripper(self, close):
        on, other = (OUT_CLOSE, OUT_OPEN) if close else (OUT_OPEN, OUT_CLOSE)
        self._set(other, False)
        self._set(on, True)
        time.sleep(GRIP_TIME)
        self._set(on, False)


def encode(img_bgr):
    """resize to the recording size and JPEG-encode with the same quality as cv2.imwrite (95)"""
    small = cv2.resize(img_bgr, REC_SIZE)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return buf.tobytes()


def to_absolute(chunk, q_now):
    """RELATIVE policy (--delta): chunk joints are changes from one step to the next.
    Add them up from the joints now: target k = joints now + change 1 + ... + change k. Gripper stays as it is."""
    out = np.array(chunk, dtype=np.float64, copy=True)
    out[:, :6] = np.asarray(q_now)[None, :6] + np.cumsum(out[:, :6], axis=0)
    return out


def interp_plan(plan, times):
    """joint values of the previous plan at the given times (None where the old plan does not reach)"""
    if plan is None:
        return None
    pt, pq = plan
    out = np.full((len(times), 6), np.nan)
    inside = (times >= pt[0]) & (times <= pt[-1])
    for j in range(6):
        out[inside, j] = np.interp(times[inside], pt, pq[:, j])
    return out


def policy_view(jpeg, size):
    """the image exactly as the policy server will see it: decoded, then shrunk with INTER_AREA"""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def show_policy_view(jo, jw, size, n, g_pred, grip_cmd, age_o, age_w):
    o, w = policy_view(jo, size), policy_view(jw, size)
    both = cv2.resize(np.hstack([o, w]), (size[0] * 4, size[1] * 2), interpolation=cv2.INTER_NEAREST)
    txt = "#%d  gripper pred %.2f (cmd %s)  age overhead %.0f ms, wrist %.0f ms   [left: overhead | right: wrist]" % (
        n, g_pred, "close" if grip_cmd > 0.5 else "open", 1000 * age_o, 1000 * age_w)
    cv2.putText(both, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
    cv2.putText(both, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    cv2.imshow("what the policy sees (%dx%d each, shown 2x)" % size, both)
    cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", required=True, choices=GOALS)
    ap.add_argument("--dry", action="store_true", help="predict only, never move the robot")
    ap.add_argument("--step", action="store_true", help="press Enter before each new plan is executed")
    ap.add_argument("--time-scale", type=float, default=2.0,
                    help="2.0 = everything twice as slow as the demos (default, for first tests); 1.0 = demo speed")
    ap.add_argument("--max-step", type=float, default=1.5, help="max joint change per demo step, deg (default 1.5)")
    ap.add_argument("--exec-steps", type=int, default=10, help="actions sent per plan (default 10)")
    ap.add_argument("--blend", type=float, default=0.5, help="weight of the new plan vs the old one (default 0.5)")
    ap.add_argument("--max-time", type=float, default=None,
                    help="stop after this many seconds (default 90, in --step mode 600 because of the waiting)")
    ap.add_argument("--gripper-start", type=float, default=1.0, help="gripper at start: 1 closed (home), 0 open")
    ap.add_argument("--port", type=int, default=6000)
    ap.add_argument("--show", action="store_true",
                    help="window with exactly the two images the policy gets (320x180), updated every cycle")
    ap.add_argument("--no-save", action="store_true", help="do not save the run to policy_runs/")
    ap.add_argument("--delta", action="store_true",
                    help="the policy was trained with --delta-actions: its joint actions are CHANGES, "
                         "added up from the joints now")
    ap.add_argument("--replan-left", type=float, default=0.5,
                    help="continuous mode: make the next plan when the running one has this many s left (default 0.5)")
    ap.add_argument("--max-age", type=float, default=0.5,
                    help="do not plan if an image is older than this (s), default 0.5")
    a = ap.parse_args()
    if a.max_time is None:
        a.max_time = 600.0 if a.step else 90.0
    dt = DT * a.time_scale
    onehot = [1.0 if g == a.goal else 0.0 for g in GOALS]

    save_dir = None
    conn = Client(("localhost", a.port), authkey=b"rebel-act")
    conn.send({"cmd": "info"})
    info = conn.recv()
    print("policy server: %s, chunk %d, images %s, actions %s" % (
        info["policy"], info["chunk_size"], info["image_size"], "RELATIVE (--delta)" if a.delta else "ABSOLUTE"))
    if ("delta" in str(info["policy"])) != a.delta:
        print("!! WARNING: policy name and --delta do not match (%s, --delta %s). Wrong flag = wrong targets!"
              % (info["policy"], "ON" if a.delta else "OFF"))
        input("   Enter = continue anyway, Ctrl-C = stop ")
    conn.send({"cmd": "reset"})
    conn.recv()
    pol_size = tuple(info["image_size"])
    save_dir = None
    if not a.no_save:
        save_dir = os.path.join("policy_runs", time.strftime("%Y%m%d_%H%M%S_") + a.goal)
        os.makedirs(os.path.join(save_dir, "overhead"))
        os.makedirs(os.path.join(save_dir, "wrist"))
        log = open(os.path.join(save_dir, "log.csv"), "w")
        log.write("cycle,t,age_overhead_ms,age_wrist_ms," + ",".join(JOINTS) + ",gripper_cmd,gripper_pred,"
                  "end_x,end_y,end_z,infer_ms\n")
        with open(os.path.join(save_dir, "info.txt"), "w") as f:
            f.write("policy %s\ngoal %s\nargs %s\n" % (info["policy"], a.goal, vars(a)))
        print("saving this run to %s" % save_dir)

    wrist = WristCamera(WRIST_DEVICE)
    # no ROS Ctrl-C handler: Ctrl-C must reach OUR code first, so the final "hold" can still be sent
    # (with the ROS handler, ROS shut down first and the hold failed: "publisher's context is invalid")
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Runner()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()

    t_wait = time.time()
    while node.joints is None or node.overhead is None or wrist.latest()[0] is None:
        if time.time() - t_wait > 10:
            print("no data: joints %s, overhead %s, wrist %s" % (node.joints is not None, node.overhead is not None,
                                                              wrist.latest()[0] is not None))
            return
        time.sleep(0.1)
    if not node.fk.wait_for_service(timeout_sec=5.0):
        print("/compute_fk not available: start MoveIt (move_group) first")
        return
    if not a.dry and not node.io.wait_for_service(timeout_sec=5.0):
        print("/set_digital_output not available")
        return
    xyz = node.link6_xyz(node.joints)
    print("start: joints (deg) %s  link6 %s" % (np.round(deg(node.joints), 1), np.round(xyz, 3)))
    print("mode: %s, time scale %.1f, max step %.1f deg, goal %s" % (
        "DRY (no motion)" if a.dry else ("STEP (Enter per plan)" if a.step else "CONTINUOUS"),
        a.time_scale, a.max_step, a.goal))
    input("Press Enter to start (Ctrl-C stops at any time) ")

    grip_cmd = a.gripper_start
    grip_thread = None
    plan = None
    was_open = False
    (x0, x1), (y0, y1) = CAL_AREA
    t_start = time.time()
    n, reason = 0, "time limit"
    raw_chunks = []
    try:
        while time.time() - t_start < a.max_time:
            # step mode: wait until the last piece of motion has really finished before looking again,
            # otherwise the next plan starts from where the arm WAS and the arm goes back first
            if a.step and plan is not None:
                wait = plan[0][-1] + 0.3 - time.time()
                if wait > 0:
                    time.sleep(wait)
            # continuous mode: let the running plan go on until only --replan-left seconds are left.
            # The beginning of a chunk is its least certain part; replanning all the time meant the arm only
            # ever executed beginnings, and each new plan replaced the last one -> back and forth.
            if not a.step and not a.dry and plan is not None:
                wait = plan[0][-1] - a.replan_left - time.time()
                if wait > 0:
                    time.sleep(wait)
            # 1. observation, only if both images are fresh
            q_now = node.joints.copy()
            q_t = node.joints_t
            over = node.bridge.imgmsg_to_cv2(node.overhead, desired_encoding="bgr8")
            wr, wr_t = wrist.latest()
            t_obs = time.time()
            age_o, age_w, age_j = t_obs - node.overhead_t, t_obs - wr_t, t_obs - q_t
            if age_o > a.max_age or age_w > a.max_age or age_j > 0.2:
                running = plan is not None and time.time() < plan[0][-1]
                if running:
                    # the arm is still executing a good plan: let it go on, just try again a moment later
                    # (a hold here braked the arm hard and pulled it back a little)
                    print("!! data too old: overhead %.0f ms, wrist %.0f ms, joints %.0f ms. Plan continues, retrying."
                          % (1000 * age_o, 1000 * age_w, 1000 * age_j))
                    time.sleep(0.05)
                    continue
                if not a.dry:
                    node.hold()
                plan = None
                print("!! data too old: overhead %.0f ms, wrist %.0f ms, joints %.0f ms. Holding, not planning." % (
                    1000 * age_o, 1000 * age_w, 1000 * age_j))
                time.sleep(0.2)
                continue
            state = [float(v) for v in q_now] + [grip_cmd] + onehot
            jo, jw = encode(over), encode(wr)
            # 2. prediction
            conn.send({"overhead": jo, "wrist": jw, "state": state})
            reply = conn.recv()
            raw = np.array(reply["chunk"])                           # (20, 7) as the policy gave it
            # relative policy: changes -> absolute joint targets, added up from the joints at the photo
            chunk = to_absolute(raw, q_now) if a.delta else raw
            t_now = time.time()
            # diagnosis: where does the RAW chunk start, compared with where the arm is now?
            # first = chunk[0] - joints (deg). Arm driving forward but first < 0 -> the policy plans from BEHIND.
            first = deg(chunk[0, :6] - q_now)
            raw_chunks.append(np.concatenate([[t_obs - t_start], q_now, raw.ravel()]))
            # 3. time of every action; drop the ones already in the past
            times = t_obs + dt * np.arange(1, len(chunk) + 1)
            keep = times > t_now + 0.05
            times, chunk = times[keep], chunk[keep]
            if len(chunk) == 0:
                print("prediction too slow for this time scale, skipping")
                continue
            # 4. blend with the previous plan, then limit the step size from the CURRENT joints
            old = interp_plan(plan, times)
            q_plan = chunk[:, :6].copy()
            if old is not None:
                ok = ~np.isnan(old[:, 0])
                q_plan[ok] = a.blend * q_plan[ok] + (1 - a.blend) * old[ok]
            lim = np.radians(a.max_step)
            prev, t_prev = q_now, t_now
            for i in range(len(q_plan)):
                steps = max((times[i] - t_prev) / dt, 1e-3)
                q_plan[i] = prev + np.clip(q_plan[i] - prev, -lim * steps, lim * steps)
                prev, t_prev = q_plan[i], times[i]
            q_exec, t_exec = q_plan[:a.exec_steps], times[:a.exec_steps]
            # 5. workspace check at the end of the executed part
            end = node.link6_xyz(q_exec[-1])
            if end is None:
                reason = "forward kinematics failed"
                break
            over_board = (x0 - AREA_MARGIN <= end[0] <= x1 + AREA_MARGIN and
                          y0 - AREA_MARGIN <= end[1] <= y1 + AREA_MARGIN)
            if end[2] < MIN_Z:
                reason = "workspace limit: planned link6 too low, at %s" % np.round(end, 3)
                break
            if end[2] < LOW_Z and not over_board:
                reason = "workspace limit: planned link6 low (z < %.2f) outside the board area, at %s" % (
                    LOW_Z, np.round(end, 3))
                break
            g_pred = chunk[0, 6]
            n += 1
            if save_dir:
                with open(os.path.join(save_dir, "overhead", "%05d.jpg" % n), "wb") as f:
                    f.write(jo)
                with open(os.path.join(save_dir, "wrist", "%05d.jpg" % n), "wb") as f:
                    f.write(jw)
                log.write("%d,%.3f,%.0f,%.0f,%s,%.1f,%.3f,%.4f,%.4f,%.4f,%.0f\n" % (
                    n, t_now - t_start, 1000 * age_o, 1000 * age_w, ",".join("%.5f" % v for v in q_now),
                    grip_cmd, g_pred, end[0], end[1], end[2], reply["infer_ms"]))
                log.flush()
            if a.show:
                show_policy_view(jo, jw, pol_size, n, g_pred, grip_cmd, age_o, age_w)
            d = deg(q_exec[-1] - q_now)
            print("#%3d t=%5.1fs infer %4.0f ms | move j1..j6 %s deg | link6 -> %s | gripper %.2f (%s)" % (
                n, t_now - t_start, reply["infer_ms"], " ".join("%+5.1f" % v for v in d),
                np.round(end, 3), g_pred, "close" if grip_cmd > 0.5 else "open"))
            print("      first action vs now (deg) j1 %+5.2f j2 %+5.2f j6 %+5.2f | joints age %3.0f ms" % (
                first[0], first[1], first[5], 1000 * age_j))
            if a.dry:
                time.sleep(0.2)
                continue
            t_rel = t_exec - t_now                         # seconds after the moment of planning
            if a.step:
                input("   Enter = execute this plan ")
                delay = 0.0                                # arm stood still meanwhile: start the plan now
            else:
                delay = time.time() - t_now                # a few ms spent since planning
            # 6. execute
            t_send = np.maximum(t_rel - delay, 0.05)
            t_sent = time.time()
            node.send_trajectory(q_exec, t_send)
            plan = (t_sent + t_send, q_exec)
            # 7. gripper with hysteresis, never while it is still switching
            busy = grip_thread is not None and grip_thread.is_alive()
            if not busy and ((grip_cmd > 0.5 and g_pred < 0.4) or (grip_cmd < 0.5 and g_pred > 0.6)):
                grip_cmd = 1.0 if g_pred > 0.6 else 0.0
                print(">>> gripper %s" % ("CLOSE" if grip_cmd > 0.5 else "OPEN"))
                grip_thread = threading.Thread(target=node.gripper, args=(grip_cmd > 0.5,), daemon=True)
                grip_thread.start()
            # success: the gripper was opened, then closed again, and link6 is lifted above DONE_Z
            if grip_cmd < 0.5:
                was_open = True
            cur = node.link6_xyz(node.joints)
            if grip_thread is not None and grip_thread.is_alive() is False and cur is not None and \
                    getattr(node, "_last_grip_print", None) != grip_cmd:
                node._last_grip_print = grip_cmd
                print("    gripper %s at link6 %s" % ("closed" if grip_cmd > 0.5 else "opened", np.round(cur, 3)))
            if was_open and grip_cmd > 0.5 and not busy and cur is not None and cur[2] > DONE_Z:
                reason = "pick done (gripper closed, link6 at z %.3f)" % cur[2]
                break
    except KeyboardInterrupt:
        reason = "Ctrl-C"
    except Exception as e:
        reason = "error: %r" % e
        raise
    finally:
        if not a.dry:
            try:
                node.hold()
            except Exception as e:                    # never let the stop itself crash
                print("hold failed: %r" % e)
        print("\nstopped: %s, after %d plans in %.1f s" % (reason, n, time.time() - t_start))
        time.sleep(0.5)
        if save_dir:
            log.close()
            if raw_chunks:     # per plan: time, joints now (6), raw chunk 20x7 -> for later analysis
                np.save(os.path.join(save_dir, "raw_chunks.npy"), np.array(raw_chunks))
            print("run saved in %s (images + log.csv)" % save_dir)
        if a.show:
            cv2.destroyAllWindows()
        wrist.close()
        conn.close()
        ex.remove_node(node)          # stop callbacks first, then destroy (avoids "Destroyable" warnings)
        ex.shutdown(timeout_sec=1.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
