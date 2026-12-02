#!/usr/bin/env python3
"""
Move to a block given by its pixel (and optional yaw), or pick it. Robot moves SLOWLY.

Needs homography_calib.py in the same folder (all calibration values live there).

    python3 goto_block.py U V --dry          only print the targets
    python3 goto_block.py U V --go pre       move above the block
    python3 goto_block.py U V --go grasp     move down to grasp height (gripper untouched)
    python3 goto_block.py U V --go pick      pre-grasp, open, down, close, up
    (planning group defaults to igus_rebel_arm, change with --group)
    python3 goto_block.py --save-home        store the CURRENT robot joints as the home pose (home_pose.json)
    python3 goto_block.py --go-home          move to the stored home pose
    (planning group defaults to igus_rebel_arm, change with --group)
    place_sequence() and go_home() are used by pick_block.py --mode place

Options (defaults in brackets):
    --angle-img DEG     long-side angle of the block in the image (from the detector). If given,
                        the gripper yaw is computed from it. If not, --yaw-deg is used.
    --yaw-deg -4.2      fixed link6 yaw when no --angle-img
    --yaw-offset -8     deg between link6 x and the finger closing direction (GRIPPER_YAW_OFFSET)
    --grasp-z 0.140     link6 z when closing on the block (block on the 3 mm board)
    --pre-height 0.08   pre-grasp = grasp z + this (m)
    --speed 0.075       velocity and acceleration scaling (7.5 %), allowed 0.01 .. 0.2
    --grip-time 3.0     seconds the gripper output stays on
    --no-confirm        pick without pressing Enter before each step
For picking straight from the detector, use pick_block.py.
"""
import argparse
import json
import math
import os
import sys
import time

from homography_calib import pixel_to_base, image_angle_to_base_yaw, fold90, in_area

GRASP_Z = 0.140
# Angle between the link6 x axis and the direction in which the fingers close (deg).
# Measured 28 Oct: gripper closed on a red block (it pushes the block straight), link6 yaw -4.15 deg,
# detector angle -3.5..+4 deg at pixel (495, 529) -> offset 78..86, mean 82.
GRIPPER_YAW_OFFSET = -8
PRE_HEIGHT = 0.080
# Planner. "pilz": PTP for moves to a new x, y (every joint moves in a straight line in joint space,
# so the arm takes the direct way and never swings up towards the camera), LIN for straight
# up/down moves at the same x, y. Falls back to OMPL by itself if Pilz is not loaded in MoveIt.
# "ompl": the old random-sampling planner (RRTConnect), can take detours.
PLANNER = "pilz"
PILZ = "pilz_industrial_motion_planner"
# Every pose goal is first turned into joint angles with /compute_ik, seeded with the CURRENT joints,
# so the target keeps the arm's present configuration (elbow, wrist). Without this, OMPL picks any
# IK solution for the pose, e.g. elbow flipped, and the arm swings up to change configuration.
# A move is refused if a joint would turn more than its limit here (deg, None = no limit):
#   joint1 only turns the whole arm around the base. A big turn is harmless and needed for blocks on the far
#          side (from home, every target with atan2(y, x) above about +18 deg needs more than 100 deg).
#   joint2..5 turning a lot means a DIFFERENT arm configuration (elbow or wrist flipped): the arm would swing
#          up or around to get there. That is what we refuse.
#   joint6 only turns the gripper.
MAX_JUMP_DEG = {"joint1": None, "joint2": 60.0, "joint3": 60.0, "joint4": 45.0, "joint5": 60.0, "joint6": None}


def too_big(start, goal):
    """joints whose change start -> goal (dicts, rad) is above MAX_JUMP_DEG: {name: change in deg}"""
    out = {}
    for n, g in goal.items():
        lim = MAX_JUMP_DEG.get(n)
        d = math.degrees(abs(g - start[n]))
        if lim is not None and d > lim:
            out[n] = d
    return out
SPEED = 0.075
MAX_SPEED = 0.2
GRIP_TIME = 3.0
OUT_CLOSE, OUT_OPEN = 30, 31
BASE, EEF = "base_link", "link6"
HOME_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "home_pose.json")


def down_quat(yaw_deg):
    """link6 straight down, turned by yaw about base z (x y z w). Same as tf2_echo RPY (180, 0, yaw)."""
    a = math.radians(yaw_deg) / 2.0
    return (math.cos(a), math.sin(a), 0.0, 0.0)


def gripper_yaw_deg(u, v, angle_img_deg, offset_deg=0.0):
    """block long side in the image -> link6 yaw so that the fingers close across the short side.
    Checked on the robot: block long side along base +y (image up-down) worked with link6 yaw about 0."""
    long_yaw = image_angle_to_base_yaw(u, v, angle_img_deg)
    return math.degrees(fold90(long_yaw - math.pi / 2 + math.radians(offset_deg)))


class Robot:
    def __init__(self, group, speed, node=None):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.node import Node
        from moveit_msgs.action import MoveGroup
        self.rclpy = rclpy
        self.own = node is None
        if self.own:
            rclpy.init()
            node = Node("goto_block")
        self.node = node
        self.group, self.speed = group, speed
        self.planner = PLANNER
        self.pilz_ok = PLANNER == "pilz"     # set False after the first Pilz failure, then OMPL only
        self.last_xy = None
        self.ik = None
        self.io = None
        # announce every gripper command on /gripper_cmd (1.0 = close, 0.0 = open) so the demo recorder
        # can store it; the robot itself does not use this topic
        from std_msgs.msg import Float32
        self._Float32 = Float32
        self.grip_pub = self.node.create_publisher(Float32, "/gripper_cmd", 10)
        self.cli = ActionClient(self.node, MoveGroup, "/move_action")
        if not self.cli.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("move_group action /move_action not found. Is MoveIt running?")

    def _choose(self, r, kind):
        """set pipeline and planner on a request; kind = 'PTP' or 'LIN'"""
        if self.planner == "pilz" and self.pilz_ok:
            r.pipeline_id, r.planner_id = PILZ, kind
            r.num_planning_attempts = 1
        else:
            r.pipeline_id, r.planner_id = "", ""

    def solve_ik(self, x, y, z, q, seed):
        """joint angles for link6 at (x, y, z, q), starting the search from seed (dict). None if none found."""
        from moveit_msgs.srv import GetPositionIK
        from geometry_msgs.msg import PoseStamped
        if self.ik is None:
            self.ik = self.node.create_client(GetPositionIK, "/compute_ik")
            if not self.ik.wait_for_service(timeout_sec=5.0):
                raise RuntimeError("/compute_ik not available (it comes with move_group)")
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = self.group
        r.ik_link_name = EEF
        r.avoid_collisions = True
        r.timeout.sec, r.timeout.nanosec = 0, 500_000_000
        r.robot_state.joint_state.name = list(seed.keys())
        r.robot_state.joint_state.position = [float(v) for v in seed.values()]
        ps = PoseStamped()
        ps.header.frame_id = BASE
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(x), float(y), float(z)
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
        r.pose_stamped = ps
        fut = self.ik.call_async(req)
        self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=3.0)
        res = fut.result()
        if res is None or res.error_code.val != 1:
            return None
        js = res.solution.joint_state
        return {n: float(p) for n, p in zip(js.name, js.position) if n in seed}

    def best_ik(self, x, y, z, q, seed):
        """IK for exactly the requested yaw (no 180 deg swap: the grip is not symmetric in practice).
        Start guesses: the current joints, joint1 turned towards the target, and joint6 already turned
        by the yaw change (both ways round, and half a turn). Keep the solution with the smallest
        joint motion (joint6 counts half)."""
        yaw_t = 2.0 * math.atan2(q[1], q[0])
        seeds = [dict(seed)]
        # joint1 points (almost exactly) at the target: joint1 = atan2(y, x), checked on this robot
        # (home: atan2 -82.6, joint1 -82.3; red block: atan2 +9.0, joint1 +8.7). Taken the short way round.
        j1t = math.atan2(y, x)
        j1c = seed.get("joint1", 0.0)
        j1t += 2 * math.pi * round((j1c - j1t) / (2 * math.pi))
        s0 = dict(seed); s0["joint1"] = j1t
        seeds.append(s0)
        if self.last_xy is not None:
            d1 = math.atan2(y, x) - math.atan2(self.last_xy[1], self.last_xy[0])
            d1 = (d1 + math.pi) % (2 * math.pi) - math.pi
            s1 = dict(seed); s1["joint1"] = seed.get("joint1", 0.0) + d1
            seeds.append(s1)
        dy = 0.0
        if getattr(self, "last_yaw", None) is not None:
            dy = (yaw_t - self.last_yaw + math.pi) % (2 * math.pi) - math.pi
        for base in list(seeds):
            for k in {dy, -dy, dy + math.pi, dy - math.pi, math.pi, -math.pi}:
                s6 = dict(base); s6["joint6"] = base.get("joint6", 0.0) + k
                seeds.append(s6)
        best, best_cost = None, None
        for sd in seeds:
            sol = self.solve_ik(x, y, z, q, sd)
            if sol is None:
                continue
            cost = sum((0.5 if n == "joint6" else 1.0) * abs(sol[n] - seed[n]) for n in sol)
            if best is None or cost < best_cost:
                best, best_cost = sol, cost
        if best is not None:
            self.last_yaw = yaw_t
        return best

    def move(self, x, y, z, q):
        """link6 to (x, y, z) with orientation q: IK seeded with the current joints, then a joint goal.
        The target keeps the arm's current configuration, so the path stays short and direct."""
        self.wait_still()
        seed = self.read_joints()
        goal_j = self.best_ik(x, y, z, q, seed)
        if goal_j is None:
            print("  IK found no solution for this yaw (tried several start guesses for joint1 and joint6)")
            return False
        big = too_big(seed, goal_j)
        print("  joint change (deg): " + "  ".join("%s %+.0f" % (n.replace("joint", "j"),
              math.degrees(goal_j[n] - seed[n])) for n in sorted(goal_j)))
        if big:
            print("  REFUSED: %s (a configuration change, the arm would swing around). Limits per joint: "
                  "MAX_JUMP_DEG" % ", ".join("%s %.0f deg" % (n, d) for n, d in sorted(big.items())))
            return False
        same_xy = self.last_xy is not None and math.hypot(x - self.last_xy[0], y - self.last_xy[1]) < 0.002
        kind = "LIN" if same_xy else "PTP"
        if kind == "LIN" and self.planner == "pilz" and self.pilz_ok:
            ok = self._move_pose(x, y, z, q, "LIN")      # straight line down/up, only Pilz can do that
            if ok:
                self.last_xy = (x, y)
                return True
        ok = self._joint_goal(goal_j, "PTP")
        if ok:
            self.last_xy = (x, y)
        return ok

    def check_reach(self, x, y, zs, q):
        """BEFORE moving: can the arm reach link6 (x, y) at every height in zs (in this order, e.g. pre-grasp
        then grasp) with orientation q, starting from the current joints, without a configuration change?
        Returns (True, '') or (False, reason). Nothing moves, the robot's memory (last x, y, yaw) is kept."""
        keep = (self.last_xy, getattr(self, "last_yaw", None))
        try:
            seed = self.read_joints()
            for z in zs:
                sol = self.best_ik(x, y, z, q, seed)
                if sol is None:
                    return False, "no IK solution at x %.3f y %.3f z %.3f (out of reach, or in collision)" % (x, y, z)
                big = too_big(seed, sol)
                if big:
                    return False, "z %.3f needs a configuration change (%s)" % (
                        z, ", ".join("%s %.0f deg" % (n, d) for n, d in sorted(big.items())))
                seed = sol
                self.last_xy = (x, y)
            return True, ""
        finally:
            self.last_xy, self.last_yaw = keep

    def _move_pose(self, x, y, z, q, kind):
        from moveit_msgs.action import MoveGroup
        from moveit_msgs.msg import Constraints, PositionConstraint, OrientationConstraint
        from shape_msgs.msg import SolidPrimitive
        from geometry_msgs.msg import Pose
        goal = MoveGroup.Goal()
        r = goal.request
        r.group_name = self.group
        r.num_planning_attempts = 5
        r.allowed_planning_time = 5.0
        r.max_velocity_scaling_factor = self.speed
        r.max_acceleration_scaling_factor = self.speed
        r.start_state.is_diff = True
        r.workspace_parameters.header.frame_id = BASE
        pc = PositionConstraint()
        pc.header.frame_id = BASE
        pc.link_name = EEF
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = float(x), float(y), float(z)
        pose.orientation.w = 1.0
        pc.constraint_region.primitives.append(SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.001]))
        pc.constraint_region.primitive_poses.append(pose)
        pc.weight = 1.0
        oc = OrientationConstraint()
        oc.header.frame_id = BASE
        oc.link_name = EEF
        oc.orientation.x, oc.orientation.y, oc.orientation.z, oc.orientation.w = q
        oc.absolute_x_axis_tolerance = oc.absolute_y_axis_tolerance = oc.absolute_z_axis_tolerance = 0.01
        oc.weight = 1.0
        r.goal_constraints.append(Constraints(position_constraints=[pc], orientation_constraints=[oc]))
        goal.planning_options.plan_only = False
        self._choose(r, kind)
        return self._execute(goal, kind, fallback=False)

    def _send(self, goal):
        fut = self.cli.send_goal_async(goal)
        self.rclpy.spin_until_future_complete(self.node, fut)
        gh = fut.result()
        if not gh.accepted:
            print("  goal rejected")
            return None
        res = gh.get_result_async()
        self.rclpy.spin_until_future_complete(self.node, res)
        return res.result().result.error_code.val

    def wait_still(self, settle=0.3, tol=0.0005, timeout=5.0):
        """Wait until the joints stop moving: no joint changes more than tol (rad) over settle (s).
        A trajectory can report 'done' while the arm still creeps the last bit; the next plan
        starts from the state at that moment, so it must wait for the real stop."""
        from sensor_msgs.msg import JointState
        if not hasattr(self, "_js"):
            self._js = {}
            self.node.create_subscription(JointState, "/joint_states", lambda m: self._js.__setitem__("m", m), 10)
        t0 = time.time()
        last, t_last = None, time.time()
        while time.time() - t0 < timeout:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            m = self._js.get("m")
            if m is None:
                continue
            pos = [p for n, p in zip(m.name, m.position) if n.startswith("joint")]
            if last is None or max(abs(a - b) for a, b in zip(pos, last)) > tol:
                last, t_last = pos, time.time()
            elif time.time() - t_last >= settle:
                return True
        print("  (joints did not settle within %.0f s, continuing)" % timeout)
        return False

    def _execute(self, goal, kind="PTP", fallback=True):
        """send the goal; after a success wait until the arm is really still.
        CONTROL_FAILED (-4, start point deviates from the current state) -> wait and try once more.
        Pilz planning failed (not loaded, LIN not possible) -> plan the same goal once with OMPL."""
        self.wait_still()
        code = self._send(goal)
        if code == -4:
            print("  MoveIt result -4 (CONTROL_FAILED: arm was still moving). Waiting, then retrying once")
            self.wait_still(settle=0.6)
            code = self._send(goal)
        if code not in (1, -4, None) and goal.request.pipeline_id == PILZ:
            print("  Pilz %s could not plan (result %d). See the move_group terminal for the reason;"
                  " using OMPL from now on" % (kind, code))
            self.pilz_ok = False
            if not fallback:
                return False
            goal.request.pipeline_id, goal.request.planner_id = "", ""
            goal.request.num_planning_attempts = 5
            code = self._send(goal)
        if code is None:
            return False
        used = "Pilz %s" % kind if goal.request.pipeline_id == PILZ else "OMPL"
        print("  MoveIt result %d (%s, %s)" % (code, "SUCCESS" if code == 1 else "failed, see move_group terminal",
                                             used))
        if code == 1:
            self.wait_still()
        return code == 1

    def move_joints(self, joints):
        """joints = {name: position (rad)}, e.g. the home pose."""
        self.wait_still()
        ok = self._joint_goal(joints, "PTP")
        self.last_xy = None
        return ok

    def _joint_goal(self, joints, kind):
        """Goal in joint space, same speed limits as move()."""
        from moveit_msgs.action import MoveGroup
        from moveit_msgs.msg import Constraints, JointConstraint
        goal = MoveGroup.Goal()
        r = goal.request
        r.group_name = self.group
        r.num_planning_attempts = 5
        r.allowed_planning_time = 5.0
        r.max_velocity_scaling_factor = self.speed
        r.max_acceleration_scaling_factor = self.speed
        r.start_state.is_diff = True
        c = Constraints()
        for name, pos in joints.items():
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = float(pos)
            jc.tolerance_above = jc.tolerance_below = 0.005
            jc.weight = 1.0
            c.joint_constraints.append(jc)
        r.goal_constraints.append(c)
        goal.planning_options.plan_only = False
        self._choose(r, kind)
        return self._execute(goal, kind)

    def read_joints(self, timeout=5.0):
        """current joint positions from /joint_states (only names starting with 'joint')"""
        from sensor_msgs.msg import JointState
        box = {}
        sub = self.node.create_subscription(JointState, "/joint_states", lambda m: box.__setitem__("m", m), 10)
        t0 = time.time()
        while "m" not in box and time.time() - t0 < timeout:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
        self.node.destroy_subscription(sub)
        if "m" not in box:
            raise RuntimeError("no message on /joint_states")
        m = box["m"]
        return {n: float(p) for n, p in zip(m.name, m.position) if n.startswith("joint")}

    def _set(self, output, on):
        from igus_rebel_msgs.srv import SetDigitalOutput
        if self.io is None:
            self.io = self.node.create_client(SetDigitalOutput, "/set_digital_output")
            if not self.io.wait_for_service(timeout_sec=5.0):
                raise RuntimeError("/set_digital_output not available")
        req = SetDigitalOutput.Request()
        req.output.output = output
        req.output.is_on = on
        fut = self.io.call_async(req)
        self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=5.0)
        res = fut.result()
        if res is None or not res.success:
            raise RuntimeError("setting output %d failed: %s" % (output, getattr(res, "message", "no answer")))

    def gripper(self, close, seconds=GRIP_TIME):
        on, other = (OUT_CLOSE, OUT_OPEN) if close else (OUT_OPEN, OUT_CLOSE)
        self.grip_pub.publish(self._Float32(data=1.0 if close else 0.0))   # tell the recorder first
        self._set(other, False)
        self._set(on, True)
        time.sleep(seconds)
        self._set(on, False)
        print("  gripper %s" % ("closed" if close else "opened"))

    # ---- gripper while the arm moves (no standstill in the demo frames)
    # gripper_start() switches the output on and returns at once; the arm can then move.
    # gripper_finish() waits for the rest of the gripper time and switches the output off.
    # No thread: the service calls happen here, before and after the move, never at the same time.
    def gripper_start(self, close, seconds=GRIP_TIME):
        on, other = (OUT_CLOSE, OUT_OPEN) if close else (OUT_OPEN, OUT_CLOSE)
        self.grip_pub.publish(self._Float32(data=1.0 if close else 0.0))   # tell the recorder first
        self._set(other, False)
        self._set(on, True)
        self._grip_pending = (on, time.time() + seconds, close)
        print("  gripper %s started (runs while the arm moves)" % ("close" if close else "open"))

    def gripper_finish(self):
        p = getattr(self, "_grip_pending", None)
        if p is None:
            return
        on, t_end, close = p
        rest = t_end - time.time()
        if rest > 0:
            print("  waiting %.1f s more for the gripper (the move was shorter than the gripper time)" % rest)
            time.sleep(rest)
        self._set(on, False)
        self._grip_pending = None
        print("  gripper %s" % ("closed" if close else "opened"))

    def shutdown(self):
        if self.own:
            self.node.destroy_node()
            self.rclpy.shutdown()


def step(text, confirm):
    print("\n>> " + text)
    if confirm:
        input("   Enter = do it, Ctrl-C = stop ")


def pick_sequence(rb, x, y, yaw_deg, grasp_z, pre_z, grip_time, confirm, open_first=True):
    """(open while moving to pre-grasp) -> down -> close -> up. Returns True when every step worked.
    The open runs during the travel. The close stays at standstill: the fingers must be at grasp
    height and still when they close, or they hit or miss the block."""
    q = down_quat(yaw_deg)
    if open_first:
        step("1/4 open gripper WHILE moving to pre-grasp (x %.4f y %.4f z %.3f, yaw %.1f deg)"
             % (x, y, pre_z, yaw_deg), confirm)
        rb.gripper_start(False, grip_time)
        ok = rb.move(x, y, pre_z, q)
        rb.gripper_finish()              # fully open before going down, also when the move failed
    else:                                # gripper already open (correction demo): just move
        step("1/4 move to pre-grasp (x %.4f y %.4f z %.3f, yaw %.1f deg)" % (x, y, pre_z, yaw_deg), confirm)
        ok = rb.move(x, y, pre_z, q)
    if not ok:
        return False
    step("2/4 move down to grasp (z %.3f). Check from above that the block is centred." % grasp_z, confirm)
    if not rb.move(x, y, grasp_z, q):
        return False
    step("3/4 close gripper (arm still)", confirm)
    rb.gripper(True, grip_time)
    step("4/4 lift back to pre-grasp (z %.3f)" % pre_z, confirm)
    return rb.move(x, y, pre_z, q)


def place_sequence(rb, x, y, yaw_deg, place_z, pre_z, grip_time, confirm):
    """above the place spot (link6 turned to the place yaw) -> down -> open -> up.
    Call it right after pick_sequence, with the block still in the gripper.
    Returns True when every step worked."""
    q = down_quat(yaw_deg)
    step("1/4 move above the place spot (x %.4f y %.4f z %.3f, yaw %.1f deg)" % (x, y, pre_z, yaw_deg), confirm)
    if not rb.move(x, y, pre_z, q):
        return False
    step("2/4 move down to release height (z %.3f). Check the block is above the spot." % place_z, confirm)
    if not rb.move(x, y, place_z, q):
        return False
    step("3/4 open gripper (release the block)", confirm)
    rb.gripper(False, grip_time)
    step("4/4 lift back up (z %.3f)" % pre_z, confirm)
    return rb.move(x, y, pre_z, q)


def load_home():
    """home joints from home_pose.json, or None when it was never saved"""
    try:
        with open(HOME_FILE) as f:
            return json.load(f)["joints"]
    except (OSError, ValueError, KeyError):
        return None


def save_home(rb):
    joints = rb.read_joints()
    with open(HOME_FILE, "w") as f:
        json.dump({"joints": joints, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    print("home pose saved to %s:" % HOME_FILE)
    for n, p in sorted(joints.items()):
        print("  %s  %8.4f rad  %7.2f deg" % (n, p, math.degrees(p)))


def go_home(rb, grip_time, confirm, close_gripper=True):
    """close the gripper, then move to the stored home pose (joint goal). True when it worked."""
    home = load_home()
    if home is None:
        print("\nno home pose stored: move the robot to home and run  python3 goto_block.py --save-home")
        return False
    step("home: %smove to home (%s)" % ("close gripper WHILE " if close_gripper else "",
                                         ", ".join("%s %.1f" % (n, math.degrees(p)) for n, p in sorted(home.items()))),
         confirm)
    if close_gripper:
        rb.gripper_start(True, grip_time)    # block is already released, so closing on the way is safe
    ok = rb.move_joints(home)
    if close_gripper:
        rb.gripper_finish()
    return ok


def check_args(a):
    global PLANNER
    PLANNER = getattr(a, "planner", PLANNER)
    speed = min(max(a.speed, 0.01), MAX_SPEED)
    if speed != a.speed:
        print("speed limited to %.2f" % speed)
    if a.grasp_z > 1.0:
        print("grasp z %.3f: values are in METRES, e.g. --grasp-z 0.150 (not 150)" % a.grasp_z)
        sys.exit(1)
    if a.grasp_z < 0.10:
        print("grasp z %.3f is below 0.10 m: too low, refusing (the fingers would hit the table)" % a.grasp_z)
        sys.exit(1)
    if a.grasp_z > 0.35 or not 0.0 < a.pre_height <= 0.2:
        print("grasp z %.3f m / pre-height %.3f m look wrong (expected grasp 0.10..0.35, pre-height up to 0.20)"
              % (a.grasp_z, a.pre_height))
        sys.exit(1)
    return speed


def add_common_args(ap):
    ap.add_argument("--group", default="igus_rebel_arm", help="MoveIt planning group (default %(default)s)")
    ap.add_argument("--grasp-z", type=float, default=GRASP_Z)
    ap.add_argument("--pre-height", type=float, default=PRE_HEIGHT)
    ap.add_argument("--speed", type=float, default=SPEED)
    ap.add_argument("--grip-time", type=float, default=GRIP_TIME)
    ap.add_argument("--yaw-offset", type=float, default=GRIPPER_YAW_OFFSET,
                    help="deg between link6 x and the finger closing direction (default %(default)s)")
    ap.add_argument("--planner", choices=["pilz", "ompl"], default=PLANNER,
                    help="pilz = direct PTP travel + straight LIN up/down (default), ompl = old planner")
    ap.add_argument("--dry", action="store_true", help="only print, do not move")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("u", type=float, nargs="?")
    ap.add_argument("v", type=float, nargs="?")
    ap.add_argument("--go", choices=["pre", "grasp", "pick"], default="pre")
    ap.add_argument("--save-home", action="store_true", help="store the current joints as home (home_pose.json)")
    ap.add_argument("--go-home", action="store_true", help="close the gripper and move to the stored home pose")
    ap.add_argument("--angle-img", type=float, default=None)
    ap.add_argument("--yaw-deg", type=float, default=-4.2)
    ap.add_argument("--no-confirm", action="store_true")
    add_common_args(ap)
    a = ap.parse_args()
    speed = check_args(a)

    if a.save_home or a.go_home:
        rb = Robot(a.group, speed)
        ok = False
        try:
            if a.save_home:
                save_home(rb)
                ok = True
            else:
                ok = go_home(rb, a.grip_time, False)     # --go-home: no Enter, go straight
        except KeyboardInterrupt:
            print("\nstopped by user")
        except RuntimeError as exc:
            print("ERROR: %s" % exc)
        finally:
            rb.shutdown()
        sys.exit(0 if ok else 1)
    if a.u is None or a.v is None:
        ap.error("give the block pixel U V (or use --save-home / --go-home)")

    x, y = pixel_to_base(a.u, a.v)
    yaw = gripper_yaw_deg(a.u, a.v, a.angle_img, a.yaw_offset) if a.angle_img is not None else a.yaw_deg
    zg, zp = a.grasp_z, a.grasp_z + a.pre_height
    print("block pixel  : %.1f %.1f" % (a.u, a.v))
    print("link6 x, y   : %.4f  %.4f" % (x, y))
    print("z pre / grasp: %.4f / %.4f" % (zp, zg))
    print("link6 yaw    : %.1f deg%s" % (yaw, " (from image angle %.1f)" % a.angle_img if a.angle_img is not None else ""))
    print("speed        : %.1f %%   mode: %s" % (speed * 100, a.go))
    if not in_area(x, y):
        print("WARNING: target is outside the calibrated area. Check the pixel.")
    if a.dry:
        print("dry run, robot not moved")
        return

    rb = Robot(a.group, speed)
    ok = False
    try:
        if a.go == "pre":
            ok = rb.move(x, y, zp, down_quat(yaw))
        elif a.go == "grasp":
            ok = rb.move(x, y, zg, down_quat(yaw))
        else:
            ok = pick_sequence(rb, x, y, yaw, zg, zp, a.grip_time, not a.no_confirm)
            print("\npick %s" % ("done" if ok else "STOPPED: a motion failed, the robot stays where it is"))
    except KeyboardInterrupt:
        print("\nstopped by user")
    except RuntimeError as exc:
        print("ERROR: %s" % exc)
    finally:
        rb.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
