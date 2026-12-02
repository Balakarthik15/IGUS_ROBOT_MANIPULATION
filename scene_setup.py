#!/usr/bin/env python3
"""
Add a virtual CEILING to the MoveIt planning scene, so no planner (OMPL included) can make a path where the
arm stretches up towards the overhead camera. Also refused by IK: /compute_ik avoids collisions, so a goal
whose arm pose would touch the ceiling has no solution.

Run it ONCE after every start of MoveIt (move_group forgets the scene when it stops). ROS environment.

    python3 scene_setup.py                   ceiling at z 0.65 m (robot base frame), checks the current pose
    python3 scene_setup.py --height 0.68     other height
    python3 scene_setup.py --remove          take the ceiling away again
    python3 scene_setup.py --check           only check: is the current robot pose free of the ceiling?

Height: measured in base_link, the robot's own frame (z = 0 at the robot base). The camera is about 0.74 m
above the table; the ceiling must be BELOW the camera (it protects it) and ABOVE every pose the arm needs
(home pose and all pick paths). Look at it in RViz (MotionPlanning > Scene Objects shows it as a flat box).

How it works: a flat box (--size x --size, 2 cm thick) is sent to /apply_planning_scene as a collision object.
From then on MoveIt treats it like a real object: plans and IK solutions that touch it are not allowed.
"""
import argparse
import sys
import time

CEILING_ID = "virtual_ceiling"
BASE = "base_link"
THICK = 0.02


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=float, default=0.65, help="underside of the ceiling, m in base_link (default 0.65)")
    ap.add_argument("--size", type=float, default=1.6, help="width and length of the box (m, default 1.6)")
    ap.add_argument("--remove", action="store_true", help="remove the ceiling")
    ap.add_argument("--check", action="store_true", help="only check the current pose against the scene")
    ap.add_argument("--group", default="igus_rebel_arm")
    a = ap.parse_args()
    if not a.remove and not 0.35 <= a.height <= 1.0:
        print("height %.2f m looks wrong (expected 0.35 .. 1.0 m above the robot base)" % a.height)
        sys.exit(1)

    import rclpy
    from rclpy.node import Node
    from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity
    from moveit_msgs.msg import PlanningScene, CollisionObject
    from shape_msgs.msg import SolidPrimitive
    from geometry_msgs.msg import Pose
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = Node("scene_setup")
    ok = False
    try:
        # ---- add or remove the ceiling
        if not a.check:
            cli = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
            if not cli.wait_for_service(timeout_sec=5.0):
                print("/apply_planning_scene not available. Is MoveIt (move_group) running?")
                return
            co = CollisionObject()
            co.header.frame_id = BASE
            co.id = CEILING_ID
            if a.remove:
                co.operation = CollisionObject.REMOVE
            else:
                box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[a.size, a.size, THICK])
                pose = Pose()
                pose.position.z = a.height + THICK / 2.0       # box centre: its UNDERSIDE is at --height
                pose.orientation.w = 1.0
                co.primitives.append(box)
                co.primitive_poses.append(pose)
                co.operation = CollisionObject.ADD
            scene = PlanningScene(is_diff=True)
            scene.world.collision_objects.append(co)
            fut = cli.call_async(ApplyPlanningScene.Request(scene=scene))
            rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
            res = fut.result()
            if res is None or not res.success:
                print("MoveIt did not accept the change")
                return
            print("ceiling %s" % ("REMOVED" if a.remove else
                                  "ADDED: underside at z %.3f m (base_link), %.1f x %.1f m" % (a.height, a.size, a.size)))
            if a.remove:
                ok = True
                return

        # ---- is the robot's CURRENT pose free? (if not, MoveIt refuses every plan from here)
        box = {}
        node.create_subscription(JointState, "/joint_states", lambda m: box.__setitem__("m", m), 10)
        t0 = time.time()
        while "m" not in box and time.time() - t0 < 5.0:
            rclpy.spin_once(node, timeout_sec=0.1)
        if "m" not in box:
            print("no /joint_states, current pose not checked")
            return
        vcli = node.create_client(GetStateValidity, "/check_state_validity")
        if not vcli.wait_for_service(timeout_sec=5.0):
            print("/check_state_validity not available, current pose not checked")
            return
        req = GetStateValidity.Request()
        req.robot_state.joint_state = box["m"]
        req.group_name = a.group
        fut = vcli.call_async(req)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
        res = fut.result()
        if res is None:
            print("no answer from /check_state_validity")
            return
        if res.valid:
            print("current robot pose: FREE (no contact with the ceiling or anything else)")
            ok = True
        else:
            pairs = sorted({"%s <-> %s" % (c.contact_body_1, c.contact_body_2) for c in res.contacts})
            print("current robot pose: IN COLLISION -> MoveIt will refuse to plan from here!")
            for p in pairs:
                print("   " + p)
            if any(CEILING_ID in p for p in pairs):
                print("The ceiling touches the robot: raise it (--height) or move the arm down first.")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
