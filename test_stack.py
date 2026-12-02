#!/usr/bin/env python3
"""
Stacking test: pick block A and place it at the place spot, then pick block B and set it
on top of A, and push B down so the studs engage. Then gripper closed and home.

Two ways to push (--method):
  tap  (default)  release B resting on A's studs, lift, CLOSE the empty gripper, and push B down
                  with the closed fingertips. The force goes straight into the block.
  hold            the old way: push while B is still held. The force only gets through the grip
                  friction, so B can slide up between the pads instead of going down.

Uses the same pick, place, yaw, heights and safety checks as pick_block.py / goto_block.py.
Needs in the same folder: homography_calib.py, goto_block.py, pick_block.py.
Detector running, robot arm OUT of the camera view at the start (both blocks are read once).

    python3 test_stack.py --first red --second yellow                  pause before every step
    python3 test_stack.py --first red --second yellow --place-yaw -150
    python3 test_stack.py --first-id 0 --second-id 3 --step direct
    python3 test_stack.py --first red --second yellow --dry            only print, no motion

Heights (link6 z, m):
    block A released at   place z = grasp z + 0.003                  (same as pick_block.py)
    stack z = grasp z + --block-h (0.019) = link6 z with B fully seated on A
          (B sits in the gripper exactly as when it was picked at grasp z from the board)
    B is set down at stack z + stud height + --rest-offset (-0.001), so it already touches A's studs
    tap:  B released at stack z + --stud-h (0.0045), resting on A's studs
          closed fingertips touch B's studs at  link6 = TIP_BELOW_LINK6 + board + 2 block heights + stud
          approach 10 mm above the unseated touch height, then push slowly to the seated touch
          height - --press (0.001)
    hold: approach stack z + --approach, push to stack z - --press (max 6 mm)
Offset stack (B shifted along the block's long axis, e.g. one stud row = 16 mm on a Duplo 2x4):
    --shift 0.016     B's centre moves this far along the long axis of the placed block
                      (negative = the other end). The long axis comes from the place yaw:
                      long axis = place yaw + 90 - GRIPPER_YAW_OFFSET (the pads close along it)
    --shift-xy DX DY  extra shift in base_link x, y (m), if you prefer to give it directly
Place spot and place yaw: same options as pick_block.py (--place-u, --place-v, --place-angle, --place-yaw).
"""
import argparse
import math
import sys

from homography_calib import pixel_to_base, in_area
from goto_block import (Robot, pick_sequence, place_sequence, go_home, load_home, gripper_yaw_deg,
                        down_quat, step, add_common_args, check_args)
from pick_block import read_detections, PLACE_U, PLACE_V, PLACE_ANGLE

BLOCK_H = 0.019        # height added for the second block (m)
STUD_H = 0.0045        # stud height of the bricks (m), measure yours with the calliper
BOARD = 0.003          # board under the blocks (m)
# closed fingertips below link6 (m): measured 27 Oct, link6 z 0.126 with the fingers closed put the
# tips about 4 mm above the table -> tips are 0.122 m below link6 in base_link z (table at 0 here).
# If the tap stops short or hits early, correct this one number (pause mode, look from the side).
TIP_BELOW_LINK6 = 0.122
PRESS = 0.001          # extra push below the seated height (m)
APPROACH = 0.010       # slow-down point above the stack height (m)
PRESS_SPEED = 0.02     # velocity scaling for the last approach and the press
PLACE_YAW = -150


def choose(blocks, color, bid, label):
    if color:
        cand = [b for b in blocks if b["name"] == color.lower()]
        if not cand:
            raise RuntimeError("no %s block found for %s" % (color, label))
        return max(cand, key=lambda b: b["conf"])
    if bid is not None:
        cand = [b for b in blocks if b["id"] == bid]
        if not cand:
            raise RuntimeError("no block with id %d for %s" % (bid, label))
        return cand[0]
    s = input("id of the %s block (Enter = cancel): " % label).strip()
    cand = [b for b in blocks if str(b["id"]) == s]
    if not cand:
        raise RuntimeError("no block chosen for %s" % label)
    return cand[0]


def stack_sequence(rb, x, y, yaw_deg, stack_z, press, approach, pre_z, speed, press_speed, grip_time, confirm):
    """block B in the gripper: above the stack -> down to just above -> slow press -> open -> up"""
    q = down_quat(yaw_deg)
    step("1/5 move above the stack (x %.4f y %.4f z %.3f, yaw %.1f deg)" % (x, y, pre_z, yaw_deg), confirm)
    if not rb.move(x, y, pre_z, q):
        return False
    step("2/5 down to %.0f mm above the stack height (z %.3f). Check that B is right above A."
         % (approach * 1000, stack_z + approach), confirm)
    if not rb.move(x, y, stack_z + approach, q):
        return False
    step("3/5 slow press down to z %.3f (stack height - %.1f mm, speed %.0f %%)"
         % (stack_z - press, press * 1000, press_speed * 100), confirm)
    rb.speed = press_speed
    ok = rb.move(x, y, stack_z - press, q)
    rb.speed = speed
    if not ok:
        return False
    step("4/5 open gripper (release B)", confirm)
    rb.gripper(False, grip_time)
    step("5/5 lift up (z %.3f)" % pre_z, confirm)
    return rb.move(x, y, pre_z, q)


def tap_sequence(rb, x, y, yaw_deg, stack_z, stud_h, block_h, press, pre_z, speed, press_speed, grip_time, confirm,
                 rest_offset=-0.001):
    """B in the gripper: set it on A's studs, open, lift, close, push B down with the closed fingertips"""
    q = down_quat(yaw_deg)
    rest_z = stack_z + stud_h + rest_offset                    # B resting on the studs, not yet seated
    touch_seated = TIP_BELOW_LINK6 + BOARD + 2 * block_h + stud_h   # tips on B's studs when B is seated
    touch_now = touch_seated + stud_h                          # same, B still resting on the studs
    step("1/7 move above the stack (x %.4f y %.4f z %.3f, yaw %.1f deg)" % (x, y, pre_z, yaw_deg), confirm)
    if not rb.move(x, y, pre_z, q):
        return False
    step("2/7 lower B onto A's studs (z %.3f). Check from the side that B is right above A." % rest_z, confirm)
    rb.speed = max(press_speed, min(speed, 0.04))
    ok = rb.move(x, y, rest_z, q)
    rb.speed = speed
    if not ok:
        return False
    step("3/7 open gripper (B stays on the studs)", confirm)
    rb.gripper(False, grip_time)
    step("4/7 lift 30 mm (z %.3f)" % (rest_z + 0.030), confirm)
    if not rb.move(x, y, rest_z + 0.030, q):
        return False
    step("5/7 close gripper (empty)", confirm)
    rb.gripper(True, grip_time)
    step("6/7 down to 10 mm above B (z %.3f), then slow push to z %.3f (speed %.0f %%). "
         "At the first stop the tips should hover about 1 cm above B." % (touch_now + 0.010, touch_seated - press,
                                                                           press_speed * 100), confirm)
    if not rb.move(x, y, touch_now + 0.010, q):
        return False
    rb.speed = press_speed
    ok = rb.move(x, y, touch_seated - press, q)
    rb.speed = speed
    if not ok:
        return False
    step("7/7 lift up (z %.3f)" % pre_z, confirm)
    return rb.move(x, y, pre_z, q)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g1 = ap.add_mutually_exclusive_group()
    g1.add_argument("--first", help="colour of the bottom block A")
    g1.add_argument("--first-id", type=int)
    g2 = ap.add_mutually_exclusive_group()
    g2.add_argument("--second", help="colour of the top block B")
    g2.add_argument("--second-id", type=int)
    ap.add_argument("--step", choices=["pause", "direct"], default="direct")
    ap.add_argument("--place-u", type=float, default=PLACE_U)
    ap.add_argument("--place-v", type=float, default=PLACE_V)
    ap.add_argument("--place-angle", type=float, default=PLACE_ANGLE)
    ap.add_argument("--place-yaw", type=float, default=PLACE_YAW, help="link6 yaw at the place (deg), overrides --place-angle")
    ap.add_argument("--place-z", type=float, default=None, help="link6 z at release of A (default grasp z + 0.003)")
    ap.add_argument("--block-h", type=float, default=BLOCK_H, help="height added for B (default %(default)s m)")
    ap.add_argument("--method", choices=["tap", "hold"], default="tap",
                    help="tap = push B with the closed empty gripper (default), hold = push while holding B")
    ap.add_argument("--stud-h", type=float, default=STUD_H, help="stud height (default %(default)s m)")
    ap.add_argument("--rest-offset", type=float, default=-0.001,
                    help="where B is let go, relative to resting on A's studs (m); more negative = lower "
                         "(default %(default)s)")
    ap.add_argument("--press", type=float, default=PRESS,
                    help="extra push below the seated height (default %(default)s m; hold mode used 0.002)")
    ap.add_argument("--approach", type=float, default=APPROACH)
    ap.add_argument("--press-speed", type=float, default=PRESS_SPEED)
    ap.add_argument("--no-home", action="store_true")
    ap.add_argument("--shift", type=float, default=0,
                    help="move B along the block long axis (m), e.g. 0.016 = one stud row; negative = other end")
    ap.add_argument("--shift-xy", type=float, nargs=2, default=[0.0, 0.0], metavar=("DX", "DY"),
                    help="extra shift of B in base_link x, y (m)")
    ap.add_argument("--topic", default="/detector/detections")
    ap.add_argument("--min-conf", type=float, default=0.5)
    ap.add_argument("--timeout", type=float, default=5.0)
    add_common_args(ap)
    a = ap.parse_args()
    speed = check_args(a)
    confirm = a.step == "pause"
    if not 0.0 <= a.press <= 0.006:
        print("--press %.3f m: keep it between 0 and 0.006 m" % a.press)
        sys.exit(1)
    if not 0.010 <= a.block_h <= 0.030:
        print("--block-h %.3f m looks wrong (expected about 0.019)" % a.block_h)
        sys.exit(1)
    press_speed = min(max(a.press_speed, 0.01), speed)

    import rclpy
    from rclpy.node import Node
    rclpy.init()
    node = Node("test_stack")
    ok = False
    try:
        det = read_detections(node, a.topic, a.timeout)
        if det is None:
            print("no detections on %s. Is detector_node running?" % a.topic)
            return
        blocks = [b for b in det["blocks"] if b["conf"] >= a.min_conf]
        print("id  class       conf   pixel u, v       angle   ->  x, y (m)           gripper yaw")
        for b in blocks:
            b["x"], b["y"] = pixel_to_base(b["u"], b["v"])
            b["yaw"] = gripper_yaw_deg(b["u"], b["v"], b["angle_img"], a.yaw_offset)
            print("%2d  %-10s  %.2f   %6.1f, %6.1f   %+6.1f   ->  %.4f, %+.4f   %+6.1f deg" % (
                b["id"], b["name"], b["conf"], b["u"], b["v"], b["angle_img"], b["x"], b["y"], b["yaw"]))
        A = choose(blocks, a.first, a.first_id, "bottom (A)")
        B = choose(blocks, a.second, a.second_id, "top (B)")
        if A is B:
            print("A and B are the same block")
            return
        for blk, lbl in ((A, "A"), (B, "B")):
            if not in_area(blk["x"], blk["y"]):
                print("block %s is outside the calibrated area, not starting" % lbl)
                return

        zg, zp = a.grasp_z, a.grasp_z + a.pre_height
        px, py = pixel_to_base(a.place_u, a.place_v)
        pyaw = a.place_yaw if a.place_yaw is not None else gripper_yaw_deg(a.place_u, a.place_v, a.place_angle,
                                                                           a.yaw_offset)
        pz = a.place_z if a.place_z is not None else zg + 0.003
        sz = zg + a.block_h          # B is held as it was picked at grasp z, so its bottom is at the board then
        if abs(a.shift) > 0.040 or max(abs(v) for v in a.shift_xy) > 0.040:
            print("shift larger than 40 mm: B would hardly sit on A, refusing")
            return
        long_axis = math.radians(pyaw + 90.0 - a.yaw_offset)      # direction the pads close = block long axis
        bx = px + a.shift * math.cos(long_axis) + a.shift_xy[0]
        by = py + a.shift * math.sin(long_axis) + a.shift_xy[1]
        if not in_area(px, py):
            print("note: place spot is outside the calibrated area (allowed, as in pick_block.py)")
        print("\nA  #%d %-9s pick x %.4f y %+.4f yaw %+.1f  -> place x %.4f y %+.4f yaw %+.1f, release z %.3f"
              % (A["id"], A["name"], A["x"], A["y"], A["yaw"], px, py, pyaw, pz))
        if a.method == "hold":
            print("B  #%d %-9s pick x %.4f y %+.4f yaw %+.1f  -> HOLD: approach z %.3f, press to z %.3f"
                  " (stack z %.3f - %.1f mm), press speed %.0f %%"
                  % (B["id"], B["name"], B["x"], B["y"], B["yaw"], sz + a.approach, sz - a.press, sz,
                     a.press * 1000, press_speed * 100))
        else:
            ts = TIP_BELOW_LINK6 + BOARD + 2 * a.block_h + a.stud_h
            print("B  stacked at x %.4f y %+.4f (shift %.1f mm along the long axis at %.1f deg, + (%.1f, %.1f) mm in x, y)"
                  % (bx, by, a.shift * 1000, math.degrees(long_axis), a.shift_xy[0] * 1000, a.shift_xy[1] * 1000))
            print("B  #%d %-9s pick x %.4f y %+.4f yaw %+.1f  -> TAP: set on studs at z %.3f, open, lift, close,"
                  " push with closed tips from z %.3f to z %.3f, press speed %.0f %%"
                  % (B["id"], B["name"], B["x"], B["y"], B["yaw"], sz + a.stud_h + a.rest_offset, ts + a.stud_h + 0.010,
                     ts - a.press, press_speed * 100))
        print("then: %s" % ("home with gripper closed" if not a.no_home and load_home() is not None
                            else "no home move" if a.no_home else "no home stored (goto_block.py --save-home)"))
        if a.dry:
            print("dry run, robot not moved")
            ok = True
            return

        rb = Robot(a.group, speed, node=node)
        print("\n===== block A: pick")
        ok = pick_sequence(rb, A["x"], A["y"], A["yaw"], zg, zp, a.grip_time, confirm)
        if ok:
            print("\n===== block A: place")
            ok = place_sequence(rb, px, py, pyaw, pz, pz + a.pre_height, a.grip_time, confirm)
        if ok:
            print("\n===== block B: pick")
            ok = pick_sequence(rb, B["x"], B["y"], B["yaw"], zg, zp, a.grip_time, confirm)
        if ok:
            print("\n===== block B: stack on A")
            if a.method == "hold":
                ok = stack_sequence(rb, bx, by, pyaw, sz, a.press, a.approach, sz + a.pre_height, speed,
                                    press_speed, a.grip_time, confirm)
            else:
                ok = tap_sequence(rb, bx, by, pyaw, sz, a.stud_h, a.block_h, a.press, sz + a.pre_height, speed,
                                  press_speed, a.grip_time, confirm, a.rest_offset)
        if ok and not a.no_home:
            print("\n===== home")
            ok = go_home(rb, a.grip_time, confirm, close_gripper=(a.method == "hold"))
        print("\nstack test %s" % ("done" if ok else "STOPPED: a step failed, the robot stays where it is"))
    except KeyboardInterrupt:
        print("\nstopped by user")
    except RuntimeError as exc:
        print("ERROR: %s" % exc)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
