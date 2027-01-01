#!/usr/bin/env python3
"""SDK read-only inspection for the three recorded G1 pose variants."""

import argparse
import math
import sys
import time

LEFT_ARM = [2.0011508464813232, -1.4991295337677002, -0.5996183156967163, -1.7019035816192627, -0.001174606615677476, -0.8016733527183533, -0.00021642081264872104]
RIGHT_ARM = [-2.0011508464813232, 1.4991295337677002, 0.5996183156967163, 1.7019035816192627, 0.001174606615677476, 0.8016733527183533, 0.00021642081264872104]
HEAD = [-0.00010, 0.26180]
LEG = [0.63012, 1.93477, 1.26556, 0.01094, -0.00956]
TARGETS = {"left_arm": LEFT_ARM, "right_arm": RIGHT_ARM, "head": HEAD, "leg": LEG}
LOCK_GROUPS = {"both-free": ("head", "leg"), "lock-left": ("head", "leg", "left_arm"), "lock-right": ("head", "leg", "right_arm")}
SPEED = 0.2
TIMEOUT_S = 40.0
TOLERANCE_RAD = 0.02


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=LOCK_GROUPS)
    parser.add_argument("--execute", action="store_true", help="enable real robot movement")
    args = parser.parse_args()
    print(f"variant={args.variant} planned_lock_groups={LOCK_GROUPS[args.variant]}", flush=True)
    from galbot_sdk.g1 import GalbotRobot, ControlStatus

    robot = GalbotRobot()
    try:
        ready = robot.init()
        print(f"init={ready}", flush=True)
        if not ready:
            return 1
        for group, target in TARGETS.items():
            actual = list(robot.get_joint_positions(joint_groups=[group]))
            if len(actual) != len(target) or not all(math.isfinite(float(value)) for value in actual):
                raise RuntimeError(f"{group}: invalid joint positions: {actual}")
            error = max(abs(float(value) - goal) for value, goal in zip(actual, target))
            print(f"{group} actual={actual} target={target} max_error_rad={error:.6f}", flush=True)
        if not args.execute:
            print("READ_ONLY_OK: no motion or lock commands sent", flush=True)
            return 0
        for group in TARGETS:
            status = robot.start_controller(group)
            print(f"start_controller group={group} status={status}", flush=True)
            if status != ControlStatus.SUCCESS:
                raise RuntimeError(f"{group}: controller start failed: {status}")
        for group, target in TARGETS.items():
            for attempt in range(1, 4):
                print(f"move group={group} target={target} attempt={attempt}", flush=True)
                status = robot.set_joint_positions(target, [group], [], True, SPEED, TIMEOUT_S)
                print(f"move group={group} status={status}", flush=True)
                if status == ControlStatus.SUCCESS:
                    break
            else:
                raise RuntimeError(f"{group}: movement failed: {status}")
            time.sleep(0.5)
        for group, target in TARGETS.items():
            actual = list(robot.get_joint_positions(joint_groups=[group]))
            if len(actual) != len(target) or not all(math.isfinite(float(value)) for value in actual):
                raise RuntimeError(f"{group}: invalid readback: {actual}")
            error = max(abs(float(value) - goal) for value, goal in zip(actual, target))
            print(f"verify group={group} actual={actual} max_error_rad={error:.6f}", flush=True)
            if error > TOLERANCE_RAD:
                raise RuntimeError(f"{group}: target not reached")
        for group in LOCK_GROUPS[args.variant]:
            status = robot.stop_controller(group)
            print(f"stop_controller group={group} status={status} physical_lock=unverified", flush=True)
            if status != ControlStatus.SUCCESS:
                raise RuntimeError(f"{group}: controller stop failed: {status}")
        print("POSE_REACHED_CONTROLLER_STOPPED: physical lock and persistence unverified", flush=True)
        return 0
    finally:
        try:
            robot.request_shutdown()
        finally:
            try:
                robot.wait_for_shutdown()
            finally:
                robot.destroy()


if __name__ == "__main__":
    raise SystemExit(main())
