"""SDK object round trip only. No robot instance, controller or command publication."""
from pathlib import Path
import json
import math
import sys

from galbot_sdk.g1 import JointCommand, Trajectory, TrajectoryPoint


def check(values, names):
    if names != [f"left_arm_joint{i}" for i in range(1,8)]+["left_gripper_joint1"]:
        raise ValueError("Unexpected G1 joint names")
    if len(values)!=50 or any(len(v)!=8 or not all(map(math.isfinite,v)) for v in values):
        raise ValueError("Invalid preview")
    if any(not 0<=v[7]<=100 for v in values):
        raise ValueError("Invalid gripper preview")
    # Keep tool output separate. This checks the seven-axis packet layout only.
    trajectory = Trajectory()
    trajectory.joint_names = names[:7]
    points=[]
    for i,row in enumerate(values):
        point=TrajectoryPoint()
        point.time_from_start_second=(i+1)/30
        commands=[]
        for x in row[:7]:
            item=JointCommand()
            item.position=float(x)
            commands.append(item)
        point.joint_command_vec=commands
        points.append(point)
    trajectory.points=points
    if list(trajectory.joint_names)!=names[:7] or len(trajectory.points)!=50:
        raise ValueError("SDK shape mismatch")
    for i,point in enumerate(trajectory.points):
        args=[a.position for a in point.joint_command_vec]
        if args!=values[i][:7] or abs(point.time_from_start_second-(i+1)/30)>1e-7:
            raise ValueError("SDK value mismatch")
    # Do not expose an executable object to callers.
    return len(points)


if __name__=="__main__":
    report=json.loads(Path(sys.argv[1]).read_text().splitlines()[-1])
    if report["control"] is not False or report["model"]!="G1":
        raise ValueError("Unexpected readback")
    count=0
    for folder in sys.argv[2:]:
        p=Path(folder)
        for file in p.glob("[0-9]*.json"):
            g=json.loads(file.read_text())["guard"]
            if g["execution_allowed"] is not False:
                raise ValueError("Only blocked diagnostic data permitted")
            count+=check(g["values"],report["joints"])
    if count==0:
        raise ValueError("No preview")
    print(json.dumps(dict(points=count,windows=count//50,axes=7,execution=False)))
