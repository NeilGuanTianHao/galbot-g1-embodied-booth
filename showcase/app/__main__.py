import json
import os
import sys

from robot.adapter import RobotAdapter
from robot.mock_robot import MockRobot


def create_robot() -> RobotAdapter:
    if os.getenv("ROBOT_MODE", "mock") != "mock":
        raise ValueError("Only ROBOT_MODE=mock is supported")
    return MockRobot()


def main() -> int:
    try:
        robot = create_robot()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(json.dumps(robot.status(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
