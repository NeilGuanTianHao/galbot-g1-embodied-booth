from .adapter import RobotAdapter


class MockRobot(RobotAdapter):
    def status(self) -> dict:
        return {"mode": "mock", "state": "ready", "connected": False}
