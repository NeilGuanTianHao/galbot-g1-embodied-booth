import json
import socket

import pytest

from app.__main__ import create_robot, main
from robot.adapter import RobotAdapter
from robot.mock_robot import MockRobot


@pytest.mark.parametrize("mode", [None, "mock"])
def test_offline(monkeypatch, capsys, mode):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    if mode is None:
        monkeypatch.delenv("ROBOT_MODE", raising=False)
    else:
        monkeypatch.setenv("ROBOT_MODE", mode)
    assert isinstance(create_robot(), (RobotAdapter,))
    assert isinstance(create_robot(), MockRobot)
    assert main() == 0
    assert json.loads(capsys.readouterr().out) == {
        "mode": "mock", "connected": False, "state": "ready"
    }


@pytest.mark.parametrize("mode", ["real", "sim", "", "MOCK", " mock"])
def test_refuse_unknown_mode(monkeypatch, capsys, mode):
    monkeypatch.setenv("ROBOT_MODE", mode)
    with pytest.raises(ValueError):
        create_robot()
    assert main() == 2
    assert not capsys.readouterr().out
