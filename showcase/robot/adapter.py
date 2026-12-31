from abc import ABC, abstractmethod


class RobotAdapter(ABC):
    """Local status contract. No transport or motion API."""

    @abstractmethod
    def status(self) -> dict:
        raise NotImplementedError
