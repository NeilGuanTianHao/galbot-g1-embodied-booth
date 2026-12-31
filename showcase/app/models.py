from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StrictInt


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Product(Input):
    name_en: str = Field(min_length=1, max_length=30)
    name_zh: str = Field(min_length=1, max_length=16)
    description: str = Field(default="", max_length=300)
    enabled: bool = True


class Camera(Input):
    enabled: bool = True
    protocol: Literal["", "WebRTC", "MJPEG", "RTSP Gateway", "Other"] = ""
    endpoint: str = Field(default="", max_length=2048)
    resolution: str = Field(default="", max_length=40)
    fps: str = Field(default="", max_length=40)
    encoding: str = Field(default="", max_length=40)
    clear: bool = False


class Line(Input):
    item_id: Literal["ITEM_01", "ITEM_02", "ITEM_03"]
    quantity: StrictInt = Field(gt=0, le=9007199254740991)


class Scenario(Input):
    interval: float = Field(default=1.5, ge=0.1, le=30)
    failure: Literal["none", "audio", "pick", "place", "camera", "websocket",
                     "parse", "cancel", "robot", "safety", "verify"] = "none"


class Demo(Scenario):
    items: list[Line] = Field(min_length=1)

    def order(self, catalog):
        if any(not catalog[line.item_id]["enabled"] for line in self.items):
            raise ValueError("Disabled item · 订单包含已停用商品")
        total = sum(line.quantity for line in self.items)
        if total > 9007199254740991:
            raise ValueError("Quantity exceeds browser precision")
        if self.failure == "place" and total == 1:
            raise ValueError("Placement requires a multi-item order")
        if self.failure == "verify" and total != 1:
            raise ValueError("Verification demo requires a single item")
        token = uuid4().hex[:10].upper()
        return dict(order_id="ORD-"+token, task_id="TASK-"+token,
                    items=[line.model_dump() for line in self.items],
                    total_quantity=total, customer_position="OPPOSITE_SIDE_OF_TABLE",
                    fulfillment_mode="SINGLE_HANDOVER" if total == 1 else "BASKET_HANDOVER",
                    basket_size=None if total == 1 else "LARGE", status="PENDING")
