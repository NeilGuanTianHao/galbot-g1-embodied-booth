import pytest
from pydantic import ValidationError
from app.engine import defaults
from app.models import Demo
from app.mission import idle, MissionManager

CAT = {p["item_id"]:p for p in defaults("items")}


def mission(lines, failure="none"):
    demo = Demo(items=[{"item_id": "ITEM_0"+str(i), "quantity": n} for i,n in lines], failure=failure)
    manager = MissionManager(idle())
    manager.begin(demo, demo.order(CAT))
    return manager


def run(manager):
    m = manager.state
    steps = []
    while m["status"] == "RUNNING":
        event = manager.advance(CAT)
        steps.append((event,m.copy()))
        assert m["remaining"]+m["completed"] == m["order"]["total_quantity"]
        assert len(steps) < 200
    return steps


@pytest.mark.parametrize("lines", [[(1,1)],[(2,1)],[(1,2)],[(1,2),(2,1)],[(1,1),(3,2)],[(3,1),(2,1),(1,1),(3,2)]])
def test_exact_sequence(lines):
    manager = mission(lines)
    steps = run(manager)
    expected = ["ITEM_0"+str(i) for i,n in lines for _ in range(n)]
    assert [m["current"] for e,m in steps if e=="ITEM_PICK_STARTED"] == expected
    order = manager.state["order"]
    assert order["customer_position"] == "OPPOSITE_SIDE_OF_TABLE"
    assert all(not m["delivered"] for e,m in steps[:-1])
    assert manager.state["delivered"] and manager.state["completed"] == len(expected)
    events = [e for e,m in steps][11:]
    if len(expected)==1:
        assert order["basket_size"] is None
        assert events == ["ITEM_PICK_STARTED","ITEM_PICKED","HANDOVER_STARTED","ITEM_DELIVERED"]
        assert not steps[-2][1]["completed"]
    else:
        assert order["basket_size"]=="LARGE"
        assert events == ["ITEM_PICK_STARTED","ITEM_PICKED","PLACE_STARTED","ITEM_PLACED","RETURN_COMPLETED"]*len(expected)+["BASKET_HANDOVER_STARTED","BASKET_DELIVERED"]
        assert steps[-3][1]["remaining"]==0
        assert [m["completed"] for e,m in steps if e=="ITEM_PLACED"]==list(range(1,len(expected)+1))


@pytest.mark.parametrize("fault", ["pick","place","websocket","audio","safety","robot","parse","cancel"])
def test_freeze(fault):
    mgr=mission([(3,2)],fault)
    run(mgr)
    assert mgr.state["completed"] == int(fault in ("pick","place"))
    with pytest.raises(ValueError):
        mgr.advance(CAT)
    if fault=="cancel":
        with pytest.raises(ValueError):
            mgr.resume()
    else:
        mgr.resume()
        run(mgr)
        assert mgr.state["completed"]==2 and mgr.state["delivered"]


@pytest.mark.parametrize("qty",[0,-1,True,1.2,"1",None])
def test_bad_quantity(qty):
    with pytest.raises(ValidationError):
        mission([(1,qty)])


def test_restart_after_success():
    mgr=mission([(1,2)])
    while not mgr.state["completed"]:
        mgr.advance(CAT)
    mgr.interrupt("restart")
    mgr.resume()
    run(mgr)
    assert mgr.state["completed"]==2
