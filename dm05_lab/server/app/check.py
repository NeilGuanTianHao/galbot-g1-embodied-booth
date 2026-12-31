import tempfile, sys
from engine import *

torch.set_num_threads(6)
with tempfile.TemporaryDirectory() as temp:
    r = Path(temp)
    d, eps, p = dataset(health()["datasets"][0]["id"])
    c = dict(
        dataset=d["id"],
        mode="lora",
        rank=8,
        flow=2,
        base=sys.argv[1],
        seed=42,
        lr=0.0001,
        batch=1,
        warmup=0,
        reward="advantage",
        gamma=0.92,
        beta=3,
    )
    write(r / "spec.json", dict(config=c, fingerprint=d["fingerprint"], scores={}))
    e = Engine(r, "cpu")
    print("batch", [(k, tuple(v.shape)) for k, v in e.batch(0, 65).items()])
    if "input" in sys.argv:
        sys.exit()
    e.build()
    print("update", e.update(1))
    print("validation", e.validate(1))
    e.save(1, 1.0, 0, True)
    print("restore", e.restore(r / "step-1"))
