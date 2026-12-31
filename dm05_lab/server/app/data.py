from pathlib import Path
import json, io, hashlib, re
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from functools import lru_cache

R = Path("/runs")
CAM = ["head_left", "left_hand", "right_hand"]
NAMES = [f"left_arm_joint{i}.position" for i in range(1, 8)] + [
    "left_gripper_joint1.position"
]


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def write(p, d):
    f = p.with_suffix(".tmp")
    f.write_text(json.dumps(d, ensure_ascii=False, allow_nan=False))
    f.replace(p)


def health():
    return read(Path("/catalog/health.json"), dict(ts=0, datasets=[], gpu=[], busy=[]))


def dataset(key):
    need(re.fullmatch("[0-9a-f]{32}", key), "无效版本")
    d = next((v for v in health()["datasets"] if v["id"] == key), None)
    need(d, "版本未发布或契约未确认")
    p = Path("/datasets") / key
    k = d["contract"]
    need(
        k["views"] == dict(zip(["base", "left", "right"], CAM))
        and k["axes"] == dict(state=list(range(8)), actions=list(range(8))),
        "视角或轴掩码不匹配",
    )
    q = read(p / "quality.json")
    s = q["source"]
    need(
        s["fps"] == 30
        and s["build"] == key
        and not s.get("fixture")
        and all(k[x] == s[x] == NAMES for x in ("state_names", "action_names")),
        "非 G1 30 Hz 左臂契约",
    )
    eps = q["episodes"]
    groups = []
    for split in ["train", "validation"]:
        rows = [e for e in eps if e["split"] == split]
        need(
            rows and all(e["length"] >= 50 and e["task"].strip() for e in rows),
            "缺少完整窗口或指令",
        )
        groups.append({e["origin"] for e in rows})
        d[split] = len(rows)
        d[split + "_windows"] = sum(e["length"] - 49 for e in rows)
    test = [x for x in eps if x["split"] == "test"]
    d["test"] = len(test)
    need(
        not groups[0] & groups[1]
        and not ({x["origin"] for x in test} & (groups[0] | groups[1]))
        and d["train"] + d["validation"] + len(test) == len(eps),
        "划分冲突",
    )
    d["fingerprint"] = hashlib.sha256(
        json.dumps([k, q], sort_keys=True).encode()
    ).hexdigest()
    d["frames"] = sum(e["length"] for e in eps)
    d["tasks"] = sorted({e["task"] for e in eps})
    return d, eps, p


@lru_cache(maxsize=4)
def table(p, i):
    return pq.read_table(
        p / "lerobot/data/chunk-000" / f"episode_{i:06d}.parquet",
        columns=CAM + ["frame_index", "episode_index"],
    )


def image(p, i, j, c):
    t = table(p, i)
    need(
        0 <= j < len(t)
        and t["frame_index"][j].as_py() == j
        and t["episode_index"][j].as_py() == i,
        "帧号不一致",
    )
    return t[CAM[c]][j].as_py()["bytes"]


def rgb(p, i, j, c):
    return Image.open(io.BytesIO(image(p, i, j, c))).convert("RGB")


def prepare(d, eps, p, cfg, scores):
    arrays = []
    train = []
    valid = []
    for i, e in enumerate(eps):
        with np.load(p / f"ep{i}.npz", allow_pickle=False) as z:
            a = {k: z[k].astype(np.float32) for k in ("state", "actions")}
            need(
                all(
                    v.shape == (e["length"], 8) and np.isfinite(v).all()
                    for v in a.values()
                ),
                f"EP {i} 数值或维度异常",
            )
        arrays.append(a)
        if e["split"] == "train":
            train.append(i)
        if e["split"] == "validation":
            valid.append(i)
    stats = {}
    for k, key in [("state", "state"), ("actions", "action")]:
        x = np.concatenate([arrays[i][k] for i in train])
        lo, hi = np.quantile(x, [0.01, 0.99], axis=0)
        bad = hi - lo < 1e-5
        lo[bad] = x[:, bad].mean(0) - 0.5
        hi[bad] = lo[bad] + 1
        stats[key] = dict(
            mean=x.mean(0).tolist(),
            std=x.std(0).tolist(),
            q01=lo.tolist(),
            q99=hi.tolist(),
            min=x.min(0).tolist(),
            max=x.max(0).tolist(),
        )
    keys = []
    weights = []
    values = {}
    for i in train:
        e = eps[i]
        n = e["length"] - 49
        keys.extend((i, j) for j in range(n))
        # A discounted terminal return supplies an offline Monte Carlo target.
        reward = scores.get(str(i))
        if cfg["reward"] == "manual":
            if reward is None:
                weights.extend([0.0] * n)
                continue
        else:
            reward = float(e["success"] is True)
        v = reward * np.power(cfg["gamma"], np.arange(n - 1, -1, -1) / 30.0)
        values[i] = [float(v[0]), float(v[-1])]
        weights.extend(
            np.exp(cfg["beta"] * (v - 1)) if cfg["reward"] != "off" else np.ones(n)
        )
    if cfg["reward"] == "advantage":
        # Fit a ridge state-value baseline on training windows only. Cross-fit by episode.
        X = np.asarray([arrays[i]["state"][j] for i, j in keys], dtype=float)
        X = (X - X.mean(0)) / (X.std(0) + 1e-5)
        X = np.column_stack([np.ones(len(X)), X, X * X])
        y = np.array(
            [
                float(eps[i]["success"] is True)
                * cfg["gamma"] ** ((eps[i]["length"] - 50 - j) / 30.0)
                for i, j in keys
            ]
        )
        fold = {
            origin: n % 3
            for n, origin in enumerate(sorted({eps[i]["origin"] for i in train}))
        }
        need(len(fold) >= 3, "优势采样至少需要三个独立来源")
        f = np.array([fold[eps[i]["origin"]] for i, j in keys])
        pred = np.zeros_like(y)
        for k in range(3):
            a = X[f != k]
            w = np.linalg.solve(a.T @ a + np.eye(X.shape[1]), a.T @ y[f != k])
            pred[f == k] = X[f == k] @ w
        adv = y - pred.clip(0, 1)
        weights = np.exp(np.clip(cfg["beta"] * adv, -2, 2))
        values["value_fit"] = {
            "mae": float(abs(adv).mean()),
            "mean_return": float(y.mean()),
            "folds": 3,
        }
    weights = np.asarray(weights, dtype=float)
    need(weights.sum() > 0, "请先给训练轨迹评分")
    weights /= weights.sum()
    return arrays, stats, keys, weights, valid, values
