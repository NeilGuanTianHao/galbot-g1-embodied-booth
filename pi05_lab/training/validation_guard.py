"""Validation decisions shared by the JAX runner, admission and history replay."""
import math
from collections import deque
from statistics import fmean


def checkpoint_budget(cfg):
    """Union of periodic, possible best and final steps. An early stop replaces final."""
    if cfg.get("retention"):
        from training.rolling import validate
        validate(cfg)
        return cfg["retention"]["maximum"]
    start = (cfg.get("resume") or {}).get("step", 0)
    end, period = cfg["steps"], cfg["save"]
    def count(n):
        return (end - 1) // n - start // n
    total = count(period) + 1
    if cfg.get("save_best"):
        interval = cfg["validation"]
        total += count(interval) - count(math.lcm(period, interval))
    return total


class Guard:
    def __init__(self, cfg, previous=None):
        self.cfg = cfg
        self.train = deque(maxlen=min(100, cfg["validation"]))
        self.last = previous or {}

    def observe(self, step, loss, validation_loss=None, train_eval_loss=None):
        if not math.isfinite(loss):
            raise ValueError("Non-finite training loss")
        self.train.append(loss)
        if validation_loss is None:
            return None
        if not math.isfinite(validation_loss) or not self.train:
            raise ValueError("Invalid validation result")
        value = validation_loss
        train = train_eval_loss if train_eval_loss is not None else fmean(self.train)
        if not math.isfinite(train):
            raise ValueError("Invalid training reference")
        old = self.last
        if step <= old.get("step", 0):
            raise ValueError("Repeated validation step")
        improved = not old or value < old["best_loss"]
        # min_delta controls patience only. Never lose the actual lowest loss.
        monitoring=step>=self.cfg.get("early_start",0)
        reference=old.get("reference")
        if "relative_min_delta" in self.cfg:
            reset=(reference is None or (value<reference and
                    value<=reference*(1-self.cfg["relative_min_delta"])))
        else:
            reset=reference is None or reference-value>self.cfg.get("min_delta",0)
        stale = 0 if reset or not monitoring else old["stale"] + 1
        baseline = train if improved else old["best_train"]
        diverging = (old.get("diverging", 0) + 1 if not improved and
                     value > old["best_loss"] and train < baseline else 0)
        warn = self.cfg.get("warn_patience", 2)
        warning = "overfit" if diverging >= warn else "plateau" if stale >= warn else None
        triggered = (bool(self.cfg.get("early_stopping")) and step < self.cfg["steps"]
                     and stale >= self.cfg.get("patience", 3))
        self.last = dict(step=step, loss=value, train=train,
                         train_source="fixed" if train_eval_loss is not None else "recent",
                         train_count=len(self.train), checks=old.get("checks", 0)+1,
                         best_loss=value if improved else old["best_loss"],
                         best_step=step if improved else old["best_step"],
                         best_train=baseline, improved=improved,
                         monitoring=monitoring,reference=(value if reset else reference) if monitoring else None,
                         stale=stale, diverging=diverging, warning=warning, early_stop=triggered)
        return self.last


def save_reasons(cfg, step, final, decision, manual):
    reasons = []
    if decision and decision["improved"] and cfg.get("save_best"):
        reasons.append("best")
    if step % cfg["save"] == 0:
        reasons.append("periodic")
    if step == final:
        reasons.append("final")
    if manual:
        reasons.append("manual")
    elif decision and decision["early_stop"]:
        reasons.append("early_stop")
    return reasons
