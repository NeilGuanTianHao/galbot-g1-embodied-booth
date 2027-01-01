"""GRASP Full EMA inference and supervised feedback loop for G1 blue cow."""
import hashlib
import fcntl
import time
import numpy as np
from backend.core import D, EX, PRO, db, get, read, shadow_busy
from backend.mcap_rules import CAMERAS
from training.g1_control import Controller, GalbotPort, PROMPT, check
from training.g1_preview import Preview
from training.put_guard import sdk_state

JOB="d4bb2a482c0e42a3819363ad500ea15b"
DATASET="ecf2285b8d874d6492d266fd9589fa22"
STEP=59211


class BlueCow:
    """Warm before engaging any controller. A prediction is valid only for its source frame."""
    def __init__(self):
        import jax
        from openpi.models import model
        from openpi.shared.nnx_utils import module_jit
        from training.runner import Batches, make
        with db() as conn:
            row=get(conn,"models",f"{JOB}-{STEP}")
        check(row["dataset"]==DATASET and not row["archived"],"Checkpoint unavailable")
        cfg=read(EX/JOB/"config.json")
        root=PRO/DATASET
        cp=EX/JOB/"checkpoints"/str(STEP)
        check(cfg["mode"]=="full" and cfg["dataset"]==DATASET and not cfg["fixture"]
              and cfg.get("ema",True) and cfg["contract"]["views"]==CAMERAS,"Contract mismatch")
        check(hashlib.sha256((root/"SHA256SUMS").read_bytes()).hexdigest()==cfg["manifest_sha256"],"Manifest changed")
        check(read(cp/"assets/g1/norm_stats.json")==read(root/"assets/g1/norm_stats.json")!=None,"Statistics")
        check(jax.default_backend()=="gpu" and len(jax.devices())==1,"Expected a single GPU")
        self.geometry=Preview()
        self.ds=Batches(root,cfg["contract"],50)
        check(self.ds.axes==dict(state=list(range(8)),actions=list(range(8))),"Axes mismatch")
        key=next(k for k in self.ds.indices["validation"] if self.ds.meta["episodes"][k[0]]["task"]==PROMPT)
        self.net=make(cfg).model.load(model.restore_params(cp/"params"),remove_extra_params=False)
        self.net.eval()
        self.sample=module_jit(self.net.sample_actions)
        warm=self.ds.item(key)
        warm.pop("actions")
        self._predict(warm)
        self.device=jax.devices()[0].device_kind

    def _predict(self,data):
        import jax
        from openpi.models import model
        inp=model.Observation.from_dict(jax.tree.map(lambda x:jax.device_put(np.expand_dims(x,0)),data))
        y=np.asarray(self.sample(jax.random.key(173),inp))
        check(y.shape==(1,50,32) and np.isfinite(y).all() and not y[...,8:].any(),"Bad model output")
        return self.ds.unscale(y[0])

    def __call__(self,frame,images):
        from openpi import transforms
        from openpi.models import model
        views={k:images[v] for k,v in zip(model.IMAGE_KEYS,("base","left","right"),strict=True)}
        check(all(x.shape==(224,224,3) and x.dtype==np.uint8 and x.std()>1 for x in views.values()),"Missing camera")
        state=sdk_state(frame["state"]).astype(np.float32)
        obs=dict(image=views,image_mask={k:np.bool_(True) for k in views},state=state,prompt=PROMPT)
        data=transforms.PadStatesAndActions(32)(self.ds.tokenize(transforms.Normalize(self.ds.stats,use_quantiles=True)(obs)))
        start=time.monotonic()
        pred=self._predict(data)
        self.ms=(time.monotonic()-start)*1000
        return pred


def run_supervised(policy,site,*,cycles,duration_s):
    """Integration entry for the on-site host, not exposed via the shadow CLI.

    Host provides the SDK connection, validated envelope, independent watchdog,
    synchronized live camera source, per-cycle permit, and confirmed stop.
    """
    check(isinstance(policy,BlueCow) and site.approved(JOB,STEP,PROMPT) is True,"Unapproved task")
    with (D/"logs/put-shadow.lock").open("a") as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with db() as conn:
            check(not shadow_busy(conn),"LAB observation in progress")
        with site.exclusive_session() as session:
            limits=session.limits
            controller=Controller(policy.geometry,limits)
            port=GalbotPort(session.robot,limits,session.permit,session.stop_and_confirm)

            def receive(end):
                # Drop camera buffers that had arrived before the last SDK acknowledgement.
                while time.monotonic()<end and not session.cancelled():
                    frame,images=session.receive(end)
                    if controller.sent is None or (frame["arrival"]>controller.sent and
                            min(frame["joint_ns"],*frame["clock"].values())>port.last_ns):
                        return frame,images
                raise TimeoutError("No post-command feedback")

            controller.run(receive,policy,port,cycles=cycles,duration_s=duration_s,
                           cancelled=session.cancelled,log=session.record)
