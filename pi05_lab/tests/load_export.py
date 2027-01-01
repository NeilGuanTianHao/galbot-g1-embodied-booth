"""Offline validation of a locally generated, integrity checked export."""
from training.runner import *
import tempfile,tarfile
from openpi.models import model
from openpi.shared import normalize

def validate(package):
    with tempfile.TemporaryDirectory(dir=D/"tmp") as tmp:
        root=Path(tmp)
        with tarfile.open(package) as archive:
            archive.extractall(root,filter="data")
        for line in (root/"SHA256SUMS").read_text().splitlines():
            sha,k=line.split("  ",1)
            with (root/k).open("rb") as f: assert hashlib.file_digest(f,"sha256").hexdigest()==sha
        cfg=json.loads((root/"configuration.json").read_text())
        c=make(cfg)
        data=Batches(D/"datasets/processed"/cfg["dataset"],cfg["contract"],50)
        data.stats=normalize.load(root/"normalization/g1")
        params=model.restore_params(root/"checkpoint/params")
        net=c.model.load(params,remove_extra_params=False)
        net.eval()
        shard=jax.sharding.SingleDeviceSharding(jax.devices()[0])
        batch=data.batch([data.indices["validation"][0]],shard)
        from openpi.shared.nnx_utils import module_jit
        a=module_jit(net.sample_actions)(jax.random.key(173),batch[0])
        if data.axes:
            keep=np.zeros(32,bool)
            keep[data.axes["actions"]]=True
            assert not np.asarray(a)[...,~keep].any()
            loss=module_jit(net.compute_loss)
            first=loss(jax.random.key(99),batch[0],batch[1])
            perturbed=jnp.where(jnp.asarray(keep),batch[1],jnp.ones_like(batch[1])*123.0)
            second=loss(jax.random.key(99),batch[0],perturbed)
            np.testing.assert_array_equal(np.asarray(first),np.asarray(second))
            assert np.isfinite(np.asarray(first)).all()
            print("PASS inactive target invariance and sampler mask")
        row=json.loads((root/"evaluation.json").read_text())["episodes"][0]
        # Older exports also persist per-axis physical errors. Compare without averaging units.
        axes=abs(data.unscale(a)-data.unscale(batch[1]))[0].mean(0)
        np.testing.assert_allclose(axes,row["axis_mae"],rtol=0,atol=.005)
        mae=float(normalized_mae(data,a,batch[1])[0])
        ref=row["mae"] if row.get("mae_space")==SCALE else None
        assert np.isfinite(mae) and (ref is None or abs(mae-ref)<.005),(mae,ref)
        out={"status":"PASS","package":str(package),"mae":mae,"mae_space":SCALE,"axis_mae":axes.tolist(),"reference":ref,"shape":list(a.shape),"fixture":cfg["fixture"]}
        print(out)
        dump(Path(sys.argv[2]) if len(sys.argv)>2 else P/"reports/export-reload.json",out)
if __name__=="__main__": validate(Path(sys.argv[1]))
