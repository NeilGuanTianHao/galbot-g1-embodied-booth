"""OpenPI 215abfb Pi0 extension. Mask is constant per published version.
Derived from Physical Intelligence OpenPI pi0.compute_loss (Apache-2.0).
Inactive components cannot condition the velocity field, including during sampling.
"""
import dataclasses
import jax
import jax.numpy as jnp
from flax import nnx
from openpi.models import model,pi0,pi0_config

@dataclasses.dataclass(frozen=True)
class StudioConfig(pi0_config.Pi0Config):
    active:tuple[int,...]=()
    def create(self,rng):
        if not self.active or not set(self.active)<=set(range(self.action_dim)):
            raise ValueError("Missing trained axes")
        return MaskedPi(self,rngs=nnx.Rngs(rng))

class MaskedPi(pi0.Pi0):
    def __init__(self,config,rngs):
        super().__init__(config,rngs=rngs)
        self.keep=tuple(i in config.active for i in range(self.action_dim))

    def embed_suffix(self,obs,noisy_actions,timestep):
        return super().embed_suffix(obs,jnp.where(jnp.asarray(self.keep),noisy_actions,0),timestep)

    def sample_actions(self,*args,**kwargs):
        raw=super().sample_actions(*args,**kwargs)
        return jnp.where(jnp.asarray(self.keep),raw,0)

    def compute_loss(self,rng,observation,actions,*,train=False):
        preprocess,noise_key,time_key=jax.random.split(rng,3)
        obs=model.preprocess_observation(preprocess,observation,train=train)
        mask=jnp.asarray(self.keep)
        noise=jax.random.normal(noise_key,actions.shape)
        t=jax.random.beta(time_key,1.5,1,actions.shape[:-2])*.999+.001
        x=t[...,None,None]*noise+(1-t[...,None,None])*jnp.where(mask,actions,0)
        prefix,valid_p,ar_p=self.embed_prefix(obs)
        suffix,valid_s,ar_s,cond=self.embed_suffix(obs,x,t)
        valid=jnp.concatenate([valid_p,valid_s],axis=1)
        attention=pi0.make_attn_mask(valid,jnp.concatenate([ar_p,ar_s]))
        (_,out),_=self.PaliGemma.llm([prefix,suffix],mask=attention,positions=jnp.cumsum(valid,axis=1)-1,adarms_cond=[None,cond])
        pred=self.action_out_proj(out[:,-self.action_horizon:])
        residual=jnp.where(mask,pred-(noise-actions),0)
        return jnp.sum(jnp.square(residual),axis=-1)/sum(self.keep)
