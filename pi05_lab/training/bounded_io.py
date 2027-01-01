"""Full training only. Orbax 0.11.13, single-host. Keep stock OCDBT layout."""
import dataclasses
import math
import jax
import numpy as np
from orbax.checkpoint import type_handlers as th
from orbax.checkpoint._src.metadata import array_metadata_store

def windows(sizes, limit):
    start=used=0
    for i,size in enumerate(sizes):
        if i>start and used+size>limit:
            yield slice(start,i)
            start,used=i,0
        used+=size
    if start<len(sizes):
        yield slice(start,len(sizes))

class Metadata:
    def __init__(self):
        self.records=[]
    async def write(self,checkpoint_dir,array_metadatas,process_index):
        self.records.extend(array_metadatas)

class WindowedArrays(th.ArrayHandler):
    def __init__(self,limit):
        self.store=array_metadata_store.Store()
        super().__init__(array_metadata_store=self.store)
        self.limit=limit

    async def serialize(self,values,infos,args=None):
        # The stock byte limiter only covers disk writes, after device transfer.
        # A separate pinned copy avoids caching every host copy on a live GPU array.
        if jax.process_count()!=1:
            raise RuntimeError("Single-host checkpointing only")
        metadata=Metadata()
        writer=th.ArrayHandler(array_metadata_store=metadata)
        for sl in windows([v.nbytes for v in values],self.limit):
            part=[dataclasses.replace(x,enable_pinned_host_transfer=True) for x in infos[sl]]
            commits=await writer.serialize(values[sl],part,args[sl] if args else None)
            for future in commits:
                future.result()
            del commits
        if len(metadata.records)!=len(infos):
            raise RuntimeError("Incomplete Orbax array metadata")
        await self.store.write(infos[0].parent_dir,metadata.records,jax.process_index())
        return []

    async def deserialize(self,infos,args=None):
        if args is None:
            return await super().deserialize(infos,args)
        sizes=[math.prod(a.global_shape)*np.dtype(a.dtype or np.float32).itemsize
               if getattr(a,"global_shape",None) is not None else self.limit for a in args]
        result=[]
        for sl in windows(sizes,self.limit):
            part=await super().deserialize(infos[sl],args[sl])
            jax.block_until_ready(part)
            result.extend(part)
        return result

def install(limit=1024**3):
    # The registry is private to this training subprocess. The launcher and
    # other workers keep the stock JAX handler.
    th.register_type_handler(jax.Array,WindowedArrays(limit),override=True)
