"""Generated images and vectors for software verification only."""
import json, numpy as np, pathlib, sys
root=pathlib.Path(sys.argv[1])
root.mkdir(exist_ok=True,parents=True)
rng=np.random.default_rng(4291)
n=64
features=["fixture_"+str(k) for k in range(16)]
meta={"fixture":True,"fps":30,"state_names":features,"action_names":features,
 "control":"synthetic","frame":"fixture","units":"synthetic","gripper":"synthetic",
 "views":{"base":"head","left":"left_hand","right":"right_hand"},"episodes":[]}
for i in range(3):
 s=rng.uniform(-1,1,(n,16)).astype("float32")
 a=(s*.7+0.1).astype("float32")
 x,y=np.meshgrid(np.arange(64),np.arange(64))
 images={}
 for j,cam in enumerate(meta["views"].values()):
  images[cam]=np.array([np.stack([(x+t*2)%64*4,(y+i*10)%64*4,x*0+j*90],-1) for t in range(n)],np.uint8)
 np.savez_compressed(root/f"e{i}.npz",state=s,actions=a,timestamp=np.arange(n)/30,**images)
 meta["episodes"].append({"id":str(i),"file":f"e{i}.npz","task":"Fixture only. Move the synthetic marker.","success":None})
(root/"g1.json").write_text(json.dumps(meta,indent=2))
print(root,3*n)
