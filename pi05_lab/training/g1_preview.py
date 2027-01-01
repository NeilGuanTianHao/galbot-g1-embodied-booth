"""Offline kinematics only. No robot dependencies. Unmodelled tools and external scene excluded."""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np

ASSET=Path(__file__).resolve().parents[1]/"configs/g1-description/urdf"
ARM=[f"left_arm_joint{i}" for i in range(1,8)]
class Preview:
    def __init__(self):
        tree=ET.parse(ASSET/"galbot_one_golf_fixed_base.urdf").getroot()
        for node in list(tree):
            if 'gripper' in node.get('name',''):tree.remove(node)
        compiler=ET.SubElement(ET.SubElement(tree,'mujoco'),'compiler',strippath='false',discardvisual='true',fusestatic='false',balanceinertia='true')
        self.speed={}
        for j in tree.findall('joint'):
            if j.get('type')=='fixed':
                for ax in j.findall('axis'):j.remove(ax)
            if j.get('name') in ARM:self.speed[j.get('name')]=float(j.find('limit').get('velocity'))
        self.assets={}
        for link in tree.findall('link'):
            for i,g in enumerate(link.findall('collision')):g.set('name',link.get('name')+str(i))
            for v in link.findall('visual'):link.remove(v)
            for m in link.findall('collision/geometry/mesh'):
                p=(ASSET/m.get('filename')).resolve()
                assert p.is_relative_to(ASSET)
                name=f'asset{len(self.assets)}.stl'
                self.assets[name]=p.read_bytes()
                m.set('filename',name)
        self.model=mj.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'),assets=self.assets)
        self.data=mj.MjData(self.model)
        self.names=[self.model.joint(i).name for i in range(self.model.njnt)]
        self.idx=[self.names.index(a) for a in ARM]
        self.bounds=self.model.jnt_range[self.idx]
        self.links=['left_arm_link'+str(i) for i in range(1,8)]+['left_arm_end_effector_mount_link']
        self.ids=[self.model.body(k).id for k in self.links]
    def check(self,pose,pred):
        if any(n not in pose for n in self.names):return {'missing':[n for n in self.names if n not in pose]}
        q=self.data.qpos
        q[:]=[pose[n] for n in self.names]
        seq=np.vstack([q[self.idx],pred[:,:7]])
        assert np.isfinite(q).all() and np.isfinite(seq).all()
        jumps=np.abs(np.diff(seq,axis=0))
        bad=(seq<self.bounds[:,0])|(seq>self.bounds[:,1])
        vel=jumps*30>np.array([self.speed[k] for k in ARM])
        contacts=set()
        skeleton=[]
        for a in seq:
            q[self.idx]=a
            mj.mj_fwdPosition(self.model,self.data)
            skeleton.append(self.data.xpos[self.ids].round(4).tolist())
            for con in self.data.contact:
                if con.dist>=0:continue
                pair=sorted(self.model.body(self.model.geom_bodyid[g]).name for g in (con.geom1,con.geom2))
                if any(x.startswith("left_") for x in pair):contacts.add(" / ".join(pair))
        return dict(angles=int(bad.any(1).sum()),speed=int(vel.any(1).sum()),contacts=sorted(contacts),
                    peak_rad_s=round(float(jumps.max()*30),4),links=skeleton)
