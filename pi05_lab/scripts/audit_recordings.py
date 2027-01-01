"""Read-only QA for the reviewed export. Report observations, never infer action meanings."""
from recording_review import *
from collections import Counter
from backend.core import rows
from math import isfinite
from mcap.reader import make_reader

def audit(args):
    root,key,ep=args
    data=read(OUT/key/f"{ep['index']:04d}"/'mapping.json')
    for cam,topic in VIEWS.items():
        expected=np.asarray(data['preview_ns'])
        ids=data['indices'][topic]
        actual=np.asarray(data['topic_ns'][topic])[ids]
        need(len(actual)==len(expected)==ep['length'] and (np.diff(actual)>=0).all(),'preview time order')
        need(round(int(abs(actual-expected).max())/1e6,3)==ep['stats'][topic]['max_offset_ms'],'alignment')
        with av.open(str(OUT/key/ep['videos'][cam]['file'])) as m:
            m.streams.video[0].thread_count=1
            pts=[float(v.pts*v.time_base) for v in m.decode(video=0)]
            need(len(pts)==ep['length'] and abs(np.array(pts)*FPS-np.arange(len(pts))).max()<0.05,'decode or pts')
    file=root/Path(ep['source_segment']['file']).name
    groups=Counter()
    arms={"left_arm":[],"right_arm":[]}
    bad=0
    classes={}
    with file.open('rb') as f:
        for schema,c,m in make_reader(f,validate_crcs=True).iter_messages(topics=TOPICS[3:]):
            if schema.id not in classes:classes[schema.id]=model(schema)
            x=classes[schema.id].FromString(m.data)
            if c.topic.endswith('/target'):
                for k,g in x.target_group_trajectory_map.items():
                    groups['target/'+k]+=1
                    for cmd in g.group_commands:
                        for j in cmd.joint_commands: bad+=not isfinite(j.position)
            else:
                for k,g in x.joint_sensor_map.items():
                    if k not in ('left_arm','right_arm','left_gripper','right_gripper','right_suction_cup'):continue
                    if k in arms and c.topic.endswith("/sensor"):arms[k].append(list(g.position))
                    groups[c.topic.split('/')[-1]+'/'+k+'/'+str(len(g.position))]+=1
                    bad+=not all(map(isfinite,g.position))
    gaps=ep['stats']['singorix/wbcs/target']['max_gap_ms']
    return dict(sensor_span={k:float(np.ptp(a,axis=0).max()) for k,a in arms.items() if a},segment=file.name,frames=ep['length'],groups=groups,nonfinite=bad,target_gap_ms=gaps,source_review=ep['source_segment']['review_status'])

if __name__=='__main__':
    with db() as c:caps=[x for x in rows(c,'captures',-1) if x.get('source')=='mcap']
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        for cap in caps:
            root=RAW/cap['raw_sha256']/cap['repo'].split('/')[-1]
            a=list(pool.map(audit,[(root,cap['id'],ep) for ep in cap['episodes']]))
            write(Path(sys.argv[1])/(cap['id']+'.json'),a)
            print(cap['repo'],len(a),sum(x['nonfinite'] for x in a),Counter(k for x in a for k in x['groups']),flush=True)
