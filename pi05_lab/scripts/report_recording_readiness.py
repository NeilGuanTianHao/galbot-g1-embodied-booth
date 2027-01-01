"""Join independent decoded-frame QA to current MCAP snapshots by immutable digest."""
import sys
from collections import Counter
from backend.core import db, rows, put, read, write, need, Path
from recording_review import RAW, OUT, VIEWS, review_limits

def main(folder,apply=False):
    report={'batches':[],'flags':[]}
    with db(apply) as con:
        status=Counter()
        peaks=[]
        seen=set()
        for cap in rows(con,'captures',-1):
            if cap.get('source')!='mcap':continue
            key=cap['id']
            if not (folder/(key+'.json')).is_file():continue
            data=read(folder/(key+'.json'))
            eps=cap['episodes']
            root=RAW/cap['raw_sha256']/cap['repo'].split('/')[-1]
            sums=read(root/'sha256.json')
            need(len(data)==len(eps),'count changed')
            for e,q in zip(eps,data,strict=True):
                need(q['frames']==e['length'] and sums[q['segment']]==e['mcap_sha256'],'source changed')
                need(q['nonfinite']==0,'invalid joint values')
                groups={k[7:] for k in q['groups'] if k.startswith('target/')}
                status[q['source_review'] or 'unreviewed']+=1
                peaks.extend(e['stats'][k]['max_offset_ms'] for k in VIEWS.values())
                seen.add(e['mcap_sha256'])
                review_limits(e,groups)
                if q['source_review']!='ok' or q['target_gap_ms']>100:
                    report['flags'].append(dict(batch=cap['repo'],ep=e['index'],segment=q['segment'],gap_ms=q['target_gap_ms'],source_review=q['source_review']))
            if apply:
                write(OUT/key/'verified-qa.json',data)
                put(con,'captures',cap)
            report['batches'].append(dict(repo=cap['repo'],episodes=len(data),frames=cap['frames'],id=key,
                  precheck=read(root/'meta.json').get('precheck_report'),targets=sorted({k for q in data for k in q['groups'] if k.startswith('target/')}),
                  min_left_span=min(q['sensor_span']['left_arm'] for q in data),max_right_span=max(q['sensor_span']['right_arm'] for q in data)))
    report.update(source_review=status,unique_mcap=len(seen),peak_selection_error_ms=max(peaks),videos=len(peaks),frames=sum(x['frames'] for x in report['batches']))
    write(folder/'readiness.json',report)
    print(report['unique_mcap'],report['frames'],report['videos'],report['flags'])

if __name__=='__main__':main(Path(sys.argv[1]),'--apply' in sys.argv)
