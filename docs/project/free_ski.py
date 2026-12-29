"""Compare horizontal motion at common GPS timestamps without scoring route choice."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]/'artifacts/physics/corridors'
scores=[]
for name in json.loads((root/'index.json').read_text())['files']:
    r=json.loads((root/name).read_text())
    if 'skip' in r:continue
    gps=np.array(r['gps'])
    sims=[np.array(r['modes'][m]['frames']) for m in ('canopy','corridor')]
    t=gps[gps[:,0]<=min(f[-1,0] for f in sims),0]
    row=[]
    for track in [gps,*sims]:
        i=3 if track is gps else 4
        x,y=[np.interp(t,track[:,0],track[:,j]) for j in (i,i+1)]
        speed=np.hypot(x,y)
        angle=np.unwrap(np.arctan2(y,x))
        row.append([speed.mean(),np.abs(np.diff(angle)).sum()*180/np.pi/(t[-1]-t[0])])
    scores.append(row)
v=np.median(scores,axis=0).T
print(len(scores),v)
html="""<!doctype html><style>body{background:#101d2a;color:#e0ebf6;font:14px system-ui;padding:10px}div{display:grid;grid-template-columns:116px 1fr 75px;align-items:center;gap:10px;margin:6px 0}span{height:10px}small{color:#bcd1e2}</style><b>Free skiing · Cypress</b>"""
for title,vals,unit in zip(['Mean horizontal speed','Mean absolute heading change per second'],v,['m/s','°/s']):
    html+=f'<p>{title}</p>'
    for label,num,color in zip(['Recorded GPS','Canopy only','Trail corridor'],vals,['#68beff','#ffb869','#c9a7ff']):
        html+=f'<div>{label}<span style="background:{color};width:{100*num/max(vals)}%"></span>{num:.2f} {unit}</div>'
html+=f'<p><small>Median across {len(scores)} segments at matched GPS timestamps. GPS noise can inflate heading changes.</small></p>'
(root/'style.html').write_text(html)
