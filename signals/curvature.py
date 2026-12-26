"""Generate a linked plan view and signed curvature plot for phone run 2."""
from local_paths import SIGNALS
from itertools import islice, pairwise
import json
from math import radians, cos
from pathlib import Path
from sensor_audit import recordings


def interval(a,b):
    dt=b['seconds_elapsed']-a['seconds_elapsed']
    if not 0.8<=dt<=1.2 or min(a['speed'],b['speed'])<5:
        raise ValueError('Requires continuous moving fixes')
    angle=(a['bearing']-b['bearing']+180)%360-180
    distance=dt*(a['speed']+b['speed'])/2
    return angle,distance,radians(angle)/distance


def series(gps):
    ref=gps[0]
    def point(p):
        x=6371000*radians(p['longitude']-ref['longitude'])*cos(radians(ref['latitude']))
        y=6371000*radians(p['latitude']-ref['latitude'])
        return [round(p['seconds_elapsed']),x,y,p['bearing'],p['bearingAccuracy']]
    return [point(p) for p in gps],[interval(a,b) for a,b in pairwise(gps)]


def main():
    _,streams=next(islice(recordings(),1,None))
    data=series([p for p in streams['LocationGps'] if 30<=round(p['seconds_elapsed'])<=182])
    out=(SIGNALS / "curvature.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(Path(__file__).with_suffix('.in').read_text().replace('__SERIES__',json.dumps(data)))
    for a,b in [(60,72),(72,92),(104,106),(100,109)]:
        seg=data[1][a-30:b-30]
        print(a,b,sum(s[0] for s in seg),sum(s[1] for s in seg),sum(i[0]*j[0]<0 for i,j in pairwise(seg)),data[0][a-30][3:],data[0][b-30][3:])

if __name__=='__main__':main()
