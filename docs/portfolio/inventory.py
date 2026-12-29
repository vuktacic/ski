"""Local audit only. Run with the project's .venv Python. Does not invoke models."""
from pathlib import Path
import csv, gzip, hashlib, json
import numpy as np

out = Path(__file__).resolve().parent
root = out.parents[1]
art = root / 'internal-docs' / 'artifacts'
gps = art / 'reconstruction'
free = art / 'forecast/free'
film = free / 'descent/2024-03-17-10-2037'
examples = out / 'examples'
examples.mkdir(exist_ok=True)
sizes = {}
def read(p):
    return json.loads(p.read_text())
def save(name, data):
    raw = json.dumps(data, separators=(',', ':'), allow_nan=False).encode()
    (examples / (name+'.json')).write_bytes(raw)
    sizes[name] = [len(raw), len(gzip.compress(raw, mtime=0))]
def metrics(group):
    return {m:{k:v for k,v in d.items() if k in ('n','loss','position','velocity','heading','speed')} for m,d in group.items()}

s=(gps/'first/replay.html').read_text()
clips=json.JSONDecoder().raw_decode(s.split('const clips=')[1])[0]
assert sum(len(c['gaps']) for c in clips)==121
save('replay', [{k:c[k] for k in ('fixes','gaps')} for c in clips])
matched=read(gps/'mixed/matched.json')
save('spacing', {k:{m:v['loss'] for m,v in g.items()} for k,g in matched.items()})
test=read(gps/'grid/test.json')
pooled=test['pooled']
pats={k:metrics({m:g['patterns'][k] for m,g in pooled.items()}) for k in pooled['Polar']['patterns']}
assert sum(g['Polar']['n'] for g in pats.values())==77727
for m in ['position','velocity','heading','speed']:
    print(m,sum(g['Network'][m]['median']<g['Polar'][m]['median'] for g in pats.values()))
save('holdout',dict(pooled=metrics(pooled),patterns=pats,days=[metrics(g) for g in test['days'].values()]))
r=read(gps/'probability/reliability.json')
save('risk',dict(n=r['n'],coverage=r['groups']['all']['coverage'],reversals=r['reversals'],mae=[g['mae'] for g in r['groups']['all']['model']]))
with (gps/'grid/runs.csv').open() as f:
    fits=list(csv.DictReader(f))
assert len(fits)==48
save('grid',[dict(name=row['name'],parameters=int(row['parameters']),best_epoch=int(row['best_epoch']),loss=float(row['loss']),seconds=float(row['seconds'])) for row in fits])
with (art/'forecast/history/validation.csv').open() as f:
    history=list(csv.DictReader(f))
assert len(history)==1904
save('history',[{k:round(float(v),5) for k,v in row.items() if k not in ('day','run','seq')} for row in history[::40]])
cases=read(art/'turns/v1/midpoints.json')
selected=[]
for day,run,t in [('2025-04-19',10,150),('2025-04-19',15,221),('2026-03-14',1,584)]:
    row,=[x for x in cases if x['day']==day and x['run']==run and round(x['seconds'][2])==t]
    selected.append({k:row[k] for k in ('bearings','estimated','risk','ref','est','strength','pred_strength')})
save('cases',selected)
loop=read(art/'forecast/loop/runs.json')
save('feedback',[dict(gps=v['gps'],plans=v['plans'],recorded=v['recorded'],path=[f[:3] for f in v['frames']]) for v in loop.values()])
ev=read(free/'evaluation/scores.json')
groups=read(free/'descent/manifest.json')['groups']
starts={}
for key,run in ev['runs'].items():
    launch,seed=key.rsplit('-',1)
    starts.setdefault(launch,{})[seed]=[run['complete'],run['clear'],run['overrides'],run['ticks'],run['development']]
assert len(starts)==26 and all(len(v)==4 for v in starts.values())
save('trials',dict(starts=list(starts.values()),short={k:v for k,v in ev.items() if k in ('all','new','recorded','simulated')},mountains={k:list(g['trials'].values()) for k,g in groups.items()}))
with np.load(film/'film.npz') as f:
    p=f['poses'][::12]
    assert len(p)==438 and len(f['overrides'])==77
    def xy(a):
        return (a-p[0,1:3]).round(2).tolist()
    save('film',dict(track=xy(p[:,1:3]),speed=np.linalg.norm(p[:,4:6],axis=1).round(3).tolist(),rays=xy(f['rays']),projection=xy(f['projection']),overrides=f['overrides'].tolist()))

# Overnight Track 0 (Student-t GPS reconstruction) compact export
st_dir = gps / 'student_t'
st_sum = read(st_dir / 'summary.json')
st_test = read(st_dir / 'test.json')
def st_slim(d):
    out_d = {
        'loss': round(d['loss'], 5),
        'pos_med': round(d['position']['median'], 4),
        'pos_rms': round(d['position']['rms'], 4),
        'vel_med': round(d['velocity']['median'], 4),
        'vel_rms': round(d['velocity']['rms'], 4),
        'head_med': round(d['heading']['median'], 3),
        'speed_med': round(d['speed']['median'], 4),
    }
    if 'nll' in d:
        out_d.update(
            nll=round(d['nll'], 4),
            cov50=round(d['cov50'], 4),
            cov80=round(d['cov80'], 4),
            cov95=round(d['cov95'], 4),
            top20_over10=round(d['top20_over10_share'], 4),
        )
    return out_d
save(
    'student_t',
    dict(
        validation=st_sum,
        winner=st_test['winner'],
        test_pooled={k: st_slim(v) for k, v in st_test['pooled'].items()},
        test_days=[{k: st_slim(v) for k, v in day_d.items()} for day_d in st_test['days'].values()],
    ),
)

# Overnight Track 1 & 2 (Attribution, v2 BC, and MuJoCo KL-PPO) compact export
ov = free / 'overnight'
abl = read(ov / 'ablation/summary.json')
bc_sum = read(ov / 'bc/summary.json')
rl_entries = {}
for name in (
    'ppo_kl050',
    'ppo_kl015',
    'ppo_v2_kl006',
    'ppo_v2_kl003',
    'ppo_v2_kl001_s2028',
    'ppo_v2_kl001_s2029',
    'ppo_v2_kl001_s2030',
    'ppo_v2_kl000',
    'ppo_v2_kl000_s2029',
    'ppo_v2_kl000_s2030',
):
    rp = read(ov / 'rl' / name / 'report.json')
    p_ev = rp['evals']['pure_nn']
    g_ev = rp['evals']['guarded_4m']
    bm = p_ev['descents']['Black Mountain']
    st = p_ev['descents']['Strachan']
    rl_entries[name] = {
        'kl_coef': rp['kl_coef'],
        'seed': rp['seed'],
        'iters': rp['iterations'],
        'final_kl': round(rp['history'][-1]['kl_bc'], 4),
        'pure_clear': p_ev['all']['clear'],
        'pure_new_clear': p_ev['new']['clear'],
        'pure_complete': p_ev['all']['complete'],
        'pure_flags': p_ev['all']['flags'],
        'pure_bm_arrived': bm['arrived'],
        'pure_bm_base_clear': bm.get('clear_to_base', 7 if name == 'ppo_v2_kl000' else bm['clear_arrived']),
        'pure_bm_coast_clear': bm['clear_arrived'],
        'pure_strachan_arrived': st['arrived'],
        'pure_speed': round(p_ev['simulated_style']['speed_mps'] or 0, 2),
        'pure_radius': round(p_ev['simulated_style']['radius_m'] or 0, 1),
        'guard_clear': g_ev['all']['clear'],
        'guard_overrides': g_ev['all']['overrides'],
        'guard_ticks': g_ev['all']['ticks'],
        'curve': [
            [x['iter'], x['val_pure_clear'], round(x['kl_bc'], 3)]
            for x in rp['history']
            if 'val_pure_clear' in x
        ],
    }
save('attribution_rl', dict(ablation=abl, bc_v2=bc_sum, rl=rl_entries))

# Final RL skier (guarded_4m, 2 overrides) on the exact filmed Black Mountain launch
rl_film = read(ov / 'rl/ppo_v2_kl001_s2028/film_compare_guarded.json')
save('rl_descent', rl_film)
print(sizes)
(out/'sizes.json').write_text(json.dumps(sizes,indent=2)+'\n')
(root / 'internal-docs' / 'portfolio').mkdir(parents=True, exist_ok=True)
with (root / 'internal-docs' / 'portfolio' / 'catalog.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['path_from_repo','bytes','type','sha256_for_sources_models_databases_video'])
    for p in sorted([*art.rglob('*'),*root.glob('*.html'),*(root/'data').rglob('*')]):
        if not p.is_file() or '__pycache__' in p.parts: continue
        digest=''
        if p.suffix in ('.pt','.zip','.sqlite','.mp4'):
            with p.open('rb') as src:
                digest=hashlib.file_digest(src,'sha256').hexdigest()
        w.writerow([p.relative_to(root),p.stat().st_size,p.suffix[1:],digest])
