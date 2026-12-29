from dataset.loader import connect
from dataset.quality import FROZEN
import json
from local_paths import TURNS
out=TURNS/'v1'
r=json.loads((out/'midpoints.json').read_text())
cases=[]
with connect(FROZEN) as db:
 for source,run,q,desc in [('phone',2,'time_s between 99 and 109','Phone run 2 · Is this one long left turn?'),('slopes',2,"day='2025-04-19' and seq between 178 and 190",'Whistler · 19 Apr 2025 · Run 2 · Nearly straight travel')]:
  rows=list(db.execute(f"select * from assessed join runs using(run_id) where source=? and run_number=? and {q} order by seq",(source,run)))
  t0=0 if source=='phone' else db.execute('select min(time_s) from assessed where run_id=?',(rows[0]['run_id'],)).fetchone()[0]
  print([(round(v['time_s']-t0,1),v['observed'],round(v['bearing_deg'],1)) for v in rows])
  cases.append([desc,[v['time_s']-t0 for v in rows],[v['bearing_deg'] if v['observed'] else None for v in rows],[v['bearing_deg'] for v in rows]])
for i in [44,616,2344]:
 v=r[i];b=v['bearings'];cases.append([f"Whistler · {v['day']} · Run {v['run']} · Hide the middle fix",v['seconds'],b,b[:2]+[v['estimated']]+b[3:]])
(out/'cases.html').write_text("""<!doctype html><meta charset=utf-8><title>Turn review</title><style>
body{background:#101b26;color:#edf4fd;font:15px system-ui;margin:18px auto;padding:0 12px;max-width:850px}button{background:#203247;border:1px solid #42576d;border-radius:6px;margin:2px;color:inherit;padding:8px 10px;font:inherit;cursor:pointer}button.active{background:#096d68}p{line-height:1.45;color:#c4d4e4}svg{width:100%;display:block}h3{margin:14px 0 4px}small{color:#aabbcc}</style>
<nav></nav><h3></h3><small>GPS bearing in degrees · up = turning right, down = turning left · seconds along the bottom</small>
<svg viewBox="0 0 680 227"></svg>
<span style="color:#55dec7">● Recorded</span>　<label><input type=checkbox checked> <span style="color:#ffb966">◆ Show reconstruction</span></label>
<p></p><script>
const data=DATA, names=['1 · Correction','2 · Straight','3 · Recovered','4 · Missed','5 · Extra'],notes=[
'The heading moves left 21.1°, right 3.1°, then left 17.9°. The detector splits this into three arcs. Would you count the middle wiggle as a separate turn?',
'The measured bearings span just 3°. Estimates connect the gaps and add small direction changes. Without the slope direction we cannot tell whether this is a traverse.',
'At 150 s the model preserves the reversal, but reduces the recorded peak by 7.8°.',
'At 221 s the recorded heading peaks at 323.4°. The estimate of 312.3° removes the reversal at that instant.',
'At 584 s the model creates a dip where two measured bearings are equal. The next recorded step goes right. This could be a timing difference. Bearings are unwrapped across north.']
const $=s=>document.querySelector(s);let active=0
names.forEach((n,i)=>{let b=document.createElement('button');b.textContent=n;b.onclick=()=>draw(i);$('nav').append(b)})
function draw(i){active=i;let [title,t,a,b]=data[i];document.querySelectorAll('button').forEach((v,k)=>v.className=k===i?'active':'');$('h3').textContent=title;$('p').textContent=notes[i];$('label').hidden=i===0
const unwrap=v=>v==null?null:b[0]+((v-b[0]+540)%360)-180;a=a.map(unwrap);b=b.map(unwrap)
const hi=Math.max(...b,...a.filter(v=>v!=null))+3,lo=hi-Math.max(20,hi-Math.min(...b,...a.filter(v=>v!=null))+3),x=j=>65+580*j/(t.length-1),y=v=>12+180*(hi-v)/(hi-lo)
let s='<g fill="#b9cddd" font-size="12" text-anchor="middle">'
for(let k=0;k<=4;k++){let v=hi-(hi-lo)*k/4;s+='<path d="M53 '+y(v)+'h610" stroke="#314354"/><text x="26" y="'+(y(v)+4)+'">'+v.toFixed(1)+'°</text>'}
t.forEach((v,k)=>s+='<text x="'+x(k)+'" y="215">'+v.toFixed(i===0?1:0)+'</text>');s+='</g>'
function line(z,c,est){z.forEach((v,k)=>{if(v==null)return;let X=x(k),Y=y(v);if(k&&z[k-1]!=null&&(!est||a[k]!=v||a[k-1]!=z[k-1]))s+='<path stroke="'+c+'" stroke-width="2.5" '+(est?'stroke-dasharray="5 3"':'')+' d="M'+x(k-1)+' '+y(z[k-1])+' L'+X+' '+Y+'"/>';if(!est||v!==a[k])s+='<g fill="'+c+'" transform="translate('+X+' '+Y+')"><title>'+v.toFixed(2)+'°</title>'+(est?'<path d="M0 -6L6 0L0 6L-6 0Z"/>':'<circle r="4"/>')+'</g>'})}
if($('input').checked)line(b,'#ffb966',true);line(a,'#55dec7',false);$('svg').innerHTML=s}
$('input').onchange=()=>draw(active);draw(0)</script>""".replace('DATA',json.dumps(cases)))
