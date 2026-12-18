#!/usr/bin/env python3
"""
pilot3_flight_page.py: build the interactive 3D flight page from Pilot-3 blackbox CSVs.

Writes one self-contained HTML file (Plotly loads from its CDN) with:
  - a rotatable 3D GPS track at true vertical scale, with a wing-attitude ribbon
    (logged attitude or GPS-implied bank), coloured by speed, roll or roll error;
  - a time-series chart of logged roll/pitch against what the GPS track requires;
  - a button per flight.

Usage:
    python3 pilot3_flight_page.py pilot3_blackbox_12.csv -o flights.html
    python3 pilot3_flight_page.py \
        "pilot3_blackbox_4.csv:end=32.85" \
        "pilot3_blackbox_8.csv:impact=46.15,label=Flight 8 · DCM,note=DCM without turn compensation" \
        "pilot3_blackbox_12.csv:label=Flight 12 · turn comp,note=gusty wind" -o flights.html

Each flight is PATH or PATH:key=value,key=value with keys:
  end=SECONDS     drop samples after this log time (crash, RC link loss)
  impact=SECONDS  keep the whole log in 3D, mark the impact, stop chart/figures there
  label=TEXT      button text (default "Flight N" from the file name)
  note=TEXT       shown under the chart and in the notes (firmware, conditions)
A comma inside a value starts a new option, so keep commas out of labels and notes.

Requires numpy. CSV columns used: seq, elapsed_s, ground_speed_mps, heading_deg,
pitch_deg, pitch_target_deg, roll_deg, roll_target_deg, baro_altitude_m,
gps_lat_deg, gps_lon_deg, pwm_s1_us, pwm_s4_us, and pwm_s2_us if present.
"""
import argparse, csv, html, json, math, os, re, sys
import numpy as np


def number(text):
    """A CSV cell as a float; NaN when blank or text (targets in direct mode, the sim's mode columns)."""
    try:
        return float(text)
    except ValueError:
        return math.nan


def load_csv(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        sys.exit(f"{path}: no rows")
    return {k: np.array([number(r[k]) for r in rows]) for k in rows[0]}


def fit_rate(t, y, i, half):
    m = (t >= t[i] - half) & (t <= t[i] + half)
    return np.polyfit(t[m], y[m], 1)[0] if m.sum() >= 3 else 0.0


def prepare(path, end=None, impact=None, label=None, note=None, launch_speed=2.5):
    d = load_csv(path)
    # Time from the FC loop counter (seq, ~197 Hz), not PC receive time:
    # Wi-Fi delivers frames in bursts, so receive times bunch up and stretch out.
    s, te = d["seq"], d["elapsed_s"]
    d["elapsed_s"] = te[0] + (s - s[0]) * (te[-1] - te[0]) / (s[-1] - s[0])
    if end is not None:
        keep = d["elapsed_s"] <= end
        d = {k: v[keep] for k, v in d.items()}
    t = d["elapsed_s"]; n = len(t); V = d["ground_speed_mps"]
    if not np.any(V > launch_speed):
        sys.exit(f"{path}: never exceeds {launch_speed} m/s, no flight found")
    L = int(np.argmax(V > launch_speed))                      # the throw
    lat, lon = d["gps_lat_deg"], d["gps_lon_deg"]
    N = (lat - lat[L]) * 111320.0
    E = (lon - lon[L]) * 111320.0 * math.cos(math.radians(lat[L]))
    z = d["baro_altitude_m"]
    # Ground reference: the first 2 s, on the ground. Sim logs already hold height above ground
    # and often start in flight.
    z0 = 0.0 if "sim_t_s" in d else np.median(z[t < t[0] + 2.0])
    zm = np.array([np.median(z[max(0, i - 2):i + 3]) for i in range(n)]) - z0
    hd = d["heading_deg"].copy()
    # Below 5 m/s the FC heading is the magnetometer, which jumps when it hands over
    # to GPS course: at the throw hold the first GPS course back to launch; later in
    # flight use the GPS track direction from position instead.
    fast = np.where(V[L:] > 5)[0]
    if len(fast):
        k5 = L + int(fast[0])
        hd[max(0, L - 1):k5] = hd[k5]
        for i in range(k5, n):
            if V[i] < 5:
                m = (t >= t[i] - 0.4) & (t <= t[i] + 0.4)
                if m.sum() >= 3:
                    hd[i] = math.degrees(math.atan2(np.polyfit(t[m], E[m], 1)[0],
                                                    np.polyfit(t[m], N[m], 1)[0])) % 360
    hdu = np.degrees(np.unwrap(np.radians(hd)))
    # GPS-implied bank for a coordinated turn, tan(phi) = V*omega/g, and climb angle
    br = np.zeros(n); gam = np.zeros(n)
    for i in range(L, n):
        if V[i] > 5:
            br[i] = math.degrees(math.atan(V[i] * math.radians(fit_rate(t, hdu, i, 0.6)) / 9.81))
            cl = fit_rate(t, zm, i, 0.8)
            gam[i] = math.degrees(math.asin(max(-1, min(1, cl / max(V[i], 1)))))
    if label is None:
        m = re.search(r"(\d+)(?!.*\d)", os.path.basename(path))
        label = f"Flight {m.group(1)}" if m else os.path.splitext(os.path.basename(path))[0]
    r = lambda a, k=2: [round(float(x), k) if math.isfinite(x) else None for x in a]
    return dict(
        label=label, note=note or "",
        t=r(t), e=r(E), n=r(N), z=r(zm), v=r(V, 1), roll=r(d["roll_deg"], 1), pitch=r(d["pitch_deg"], 1),
        rt=r(d["roll_target_deg"], 1), pt=r(d["pitch_target_deg"], 1), hd=r(hd, 1),
        s1=[int(x) for x in d["pwm_s1_us"]], s4=[int(x) for x in d["pwm_s4_us"]],
        thr=[int(x) for x in d["pwm_s2_us"]] if "pwm_s2_us" in d else None,
        br=r(br, 1), gam=r(gam, 1), launch=L,
        impact=(int(np.argmax(t >= impact)) if impact is not None and np.any(t >= impact) else None))


def parse_spec(spec):
    path, _, opts = spec.partition(":")
    if os.path.exists(spec):                                   # a path that itself contains ':'
        path, opts = spec, ""
    kw = {}
    for item in filter(None, opts.split(",")):
        k, _, v = item.partition("=")
        k = k.strip()
        if k in ("end", "impact"):
            kw[k] = float(v)
        elif k in ("label", "note"):
            kw[k] = v.strip()
        else:
            sys.exit(f"unknown option '{k}' in '{spec}'")
    return path, kw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flights", nargs="+", help="PATH or PATH:key=value,... (see above)")
    ap.add_argument("-o", "--out", default="pilot3_flights.html")
    ap.add_argument("--title", default="Pilot-3 flights: what the estimator sees versus what the GPS track requires")
    ap.add_argument("--width", type=float, default=3.2, help="ribbon width, m (drawn wingspan)")
    a = ap.parse_args()
    data, notes, sources = {}, [], []
    for i, spec in enumerate(a.flights):
        path, kw = parse_spec(spec)
        D = prepare(path, **kw)
        data[f"f{i}"] = D
        sources.append(os.path.basename(path))
        extra = []
        if kw.get("end") is not None:
            extra.append(f"cut at {kw['end']:g} s")
        if kw.get("impact") is not None:
            extra.append(f"impact marked at {kw['impact']:g} s")
        if extra or D["note"]:
            notes.append(f"<li>{html.escape(D['label'])}: "
                         f"{html.escape('; '.join(([D['note']] if D['note'] else []) + extra))}.</li>")
        print(f"{D['label']}: {len(D['t'])} samples, launch at {D['t'][D['launch']]:.1f} s", file=sys.stderr)
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = (TEMPLATE.replace("__TITLE__", html.escape(a.title))
            .replace("__WIDTH__", f"{a.width:g}")
            .replace("__NOTES__", "\n".join(notes))
            .replace("__SOURCES__", html.escape(", ".join(sources)) + ". Wi-Fi telemetry.")
            .replace("__DATA__", blob))
    open(a.out, "w", encoding="utf-8").write(page)
    print(f"wrote {a.out}", file=sys.stderr)


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,600&display=swap" rel="stylesheet">
<style>
/* VOICE: clinical flight-test record, calm and exact
   IDEA: a scientific plate from a flight-test report, two sorties side by side
   PICTURE: rotatable 3D GPS track, wing-attitude ribbon, logged vs GPS-implied bank
   COLOUR/TYPE: white plate, ink, carmine + prussian; Literata
   LAYOUT: controls, plot fills first screen, notes in a narrow column below */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0f1217);--ink:light-dark(#10131a,#e8eaef);--mute:light-dark(#5b6270,#9aa2b1);--rule:light-dark(#e3e5ea,#252a33);--red:light-dark(#c1121f,#ff5d6a);--blue:light-dark(#0b4f8a,#6fb3ff)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Literata,Georgia,serif;overflow-x:clip}
.band{padding:clamp(20px,3vw,44px) max(4vw,16px);max-width:1240px;margin:0 auto}
h1{font-size:clamp(28px,4vw,44px);line-height:1.05;font-weight:600;margin:0 0 6px;text-wrap:balance}
.sub{color:var(--mute);margin:0 0 14px;max-width:75ch}
.stats{display:flex;flex-wrap:wrap;gap:8px 28px;margin:0 0 10px;padding:0;list-style:none}
.stats b{display:block;font-size:22px;font-weight:600;white-space:nowrap}.stats span{color:var(--mute);font-size:14px}
.ctl{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0;align-items:center}
.ctl .lab{color:var(--mute);font-size:14px;margin-right:2px}
.ctl .grp{display:flex;flex-wrap:wrap;gap:6px;margin-right:14px;align-items:center}
.ctl button{font:15px Literata,serif;min-height:44px;padding:0 14px;border:1px solid var(--rule);background:var(--bg);color:var(--ink);border-radius:6px;cursor:pointer}
.ctl button[aria-pressed=true]{border-color:var(--blue);color:var(--blue)}
.ctl button:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
#plot{height:min(72vh,680px);min-height:380px;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule)}
.ts h2{font-size:22px;margin:24px 0 4px;text-wrap:balance}#ts{height:min(70vh,560px);min-height:420px}
.notes{max-width:68ch}.notes h2{font-size:20px;margin:20px 0 6px}
.notes li{margin:4px 0}.small{font-size:14px;color:var(--mute)}
</style></head><body>
<main class="band">
<h1>__TITLE__</h1>
<p class="sub">The track is the logged GPS position, with filtered baro altitude. The ribbon is the wing at each sample. Show it as the flight controller estimated it, or as the bank the GPS turn implies, and see where the two disagree. Drag to rotate, scroll to zoom, hover for details.</p>
<ul class="stats" id="stats"></ul>
<div class="ctl">
<span class="grp" id="flightBtns"><span class="lab">Flight</span></span>
<span class="grp"><span class="lab">Ribbon</span><button id="aLog" aria-pressed="true">Logged attitude</button><button id="aGps" aria-pressed="false">GPS-implied bank</button><button id="aOff" aria-pressed="false">Off</button></span>
<span class="grp"><span class="lab">Colour</span><button id="cV" aria-pressed="true">Speed</button><button id="cR" aria-pressed="false">Logged roll</button><button id="cE" aria-pressed="false">Roll error</button></span>
<span class="grp"><button id="bPre" aria-pressed="false">Hand-carry segment</button><button id="bTop">Top view</button><button id="bIso">3D view</button></span>
</div>
<div id="plot"></div>
<section class="ts">
<h2 id="tsTitle">Logged attitude against what the GPS track requires</h2>
<p class="sub" id="tsSub"></p>
<div id="ts"></div>
</section>
<section class="notes">
<h2>How it was built</h2>
<ul>
<li>Time comes from the flight controller's loop counter, not the time each frame reached the PC: Wi-Fi delivers frames in bursts, which bunched samples together and put kinks in the track.</li>
<li>Position is the logged GPS latitude and longitude, converted to metres east and north of the launch point. Altitude is baro relative to the first two seconds, run through a 5-sample median.</li>
<li><b>GPS-implied bank</b> is the bank a coordinated turn needs: tan φ = V·ω/g, with ω the heading rate fitted over ±0.6 s and V the GPS ground speed. In that mode the ribbon's pitch is the baro climb angle plus 5° (about the angle of attack at these speeds), so it is an estimate, not a measurement.</li>
<li><b>Roll error</b> is logged roll minus GPS-implied bank. Red means the flight controller thought the right wing was lower than it really was; blue, the left wing.</li>
<li>The ribbon is the wing's span axis rotated by heading, pitch and roll, so it twists as the aircraft banks. The coloured top surface faces up in upright flight; a grey stretch facing up means more than 90° of bank. Its __WIDTH__ m width is exaggerated relative to the real span for visibility. Everything is drawn at true vertical scale, so bank and climb angles look as they were.</li>
<li>With the ribbon on, the flight is resampled to 20 Hz with time-based cubic splines and lightly smoothed, which softens the sharpest roll peaks slightly. Hover shows the nearest real sample and marks interpolated stretches.</li>
</ul>
<h2>Limits</h2>
<ul>
<li>This is the ground track: wind drift is in it, and wind also skews the GPS-implied bank around a circle (overstated downwind, understated upwind). Over a full circle it roughly averages out.</li>
<li>Where a flight has an impact marker, the 3D track runs to the end of the log but the chart and figures stop at the last sample before the impact.</li>
<li>Dropouts in the log are bridged by the spline; hover marks interpolated stretches. A low logging rate undersamples fast roll oscillations.</li>
__NOTES__<li>Baro drifts by a metre or two while the plane is carried by hand, so altitudes are relative and approximate.</li>
</ul>
<p class="small">Source: __SOURCES__</p>
</section>
</main>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<script>
{
const ALL=__DATA__;
let F=Object.keys(ALL)[0], att='log', colorBy='speed', showPre=false, cam={eye:{x:1.4,y:-1.5,z:0.8}};
const fmt=(x,d=1)=>x==null?'–':Number(x).toFixed(d);
const dark=()=>{const a=document.documentElement.dataset.theme;return a?a==='dark':matchMedia('(prefers-color-scheme: dark)').matches};
const unwrap=a=>{const o=[a[0]];for(let i=1;i<a.length;i++){let d=a[i]-a[i-1];d-=360*Math.round(d/360);o.push(o[i-1]+d)}return o};
function herm(t,ys,tq){const n=t.length,out=[];let k=0;
  const m=i=>{const a=Math.max(0,i-1),b=Math.min(n-1,i+1);return (ys[b]-ys[a])/(t[b]-t[a])};
  for(const q of tq){while(k<n-2&&t[k+1]<q)k++;const h=t[k+1]-t[k],s=Math.min(1,Math.max(0,(q-t[k])/h));
    const h00=2*s**3-3*s**2+1,h10=s**3-2*s**2+s,h01=-2*s**3+3*s**2,h11=s**3-s**2;
    out.push(h00*ys[k]+h10*h*m(k)+h01*ys[k+1]+h11*h*m(k+1))}return out}
function gauss(a,sig){const r=Math.ceil(3*sig),w=[];for(let j=-r;j<=r;j++)w.push(Math.exp(-(j*j)/(2*sig*sig)));
  return a.map((_,i)=>{let s=0,ws=0;for(let j=-r;j<=r;j++){const k=i+j;if(k<0||k>=a.length)continue;s+=w[j+r]*a[k];ws+=w[j+r]}return s/ws})}
function series(D){ // derived per-sample series
  const N=D.t.length, err=D.roll.map((r,i)=>D.v[i]>5&&i>=D.launch?r-D.br[i]:0), gp=D.gam.map(g=>g+5);
  return {N,err,gp,HD:unwrap(D.hd)}}
function resample(D,S,i0){
  const idx=[...Array(S.N).keys()].slice(i0), t=idx.map(i=>D.t[i]), DT=0.05, tq=[];
  for(let q=t[0];q<=t[t.length-1]+1e-9;q+=DT)tq.push(q);
  const g=a=>herm(t,idx.map(i=>a[i]),tq);
  const R={t:tq,e:gauss(g(D.e),1.5),n:gauss(g(D.n),1.5),z:gauss(g(D.z),2),v:g(D.v),
    roll:gauss(g(att==='gps'?D.br:D.roll),2),pitch:gauss(g(att==='gps'?S.gp:D.pitch),2),hd:gauss(g(S.HD),2),
    lroll:gauss(g(D.roll),2),err:gauss(g(S.err),2),near:[],interp:[]};
  let k=0;for(const q of tq){while(k<idx.length-1&&Math.abs(t[k+1]-q)<=Math.abs(t[k]-q))k++;R.near.push(idx[k]);
    let a=0;while(a<t.length-2&&t[a+1]<q)a++;R.interp.push(t[a+1]-t[a]>0.25)}
  return R}
function hover(D,S,i){return `t ${fmt(D.t[i],2)} s · ${fmt(D.v[i])} m/s · alt ${fmt(D.z[i])} m<br>roll ${fmt(D.roll[i])}° (tgt ${fmt(D.rt[i])}°, GPS bank ${fmt(D.br[i])}°)<br>pitch ${fmt(D.pitch[i])}° (tgt ${fmt(D.pt[i])}°, climb ${fmt(D.gam[i])}°)<br>servos S1 ${D.s1[i]} · S4 ${D.s4[i]} µs${D.thr?` · throttle ${D.thr[i]} µs`:''}`}
function stats(D,S){
  const L=D.launch,end=(D.impact??D.t.length)-1, turns=[...Array(end+1).keys()].filter(i=>i>=L&&Math.abs(D.br[i])>15);
  const mae=turns.reduce((s,i)=>s+Math.abs(S.err[i]),0)/Math.max(1,turns.length);
  const st=[[fmt(D.t[end]-D.t[L])+' s','flight time logged'],[fmt(Math.max(...D.v.slice(L)))+' m/s','peak ground speed'],[fmt(Math.max(...D.z.slice(L)))+' m','peak altitude (baro)'],[fmt(Math.max(...D.roll.slice(L).map(Math.abs)),0)+'°','peak logged |roll|'],[fmt(mae,0)+'°','mean roll error in turns']];
  document.getElementById('stats').innerHTML=st.map(s=>`<li><b>${s[0]}</b><span>${s[1]}</span></li>`).join('')}
function drawTS(D,S,ink,mute,grid,red,blue){
  const L=D.launch, idx=[...Array(D.impact??S.N).keys()].slice(L), t=idx.map(i=>D.t[i]);
  const nz=(a,i)=>D.v[i]>5?a[i]:null;
  const line=(y,name,color,dash,axis,w)=>({type:'scatter',mode:'lines',x:t,y,name,line:{color,width:w||2,dash:dash||'solid'},xaxis:'x',yaxis:axis,hovertemplate:`${name} %{y:.0f}°<extra></extra>`,connectgaps:false});
  const tr=[
    line(idx.map(i=>D.roll[i]),'logged roll',red,'solid','y'),
    line(idx.map(i=>nz(D.br,i)),'GPS-implied bank',blue,'solid','y',3),
    line(idx.map(i=>D.rt[i]),'roll target',mute,'dot','y',1.5),
    line(idx.map(i=>D.pitch[i]),'logged pitch',red,'solid','y2'),
    line(idx.map(i=>nz(D.gam,i)===null?null:D.gam[i]+5),'climb angle + 5°',blue,'solid','y2',3),
    line(idx.map(i=>D.pt[i]),'pitch target',mute,'dot','y2',1.5)];
  tr[3].showlegend=false;tr[4].showlegend=false;tr[5].showlegend=false;
  // shade where logged roll and GPS bank disagree in sign during real turns
  const shapes=[];let s0=null;
  idx.forEach((i,k)=>{const bad=D.v[i]>5&&Math.abs(D.br[i])>10&&Math.sign(D.roll[i])!==Math.sign(D.br[i]);
    if(bad&&s0===null)s0=D.t[i]; if((!bad||k===idx.length-1)&&s0!==null){shapes.push({type:'rect',xref:'x',yref:'paper',x0:s0,x1:D.t[i],y0:0,y1:1,fillcolor:red,opacity:0.08,line:{width:0},layer:'below'});s0=null}});
  const ax=(title,dom)=>({title:{text:title,font:{color:mute}},domain:dom,color:mute,gridcolor:grid,zerolinecolor:grid,ticksuffix:'°'});
  Plotly.react('ts',tr,{paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{family:'Literata, Georgia, serif',color:ink},
    margin:{l:56,r:12,t:8,b:44},hovermode:'x unified',legend:{orientation:'h',y:1.08,x:0},shapes,
    xaxis:{title:{text:'time in log (s)',font:{color:mute}},color:mute,gridcolor:grid,anchor:'y2'},
    yaxis:ax('roll',[0.54,1]),yaxis2:ax('pitch',[0,0.44])},{responsive:true,displaylogo:false});
  const turns=idx.filter(i=>D.v[i]>5&&Math.abs(D.br[i])>10), wrong=turns.filter(i=>Math.sign(D.roll[i])!==Math.sign(D.br[i])).length;
  document.getElementById('tsSub').textContent=`${D.label}${D.note?' · '+D.note:''}. In turns, logged roll is on the wrong side of level ${Math.round(100*wrong/Math.max(1,turns.length))}% of the time (shaded). The blue lines use only GPS speed, heading rate and baro, so most of the gap between red and blue is estimator error; the GPS bank assumes a coordinated turn and carries some wind error.`;
}
function build(){
  const D=ALL[F], S=series(D), L=D.launch, end=S.N-1;
  stats(D,S);
  const ink=dark()?'#e8eaef':'#10131a', mute=dark()?'#9aa2b1':'#5b6270', grid=dark()?'#2a303b':'#e3e5ea', red=dark()?'#ff5d6a':'#c1121f', blue=dark()?'#6fb3ff':'#0b4f8a', mid=dark()?'#d9dce3':'#f2f2f2';
  drawTS(D,S,ink,mute,grid,red,blue);
  const i0=showPre?0:Math.max(0,L-1), idx=[...Array(S.N).keys()].slice(i0);
  const cval=i=>colorBy==='roll'?D.roll[i]:colorBy==='err'?S.err[i]:D.v[i];
  const div=colorBy!=='speed', cs=div?[[0,blue],[0.5,mid],[1,red]]:[[0,blue],[1,red]], cmin=div?(colorBy==='err'?-60:-90):0, cmax=div?(colorBy==='err'?60:90):16;
  const ctitle=colorBy==='roll'?'roll °':colorBy==='err'?'error °':'m/s';
  const cbar={title:{text:ctitle,font:{color:mute}},tickfont:{color:mute},thickness:12,len:0.6,x:1.02};
  const tr=[];
  tr.push({type:'scatter3d',mode:'lines',x:idx.map(i=>D.e[i]),y:idx.map(i=>D.n[i]),z:idx.map(i=>D.z[i]),
    line:{width:att==='off'?7:2,color:idx.map(cval),colorscale:cs,cmin,cmax,showscale:att==='off',colorbar:cbar},
    text:idx.map(i=>hover(D,S,i)),hoverinfo:'text'});
  tr.push({type:'scatter3d',mode:'lines',x:idx.map(i=>D.e[i]),y:idx.map(i=>D.n[i]),z:idx.map(()=>0),line:{width:2,color:grid},hoverinfo:'skip'});
  if(att!=='off'){
    const zk=1;  // true vertical scale
    const R=resample(D,S,Math.max(i0,L)), M=R.t.length, W=__WIDTH__/2, EPS=0.07, X=[],Y=[],Z=[],Xb=[],Yb=[],Zb=[],C=[],I=[],J=[],K=[],T=[],Lx=[],Ly=[],Lz=[],Rx=[],Ry=[],Rz=[];
    for(let i=0;i<M;i++){
      const ps=R.hd[i]*Math.PI/180, th=R.pitch[i]*Math.PI/180, ph=R.roll[i]*Math.PI/180;
      const rE=Math.sin(ps)*Math.sin(th)*Math.sin(ph)+Math.cos(ps)*Math.cos(ph);
      const rN=Math.cos(ps)*Math.sin(th)*Math.sin(ph)-Math.sin(ps)*Math.cos(ph);
      const rU=-Math.cos(th)*Math.sin(ph)*zk, v=X.length;
      const uE=-(Math.sin(ps)*Math.sin(th)*Math.cos(ph)-Math.cos(ps)*Math.sin(ph));
      const uN=-(Math.cos(ps)*Math.sin(th)*Math.cos(ph)+Math.sin(ps)*Math.sin(ph));
      const uU=Math.cos(th)*Math.cos(ph)*zk;
      const Wi=W*Math.min(1,(R.t[i]-R.t[0])/0.3);  // taper the ribbon in over the throw
      Lx.push(R.e[i]-Wi*rE);Ly.push(R.n[i]-Wi*rN);Lz.push(R.z[i]-Wi*rU);Rx.push(R.e[i]+Wi*rE);Ry.push(R.n[i]+Wi*rN);Rz.push(R.z[i]+Wi*rU);
      for(const [sg,AX,AY,AZ] of [[1,X,Y,Z],[-1,Xb,Yb,Zb]]){
        const oE=sg*EPS*uE,oN=sg*EPS*uN,oU=sg*EPS*uU;
        AX.push(R.e[i]-Wi*rE+oE,R.e[i]+Wi*rE+oE);AY.push(R.n[i]-Wi*rN+oN,R.n[i]+Wi*rN+oN);AZ.push(R.z[i]-Wi*rU+oU,R.z[i]+Wi*rU+oU);
      }
      const c=colorBy==='roll'?R.lroll[i]:colorBy==='err'?R.err[i]:R.v[i];C.push(c,c);
      const lab=`t ${fmt(R.t[i],2)} s${R.interp[i]?' · <i>interpolated across dropout</i>':''}<br>ribbon (${att==='gps'?'GPS-implied':'logged, smoothed'}): roll ${fmt(R.roll[i])}° · pitch ${fmt(R.pitch[i])}°<br>nearest logged sample:<br>`+hover(D,S,R.near[i]);
      T.push(lab,lab);
      if(i>0){I.push(v-2,v-1);J.push(v-1,v+1);K.push(v,v);}
    }
    tr.push({type:'mesh3d',x:X,y:Y,z:Z,i:I,j:J,k:K,intensity:C,colorscale:cs,cmin,cmax,showscale:true,colorbar:cbar,
      lighting:{ambient:0.65,diffuse:0.6,specular:0.15,roughness:0.6},lightposition:{x:100,y:200,z:1000},text:T,hoverinfo:'text'});
    tr.push({type:'mesh3d',x:Xb,y:Yb,z:Zb,i:I,j:J,k:K,color:dark()?'#6b717c':'#a3a8b0',
      lighting:{ambient:0.7,diffuse:0.5,specular:0.05,roughness:0.8},lightposition:{x:100,y:200,z:1000},text:T,hoverinfo:'text'});
    const TT=T.filter((_,j)=>j%2===0);
    for(const [x,y,z] of [[Lx,Ly,Lz],[Rx,Ry,Rz]])tr.push({type:'scatter3d',mode:'lines',x,y,z,line:{width:4,color:blue},text:TT,hoverinfo:'text'});
    tr[0].x=R.e;tr[0].y=R.n;tr[0].z=R.z;tr[0].line.color=R.v.map((_,i)=>colorBy==='roll'?R.lroll[i]:colorBy==='err'?R.err[i]:R.v[i]);tr[0].text=TT;
    tr[1].x=R.e;tr[1].y=R.n;tr[1].z=R.z.map(()=>0);
  }
  const pt=(i,label,c,sym)=>({type:'scatter3d',mode:'markers+text',x:[D.e[i]],y:[D.n[i]],z:[D.z[i]],marker:{size:6,color:c,symbol:sym},text:[label],textposition:'top center',textfont:{color:ink,size:13},hovertext:[hover(D,S,i)],hoverinfo:'text'});
  tr.push(pt(L,'Launch',blue,'circle'));
  if(D.impact!=null)tr.push(pt(D.impact,'Impact',red,'x'));
  tr.push(pt(end,D.impact!=null?'':'Log ends',red,'diamond'));
  const ax=t=>({title:{text:t,font:{color:mute}},color:mute,gridcolor:grid,zerolinecolor:grid,showbackground:false});
  Plotly.react('plot',tr,{paper_bgcolor:'rgba(0,0,0,0)',font:{family:'Literata, Georgia, serif',color:ink},showlegend:false,margin:{l:0,r:0,t:0,b:0},
    scene:{xaxis:ax('East (m)'),yaxis:ax('North (m)'),zaxis:ax('Alt (m)'),aspectmode:'data',camera:cam}},{responsive:true,displaylogo:false});
}
const P=document.getElementById('plot');
function keepCam(){try{cam=P._fullLayout.scene.camera}catch(e){}}
const radio=(ids,set)=>ids.forEach(id=>document.getElementById(id).addEventListener('click',()=>{ids.forEach(j=>document.getElementById(j).setAttribute('aria-pressed',j===id));set(id);keepCam();build()}));
const FB=document.getElementById('flightBtns');
for(const k of Object.keys(ALL)){const b=document.createElement('button');b.id='fl_'+k;b.textContent=ALL[k].label;b.setAttribute('aria-pressed',String(k===F));FB.appendChild(b)}
radio(Object.keys(ALL).map(k=>'fl_'+k),id=>F=id.slice(3));
radio(['aLog','aGps','aOff'],id=>att={aLog:'log',aGps:'gps',aOff:'off'}[id]);
radio(['cV','cR','cE'],id=>colorBy={cV:'speed',cR:'roll',cE:'err'}[id]);
const tog=(id,f)=>document.getElementById(id).addEventListener('click',e=>{f();e.currentTarget.setAttribute('aria-pressed',e.currentTarget.getAttribute('aria-pressed')!=='true');keepCam();build()});
tog('bPre',()=>showPre=!showPre);
document.getElementById('bTop').addEventListener('click',()=>{cam={eye:{x:0,y:0,z:2.2},up:{x:0,y:1,z:0}};build()});
document.getElementById('bIso').addEventListener('click',()=>{cam={eye:{x:1.4,y:-1.5,z:0.8}};build()});
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',()=>{keepCam();build()});
new MutationObserver(()=>{keepCam();build()}).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
build();
}
</script></body></html>
'''

if __name__ == "__main__":
    main()
