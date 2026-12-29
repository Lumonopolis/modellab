"""Self-contained zero-CDN interactive SVG HTML comparator for `modellab train-forensics --html`."""

import json
import math
from pathlib import Path

from . import train_forensics as TF

_PALETTE = ("#1d4ed8", "#0f766e", "#b45309", "#9333ea", "#be123c", "#0369a1", "#4d7c0f", "#c2410c")


def _safe_json_for_script(obj):
    raw = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _downsample(pairs, limit=260):
    """Preserve first, last, min, max, and evenly spaced points so large runs stay crisp and compact."""
    if len(pairs) <= limit:
        return pairs
    keep = {0, len(pairs) - 1}
    vals = [p[1] for p in pairs]
    keep.add(vals.index(min(vals)))
    keep.add(vals.index(max(vals)))
    step = (len(pairs) - 1) / float(limit - 1)
    for i in range(limit):
        keep.add(int(round(i * step)))
    return [pairs[i] for i in sorted(keep)]


def _finite_pairs(pts, getter):
    out = []
    for pt in pts:
        v = getter(pt)
        if v is not None and math.isfinite(v) and math.isfinite(pt["x"]):
            out.append([round(float(pt["x"]), 4), round(float(v), 5)])
    return _downsample(out)


def _build_payload(result, analyses):
    runs_out = []
    all_metrics = list(result.get("comparison", {}).get("shared_metrics", []))
    for idx, (r, a) in enumerate(zip(result["runs"], analyses)):
        pts = a["_points"]
        tr = _finite_pairs(pts, lambda p: p["train_loss"])
        vl = _finite_pairs(pts, lambda p: p["val_loss"])
        dur = _finite_pairs(pts, lambda p: p["sec"])
        if len(dur) < 2:
            dur = _finite_pairs(pts, lambda p: (1.0 / p["it_s"]) if (p["it_s"] is not None and p["it_s"] > 0) else None)
        mem = _finite_pairs(pts, lambda p: p["mem_gb"] if (p["mem_gb"] is not None and p["mem_gb"] > 0) else None)
        m_series = {}
        for mk in all_metrics:
            if mk == "val_loss":
                s = vl
            elif mk == "lr":
                s = _finite_pairs(pts, lambda p: p["lr"])
            else:
                s = _finite_pairs(pts, lambda p, k=mk: p["metrics"].get(k))
            if s:
                m_series[mk] = s
        sg = r.get("shared_gpu") or {}
        sg_txt = ""
        if sg:
            parts = []
            if sg.get("runs"):
                parts.append("runs: " + ",".join(sg["runs"][:3]))
            if sg.get("outside"):
                parts.append(", ".join(f"{o.get('name')} {o.get('gpu_seconds')}s" for o in sg["outside"][:2]))
            sg_txt = "; ".join(parts)
        runs_out.append({
            "i": idx,
            "id": r["id"],
            "name": r["name"],
            "col": _PALETTE[idx % len(_PALETTE)],
            "st": r["state"],
            "ec": r["exit_code"],
            "xk": r["x_kind"],
            "n": r["n_points"],
            "wall": r["wall_s"],
            "b_gb": r["budget_gb"],
            "p_gb": r["peak_gb"],
            "p_rat": r["peak_budget_ratio"],
            "sg": sg_txt,
            "med_s": r["median_step_s"],
            "su": r["step_unit"],
            "slow": r["slowdown_ratio"],
            "btr": r["best_train_loss"],
            "bvl": r["best_val_loss"],
            "pm": r["primary_metric"],
            "fl": [{"k": f["kind"], "s": f["severity"], "d": f["detail"]} for f in r["flags"]],
            "an": [{"x": round(float(an["x"]), 4), "k": an["kind"], "d": an["detail"]} for an in r["anomalies"] if math.isfinite(an["x"])],
            "tr": tr,
            "vl": vl,
            "dur": dur,
            "mem": mem,
            "ms": m_series,
        })

    # Choose default metric for Chart 2 (prefer primary comparison metric, else first shared metric)
    cmp_m = (result.get("comparison") or {}).get("primary_metric")
    if cmp_m and cmp_m not in all_metrics and any(cmp_m in r["ms"] for r in runs_out):
        all_metrics.insert(0, cmp_m)
    default_metric = cmp_m if (cmp_m in all_metrics) else (all_metrics[0] if all_metrics else "")

    max_peak = max((r["p_gb"] for r in runs_out if r["p_gb"] is not None), default=None)
    max_rat = max((r["p_rat"] for r in runs_out if r["p_rat"] is not None), default=None)
    worst_slow = max((r["slow"] for r in runs_out if r["slow"] is not None), default=None)
    med_steps = [r["med_s"] for r in runs_out if r["med_s"] is not None]

    m_hib = {}
    for mk in all_metrics:
        vals = [p[1] for r in runs_out for p in r["ms"].get(mk, ())]
        m_hib[mk] = False if mk in ("val_loss", "train_loss") else TF._metric_higher_is_better(mk, vals)

    name_to_ri = {r["name"]: r["i"] for r in runs_out}
    return {
        "passed": bool(result["passed"]),
        "n_findings": len(result["findings"]),
        "runs": runs_out,
        "metrics": all_metrics,
        "m_hib": m_hib,
        "def_m": default_metric,
        "ranking": (result.get("comparison") or {}).get("ranking") or [],
        "findings": [{"ri": name_to_ri.get(f["run"], -1), "r": f["run"], "k": f["kind"], "s": f["severity"], "d": f["detail"]} for f in result["findings"]],
        "unchecked": list(result.get("unchecked", [])),
        "exec": {
            "max_peak": max_peak,
            "max_rat": max_rat,
            "worst_slow": worst_slow,
            "med_step": round(sum(med_steps) / len(med_steps), 2) if med_steps else None,
            "step_u": runs_out[0]["su"] if runs_out else "s",
        },
    }


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ModelLab Train Forensics</title>
<style>
:root{--bg:#f7f6f2;--card:#fff;--surf:#f2f0ea;--ink:#141413;--mut:#57534e;--bd:#e4e1d8;--ok:#0f766e;--okbg:#ecfdf5;--warn:#b45309;--warnbg:#fffbeb;--bad:#b91c1c;--badbg:#fef2f2;--acc:#1d4ed8;--accbg:#eff6ff;--mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;--sans:ui-sans-serif,-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",sans-serif}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--sans);-webkit-font-smoothing:antialiased}
.wrap{max-width:1360px;margin:0 auto;padding:20px 18px 48px}
.hdr{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:18px;padding-bottom:14px;border-bottom:1px solid var(--bd)}
.hdr-l{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
h1{margin:0;font-size:19px;font-weight:700;letter-spacing:-.02em}
.pill{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:99px;font:600 12px/1.2 var(--mono);border:1px solid transparent}
.pill.ok{background:var(--okbg);color:var(--ok);border-color:#a7f3d0}
.pill.bad{background:var(--badbg);color:var(--bad);border-color:#fecaca}
.pill.warn{background:var(--warnbg);color:var(--warn);border-color:#fde68a}
.pill.neu{background:var(--surf);color:var(--mut);border-color:var(--bd)}
.meta{color:var(--mut);font:12px var(--mono)}
.exec{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:18px}
.ec{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px 15px;text-align:left;cursor:pointer;font:inherit;color:inherit;width:100%;transition:border-color .15s}
.ec:hover{border-color:var(--ink)}
.ec.bad{border-left:3px solid var(--bad)}.ec.warn{border-left:3px solid var(--warn)}.ec.ok{border-left:3px solid var(--ok)}
.ec-t{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;color:var(--mut);margin-bottom:6px}
.ec-v{font:700 21px/1.15 var(--mono);font-variant-numeric:tabular-nums;margin-bottom:4px;overflow-wrap:anywhere}
.ec-s{font-size:12px;color:var(--mut);line-height:1.35}
.sec{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:16px;margin-bottom:16px}
.sec-h{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.sec-h h2{margin:0;font-size:15px;font-weight:700;letter-spacing:-.01em}
.scr{overflow-x:auto;max-width:100%}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;border-bottom:1px solid var(--bd);text-align:left;vertical-align:middle}
th{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);background:var(--surf);white-space:nowrap}
td.num,th.num{text-align:right;font-family:var(--mono)}
tr.rr{cursor:pointer;transition:opacity .12s,background .12s}
tr.rr:hover{background:var(--bg)}
tr.rr.off{opacity:.38}
tr.rr.hi{background:var(--accbg)}
tr:last-child td{border-bottom:none}
.sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:7px;vertical-align:middle}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{display:inline-block;padding:2px 6px;border-radius:5px;font:500 11px/1.2 var(--mono);background:var(--surf);color:var(--ink);border:1px solid var(--bd);white-space:nowrap}
.chip.bad{background:var(--badbg);color:var(--bad);border-color:#fecaca}
.chip.warn{background:var(--warnbg);color:var(--warn);border-color:#fde68a}
.chip.ok{background:var(--okbg);color:var(--ok);border-color:#a7f3d0}
.grid2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-bottom:16px}
.grid2 .sec{margin-bottom:0}
.ctl{display:flex;flex-wrap:wrap;align-items:center;gap:6px}
.btn,.sel{padding:5px 9px;border:1px solid var(--bd);border-radius:7px;background:var(--surf);color:var(--ink);font:600 12px var(--sans);cursor:pointer}
.btn.on{background:var(--ink);color:#fff;border-color:var(--ink)}
.btn:disabled{opacity:.4;cursor:not-allowed}
.sel{background:#fff}
.cbox{position:relative;width:100%}
.cbox svg{display:block;width:100%;height:auto}
.tip{position:absolute;pointer-events:none;background:rgba(20,20,19,.93);color:#fff;padding:7px 9px;border-radius:7px;font:11.5px/1.45 var(--mono);z-index:10;display:none;max-width:260px;box-shadow:0 4px 16px rgba(0,0,0,.2)}
.leg{display:flex;flex-wrap:wrap;gap:10px;margin-top:8px;font:11.5px var(--mono);color:var(--mut)}
.flist{display:grid;gap:8px}
.fcard{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:10px 12px;border-radius:8px;border:1px solid var(--bd);background:var(--bg);cursor:pointer;text-align:left;width:100%;font:inherit;color:inherit}
.fcard:hover{border-color:var(--ink)}
.fcard.critical,.fcard.high{border-left:3px solid var(--bad)}
.fcard.medium{border-left:3px solid var(--warn)}
.empty{padding:24px;text-align:center;color:var(--mut);font-size:13px;border:1px dashed var(--bd);border-radius:8px}
.unc summary{cursor:pointer;font:600 13px var(--sans);color:var(--ink)}
.unc ul{margin:8px 0 0;padding-left:18px;font:12px/1.55 var(--mono);color:var(--mut)}
@media(max-width:960px){.exec{grid-template-columns:repeat(2,minmax(0,1fr))}.grid2{grid-template-columns:1fr}}
@media(max-width:560px){.wrap{padding:14px 12px 36px}.exec{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap" id="app"></div>
<script type="application/json" id="train-forensics-data">__DATA__</script>
<script>
(()=>{
const D=JSON.parse(document.getElementById("train-forensics-data").textContent);
const $=s=>document.querySelector(s);
const esc=s=>String(s==null?"":s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const dur=s=>s==null?"—":(s<60?s.toFixed(1)+"s":(s<3600?(s/60).toFixed(1)+"m":(s/3600).toFixed(2)+"h"));
const num=v=>(typeof v!=="number"||!Number.isFinite(v))?"—":(Math.abs(v)>=100?v.toFixed(1):(Math.abs(v)>=1?v.toFixed(3):(Math.abs(v)<1e-3&&v!==0?v.toExponential(2):v.toFixed(4))));
const S={hid:new Set(),hi:null,logY:false,metric:D.def_m,prof:"dur"};
const visRuns=()=>D.runs.filter(r=>!S.hid.has(r.i));

function buildSVG(id,series,opts){
  const W=opts.W||560,H=opts.H||260,P={l:58,r:24,t:16,b:40},iw=W-P.l-P.r,ih=H-P.t-P.b;
  const pts=series.flatMap(s=>s.pts);
  if(!pts.length)return `<div class="empty">${esc(opts.empty||"No telemetry points for this chart.")}</div>`;
  let xMin=Infinity,xMax=-Infinity,yMin=Infinity,yMax=-Infinity;
  const useLog=Boolean(opts.logY&&pts.every(p=>p[1]>0));
  const ty=v=>useLog?Math.log10(v):v;
  pts.forEach(([x,y])=>{
    if(x<xMin)xMin=x;if(x>xMax)xMax=x;
    const yv=ty(y);if(yv<yMin)yMin=yv;if(yv>yMax)yMax=yv;
  });
  if(xMin===xMax){xMin-=1;xMax+=1;}
  if(yMin===yMax){const d=Math.abs(yMin)*0.1||1;yMin-=d;yMax+=d;}
  else{const pad=(yMax-yMin)*0.08;yMin-=pad;yMax+=pad;}
  const sx=x=>P.l+((x-xMin)/(xMax-xMin))*iw;
  const sy=y=>P.t+ih-((ty(y)-yMin)/(yMax-yMin))*ih;
  let g="";
  for(let i=0;i<=4;i++){
    const f=i/4,yv=yMin+(yMax-yMin)*(1-f),yy=P.t+ih*f,disp=useLog?Math.pow(10,yv):yv;
    g+=`<line x1="${P.l}" y1="${yy.toFixed(1)}" x2="${W-P.r}" y2="${yy.toFixed(1)}" stroke="#e4e1d8" stroke-dasharray="2,3"/>`;
    g+=`<text x="${P.l-6}" y="${(yy+4).toFixed(1)}" text-anchor="end" font-size="10.5" font-family="ui-monospace,Menlo,monospace" fill="#57534e">${esc(num(disp))}</text>`;
  }
  for(let i=0;i<=4;i++){
    const f=i/4,xv=xMin+(xMax-xMin)*f,xx=P.l+iw*f;
    g+=`<text x="${xx.toFixed(1)}" y="${H-20}" text-anchor="middle" font-size="10.5" font-family="ui-monospace,Menlo,monospace" fill="#57534e">${esc(Math.abs(xv-Math.round(xv))<1e-3?String(Math.round(xv)):xv.toFixed(1))}</text>`;
  }
  if(opts.xLabel)g+=`<text x="${(P.l+iw/2).toFixed(1)}" y="${H-4}" text-anchor="middle" font-size="10.5" font-family="ui-monospace,Menlo,monospace" fill="#57534e">${esc(opts.xLabel)}</text>`;
  let paths="",pins="";
  series.forEach(s=>{
    if(!s.pts.length)return;
    const d=s.pts.map(([x,y],i)=>(i?"L":"M")+sx(x).toFixed(1)+","+sy(y).toFixed(1)).join(" ");
    const op=S.hi!=null&&S.hi!==s.ri?0.25:0.95;
    const sw=S.hi===s.ri?2.8:(s.dash?1.8:2.1);
    paths+=`<path d="${d}" fill="none" stroke="${s.col}" stroke-width="${sw}" opacity="${op}"${s.dash?' stroke-dasharray="5,4"':""}/>`;
    if(s.pts.length===1){
      paths+=`<circle cx="${sx(s.pts[0][0]).toFixed(1)}" cy="${sy(s.pts[0][1]).toFixed(1)}" r="3.5" fill="${s.col}"/>`;
    }
    if(s.pin){
      const px=sx(s.pin[0]).toFixed(1),py=sy(s.pin[1]).toFixed(1);
      pins+=`<circle cx="${px}" cy="${py}" r="4.5" fill="#fff" stroke="${s.col}" stroke-width="2"/><text x="${px}" y="${(Number(py)-7).toFixed(1)}" text-anchor="middle" font-size="10" fill="${s.col}">★</text>`;
    }
    (s.anoms||[]).forEach(a=>{
      const pt=s.pts.reduce((b,c)=>Math.abs(c[0]-a.x)<Math.abs(b[0]-a.x)?c:b,s.pts[0]);
      if(pt&&Math.abs(pt[0]-a.x)<=Math.max((xMax-xMin)*0.08,1)){
        pins+=`<circle cx="${sx(pt[0]).toFixed(1)}" cy="${sy(pt[1]).toFixed(1)}" r="4.5" fill="#b91c1c" stroke="#fff" stroke-width="1.5"><title>${esc(a.d)}</title></circle>`;
      }
    });
  });
  return `<div class="cbox" data-chart="${id}" data-xmin="${xMin}" data-xmax="${xMax}" data-pl="${P.l}" data-iw="${iw}" data-w="${W}">
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opts.aria||id)}">${g}${paths}${pins}
      <line class="xh" x1="${P.l}" y1="${P.t}" x2="${P.l}" y2="${P.t+ih}" stroke="#141413" stroke-width="1" stroke-dasharray="3,3" opacity="0"/>
      <rect x="${P.l}" y="${P.t}" width="${iw}" height="${ih}" fill="transparent" class="hit"/>
    </svg><div class="tip"></div></div>`;
}

function buildRamBars(runs){
  const withRam=runs.filter(r=>r.p_gb!=null);
  if(!withRam.length)return `<div class="empty">No peak memory telemetry recorded.</div>`;
  const maxV=Math.max(...withRam.map(r=>Math.max(r.p_gb||0,r.b_gb||0)),1);
  return `<div style="display:grid;gap:10px;padding:6px 0">${withRam.map(r=>{
    const pw=Math.min(100,(r.p_gb/maxV)*100).toFixed(1);
    const bw=r.b_gb?Math.min(100,(r.b_gb/maxV)*100).toFixed(1):null;
    const bad=r.p_rat!=null&&r.p_rat>=0.9;
    return `<div><div style="display:flex;justify-content:space-between;font:12px var(--mono);margin-bottom:3px"><span><span class="sw" style="background:${r.col}"></span>${esc(r.name)}</span><span>${r.p_gb.toFixed(2)} GiB${r.b_gb?` / ${r.b_gb.toFixed(1)} GiB (${(r.p_rat*100).toFixed(0)}%)`:""}</span></div><div style="position:relative;height:14px;background:var(--surf);border-radius:5px;border:1px solid var(--bd);overflow:hidden"><div style="height:100%;width:${pw}%;background:${bad?"var(--bad)":r.col};border-radius:4px"></div>${bw?`<div style="position:absolute;top:0;bottom:0;left:${bw}%;width:2px;background:var(--ink)" title="Budget"></div>`:""}</div></div>`;
  }).join("")}</div>`;
}

let chartData={};
function render(){
  const E=D.exec,vr=visRuns();
  const topRk=D.ranking[0]||null;
  const fCls=D.n_findings?"bad":"ok";
  const mCls=E.max_rat!=null?(E.max_rat>=0.9?"bad":"ok"):"";
  const sCls=E.worst_slow!=null?(E.worst_slow>=1.5?"warn":"ok"):"";
  const canLog=vr.some(r=>r.tr.length||r.vl.length)&&vr.every(r=>r.tr.every(p=>p[1]>0)&&r.vl.every(p=>p[1]>0));
  if(!canLog&&S.logY)S.logY=false;

  let h=`<div class="hdr"><div class="hdr-l"><h1>ModelLab Train Forensics</h1><span class="pill ${fCls}">${D.passed?"CLEAN":`FLAGGED · ${D.n_findings}`}</span></div><div class="meta">${D.runs.length} run${D.runs.length===1?"":"s"}${D.metrics.length?` · ${D.metrics.length} metric${D.metrics.length===1?"":"s"}`:""}</div></div>`;
  h+=`<div class="exec">
    <button class="ec ${fCls}" data-jump="#sec-find"><div class="ec-t">Training Pathologies</div><div class="ec-v">${D.n_findings}</div><div class="ec-s">${D.n_findings?`${D.findings.filter(f=>f.s==="critical"||f.s==="high").length} critical/high · click to inspect`:"No NaN, plateau, overfit, OOM, or throttle flags"}</div></button>
    <button class="ec ok" data-jump="#sec-m"><div class="ec-t">${esc(topRk?topRk.metric:"Primary Metric")}</div><div class="ec-v">${topRk?esc(num(topRk.best_value)):"—"}</div><div class="ec-s">${topRk?`${esc(topRk.run)} @ ${esc(topRk.best_x)}`:"No validation metric logged"}</div></button>
    <button class="ec ${mCls}" data-jump="#sec-p"><div class="ec-t">Peak Memory</div><div class="ec-v">${E.max_peak!=null?E.max_peak.toFixed(2)+" GiB":"—"}</div><div class="ec-s">${E.max_rat!=null?`peak ${(E.max_rat*100).toFixed(1)}% of budget`:"Budget ratio unchecked"}</div></button>
    <button class="ec ${sCls}" data-jump="#sec-p"><div class="ec-t">Step Time &amp; Throttle</div><div class="ec-v">${E.med_step!=null?esc(E.med_step.toFixed(1)+E.step_u):"—"}</div><div class="ec-s">${E.worst_slow!=null?`max slowdown ${E.worst_slow.toFixed(2)}×`:"No timing series"}</div></button>
  </div>`;

  h+=`<section class="sec" id="sec-runs"><div class="sec-h"><h2>Runs Comparator</h2><span class="meta">Click a row to toggle curve visibility</span></div><div class="scr"><table><thead><tr><th>Run</th><th>State</th><th class="num">Pts</th><th class="num">Wall</th><th class="num">Best Train</th><th class="num">Best Val / Metric</th><th class="num">Peak RAM</th><th class="num">Step</th><th>Flags</th></tr></thead><tbody>`;
  D.runs.forEach(r=>{
    const off=S.hid.has(r.i),hi=S.hi===r.i;
    const bvl=r.pm?`${num(r.pm.best_value)} @${r.pm.best_x}`:(r.bvl?`${num(r.bvl.value)} @${r.bvl.x}`:"—");
    const ram=r.p_gb!=null?`${r.p_gb.toFixed(1)}G${r.p_rat!=null?` (${Math.round(r.p_rat*100)}%)`:""}`:"—";
    const stCls=r.st==="exited"&&r.ec===0?"ok":(r.st==="running"?"warn":"bad");
    h+=`<tr class="rr${off?" off":""}${hi?" hi":""}" data-tog="${r.i}"><td><span class="sw" style="background:${r.col}"></span><strong style="font-family:var(--mono)">${esc(r.name)}</strong>${r.sg?`<div class="meta">shared_gpu: ${esc(r.sg)}</div>`:""}</td><td><span class="chip ${stCls}">${esc(r.st)}${r.ec!=null&&r.ec!==0?` (${esc(r.ec)})`:""}</span></td><td class="num">${r.n}</td><td class="num">${dur(r.wall)}</td><td class="num">${r.btr?num(r.btr.value):"—"}</td><td class="num" title="${esc(r.pm?r.pm.name:"")}">${esc(bvl)}</td><td class="num"${r.p_rat>=0.9?' style="color:var(--bad);font-weight:700"':""}>${ram}</td><td class="num"${r.slow>=1.5?' style="color:var(--warn);font-weight:700"':""}>${r.med_s!=null?esc(r.med_s.toFixed(1)+r.su):"—"}</td><td><div class="chips">${r.fl.length?r.fl.map(f=>`<span class="chip ${f.s==="medium"?"warn":"bad"}">${esc(f.k)}</span>`).join(""):`<span class="chip ok">clean</span>`}</div></td></tr>`;
  });
  h+=`</tbody></table></div></section>`;

  const lossSeries=[];
  vr.forEach(r=>{
    if(r.tr.length)lossSeries.push({ri:r.i,name:r.name+" (train)",col:r.col,dash:false,pts:r.tr,anoms:r.an.filter(a=>a.k==="loss_spike"||a.k==="nan_or_inf_loss"||a.k==="loss_plateau")});
    if(r.vl.length){
      const bp=r.vl.reduce((b,c)=>c[1]<b[1]?c:b,r.vl[0]);
      lossSeries.push({ri:r.i,name:r.name+" (val)",col:r.col,dash:true,pts:r.vl,pin:bp,anoms:r.an.filter(a=>a.k==="overfit_divergence")});
    }
  });
  const mSeries=[];
  if(S.metric){
    vr.forEach(r=>{
      const pts=r.ms[S.metric];
      if(pts&&pts.length){
        const hib=D.m_hib&&S.metric in D.m_hib?D.m_hib[S.metric]:(r.pm&&r.pm.name===S.metric?r.pm.higher_is_better:true);
        const bp=pts.reduce((b,c)=>(hib?c[1]>b[1]:c[1]<b[1])?c:b,pts[0]);
        mSeries.push({ri:r.i,name:r.name,col:r.col,dash:false,pts,pin:bp,anoms:r.an.filter(a=>a.k==="best_checkpoint_mismatch")});
      }
    });
  }
  const durSeries=vr.filter(r=>r.dur.length).map(r=>({ri:r.i,name:r.name,col:r.col,dash:false,pts:r.dur,anoms:r.an.filter(a=>a.k==="step_time_throttling")}));
  const memSeries=vr.filter(r=>r.mem.length).map(r=>({ri:r.i,name:r.name,col:r.col,dash:false,pts:r.mem,anoms:r.an.filter(a=>a.k==="memory_leak_growth")}));
  chartData={loss:lossSeries,metric:mSeries,prof:S.prof==="mem"?memSeries:durSeries};

  const xLb=vr[0]?vr[0].xk:"step";
  h+=`<section class="sec" id="sec-loss"><div class="sec-h"><h2>Train &amp; Validation Loss</h2><div class="ctl"><button class="btn${!S.logY?" on":""}" data-logy="0">Linear</button><button class="btn${S.logY?" on":""}" data-logy="1"${canLog?"":" disabled title='Requires positive losses'"}>Log Y</button></div></div>`;
  h+=buildSVG("loss",lossSeries,{W:1120,H:310,logY:S.logY,xLabel:xLb,aria:"Train and validation loss curves",empty:"No train or validation loss curves parsed."});
  h+=`<div class="leg"><span>Solid = train_loss</span><span>Dashed = val_loss</span><span>★ = best val</span><span style="color:var(--bad)">● = anomaly</span></div></section>`;

  h+=`<div class="grid2"><section class="sec" id="sec-m"><div class="sec-h"><h2>Validation &amp; Auxiliary Metrics</h2><div class="ctl">${D.metrics.length?`<select class="sel" id="msel">${D.metrics.map(m=>`<option value="${esc(m)}"${m===S.metric?" selected":""}>${esc(m)}</option>`).join("")}</select>`:""}</div></div>`;
  h+=buildSVG("metric",mSeries,{xLabel:xLb,aria:"Validation metric curves",empty:"No validation or auxiliary metrics logged."});
  h+=`</section><section class="sec" id="sec-p"><div class="sec-h"><h2>Step Time &amp; Memory Profile</h2><div class="ctl"><button class="btn${S.prof==="dur"?" on":""}" data-prof="dur">Step Time</button><button class="btn${S.prof==="mem"?" on":""}" data-prof="mem">Memory (GiB)</button></div></div>`;
  h+=S.prof==="mem"?(memSeries.length?buildSVG("prof",memSeries,{xLabel:xLb,aria:"Memory profile"}):buildRamBars(vr)):buildSVG("prof",durSeries,{xLabel:xLb,aria:"Step duration profile",empty:"No per-step or per-epoch timing logged."});
  h+=`</section></div>`;

  h+=`<section class="sec" id="sec-find"><div class="sec-h"><h2>Pathology Findings</h2><span class="meta">${D.n_findings} flag${D.n_findings===1?"":"s"}${S.hi!=null&&D.runs[S.hi]?` · highlighting ${esc(D.runs[S.hi].name)}`:""}</span></div>`;
  if(!D.findings.length){
    h+=`<div class="empty">All audited checks passed cleanly across ${D.runs.length} run${D.runs.length===1?"":"s"}.</div>`;
  }else{
    h+=`<div class="flist">${D.findings.map(f=>{
      const ri=typeof f.ri==="number"?f.ri:D.runs.findIndex(r=>r.name===f.r);
      return `<button class="fcard ${esc(f.s)}"${ri>=0?` data-hi="${ri}"`:' disabled style="cursor:default"'}><span class="chip ${f.s==="medium"?"warn":"bad"}">${esc(f.k)}</span><strong style="font-family:var(--mono);font-size:12px">${esc(f.r)}</strong><span style="font-size:13px">${esc(f.d)}</span></button>`;
    }).join("")}</div>`;
  }
  h+=`</section>`;

  if(D.unchecked.length){
    h+=`<section class="sec unc"><details><summary>Audit notes &amp; unchecked items (${D.unchecked.length})</summary><ul>${D.unchecked.map(u=>`<li>${esc(u)}</li>`).join("")}</ul></details></section>`;
  }
  $("#app").innerHTML=h;
}

document.addEventListener("click",e=>{
  const jp=e.target.closest("[data-jump]");
  if(jp){const t=$(jp.dataset.jump);if(t)t.scrollIntoView({behavior:"smooth"});return;}
  const tg=e.target.closest("[data-tog]");
  if(tg){const i=Number(tg.dataset.tog);if(S.hid.has(i))S.hid.delete(i);else if(visRuns().length>1)S.hid.add(i);render();return;}
  const ly=e.target.closest("[data-logy]");
  if(ly&&!ly.disabled){S.logY=ly.dataset.logy==="1";render();return;}
  const pr=e.target.closest("[data-prof]");
  if(pr){S.prof=pr.dataset.prof;render();return;}
  const hi=e.target.closest("[data-hi]");
  if(hi){const i=Number(hi.dataset.hi);if(i<0||!D.runs[i])return;S.hi=S.hi===i?null:i;S.hid.delete(i);render();$("#sec-loss").scrollIntoView({behavior:"smooth"});}
});
document.addEventListener("change",e=>{if(e.target.id==="msel"){S.metric=e.target.value;render();}});
document.addEventListener("mousemove",e=>{
  const box=e.target.closest(".cbox");
  document.querySelectorAll(".cbox").forEach(b=>{if(b!==box){const t=b.querySelector(".tip");if(t)t.style.display="none";const x=b.querySelector(".xh");if(x)x.setAttribute("opacity","0");}});
  if(!box)return;
  const svg=box.querySelector("svg"),tip=box.querySelector(".tip"),xh=box.querySelector(".xh");
  if(!svg||!tip||!xh)return;
  const rc=svg.getBoundingClientRect(),W=Number(box.dataset.w),pl=Number(box.dataset.pl),iw=Number(box.dataset.iw);
  const mx=((e.clientX-rc.left)/rc.width)*W;
  if(mx<pl||mx>pl+iw){tip.style.display="none";xh.setAttribute("opacity","0");return;}
  const xMin=Number(box.dataset.xmin),xMax=Number(box.dataset.xmax),xv=xMin+((mx-pl)/iw)*(xMax-xMin);
  xh.setAttribute("x1",mx.toFixed(1));xh.setAttribute("x2",mx.toFixed(1));xh.setAttribute("opacity","0.55");
  const ser=chartData[box.dataset.chart]||[];
  const rows=ser.map(s=>{
    const p=s.pts.reduce((b,c)=>Math.abs(c[0]-xv)<Math.abs(b[0]-xv)?c:b,s.pts[0]);
    return `<div style="color:${s.col}"><span style="color:#fff">${esc(s.name)}:</span> ${esc(num(p[1]))} <span style="opacity:.7">@${esc(p[0])}</span></div>`;
  });
  tip.innerHTML=rows.join("");
  tip.style.display="block";
  const left=Math.min(rc.width-tip.offsetWidth-6,Math.max(6,e.clientX-rc.left+12));
  tip.style.left=left+"px";tip.style.top="10px";
});
document.addEventListener("mouseleave",()=>{
  document.querySelectorAll(".tip").forEach(t=>t.style.display="none");
  document.querySelectorAll(".xh").forEach(x=>x.setAttribute("opacity","0"));
},true);
render();
})();
</script>
</body>
</html>
"""

SHELL_OVERHEAD_BYTES = len(_HTML_TEMPLATE.replace("__DATA__", "").encode("utf-8"))


def render_html(sources=None, *, runs_root=None, metric=None, result=None, analyses=None):
    """Build a self-contained, zero-CDN interactive SVG HTML training comparator."""
    if result is None or analyses is None:
        if sources is None:
            raise ValueError("render_html requires either sources or (result, analyses)")
        result, analyses = TF._audit_with_runs(sources, runs_root=runs_root, metric=metric)
    payload = _build_payload(result, analyses)
    return _HTML_TEMPLATE.replace("__DATA__", _safe_json_for_script(payload))


def write_html(path, *, sources=None, runs_root=None, metric=None, result=None, analyses=None):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = render_html(sources=sources, runs_root=runs_root, metric=metric, result=result, analyses=analyses)
    out.write_text(html, encoding="utf-8")
    return out
