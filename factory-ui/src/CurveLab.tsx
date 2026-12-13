import { Fragment, useState, type PointerEvent } from 'react';
import { BASIS, PRESETS, GRU, GCOL, MIN, DAY, T0, T1, tx, ty, humanT } from './examples';

const at = (fraction: number) => 10 ** (T0 + fraction * (T1-T0));
const percentage = (n: number) => (n*100).toFixed(1)+'%';
const xRatio = (e: PointerEvent<SVGSVGElement>) =>
  Math.max(0, Math.min(1,(e.clientX-e.currentTarget.getBoundingClientRect().left)/e.currentTarget.clientWidth));

export function CurveLab() {
  const [basis,mode] = useState(true);
  const [weights,setWeights] = useState(PRESETS['Leaky memory']);
  const [curves,setCurves] = useState(GRU);
  const [probe,point] = useState<number>();
  const [hover,highlight] = useState(-1);
  const parts = basis ? BASIS.map(([s],i)=>({weight:weights[i], value:(t:number)=>0.9**(t/s)})) :
    curves.map(c=>({weight:c.w, value:(t:number)=>(1+t/c.S)**(-c.d)}));
  const total = parts.reduce((s,c)=>s+c.weight,0);
  const mix = (t: number) => parts.reduce((v,c)=>v+c.weight*c.value(t),0)/(total||1);
  const line = (f: (t:number)=>number) => Array.from({length:161},(_,i)=>{
    const t = at(i/160);
    return tx(t).toFixed(2)+','+ty(f(t)).toFixed(2);
  }).join(' ');
  function edit(e: PointerEvent<SVGSVGElement>, press: boolean) {
    const i = Math.max(0,Math.min(9,Math.floor((360*xRatio(e)-30)/32)));
    highlight(i);
    if (press) e.currentTarget.setPointerCapture(e.pointerId);
    if (!press && !e.currentTarget.hasPointerCapture(e.pointerId)) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const weight = Math.max(0,Math.min(6,(184-230*(e.clientY-rect.top)/rect.height)*6/170));
    setWeights(weights.map((w,j)=>i===j?weight:w));
  }
  return <>
    <h2>From memory to a forgetting curve</h2>
    <p>Mix curves that forget at different rates. Drag the bars or change the sliders, then point to the plot to read the predicted recall at any delay.</p>
    <div className="seg" id="curve-mode">
      <button data-mode="basis" aria-pressed={basis} onClick={()=>mode(true)}>Fixed basis curves</button>
      <button data-mode="gru" aria-pressed={!basis} onClick={()=>mode(false)}>Learned power-law curves</button>
    </div>
    <div className="curvebox">
      {basis ? <div id="curve-basis">
        <div className="presets" id="curve-presets">{Object.entries(PRESETS).map(([label,values])=>
          <button key={label} className="btn" aria-pressed={weights===values} onClick={()=>setWeights(values)}>{label}</button>)}</div>
        <svg id="curve-w" viewBox="0 0 360 230" aria-label="Basis curve weights"
          onPointerDown={e=>edit(e,true)} onPointerMove={e=>edit(e,false)} onPointerLeave={()=>highlight(-1)}>
          {weights.map((w,i)=><g key={i} transform={'translate('+(32+i*32)+' 0)'}>
            <rect role="slider" aria-label={BASIS[i][1]+' weight'} tabIndex={0} aria-valuenow={w} aria-valuemin={0} aria-valuemax={6}
              onKeyDown={e=>{
                if(!['ArrowUp','ArrowDown'].includes(e.key)) return;
                e.preventDefault();
                setWeights(weights.map((v,j)=>j===i?Math.max(0,Math.min(6,v+(e.key==='ArrowUp'?0.25:-0.25))):v));
              }} className={hover===i?'wbar hl':'wbar'} width={27} y={184-170*w/6} height={Math.max(2,170*w/6)} rx="3"/>
            <text x="13" y="201" textAnchor="middle">{BASIS[i][1]}</text>
            <text x="13" y={175-170*w/6} textAnchor="middle">{Math.round(w/(total||1)*100)}%</text>
          </g>)}
        </svg>
      </div> : <div id="curve-gru" className="gru">
        {curves.map((c,i)=><div key={i} className="gru-row" style={{'--fc':GCOL[i]}}>
          <b><i/>Curve {i+1}</b>
          {([['w','Weight',0,1,.01],['S','Stability',Math.log10(MIN),Math.log10(5*365*DAY),.01],['d','Decay',.1,3,.05]] as const).map(([k,label,min,max,step])=>
            <label key={k}>{label}<input type="range" min={min} max={max} step={step} value={k==='S'?Math.log10(c.S):c[k]}
              aria-label={`Curve ${i+1} ${label}`} onChange={e=>setCurves(curves.map((part,j)=>j===i?
                {...part,[k]:k==='S'?10**Number(e.target.value):Number(e.target.value)}:part))}/>
              <output>{k==='S'?humanT(c.S):k==='w'?percentage(c.w/(total||1)):c.d.toFixed(2)}</output></label>)}
        </div>)}
      </div>}
      <div>
        <svg id="curve-plot" viewBox="0 0 560 300" role="img" aria-label="Recall probability over time"
          onPointerMove={e=>point(at(Math.max(0, Math.min(1,(560*xRatio(e)-46)/496))))} onPointerLeave={()=>point(undefined)}>
          <g className="grid">
            {[0,.25,.5,.75,.9,1].map(r=><Fragment key={r}>
              <line x1="46" x2="542" y1={ty(r)} y2={ty(r)}/><text x="41" y={ty(r)+4} textAnchor="end">{100*r}%</text>
            </Fragment>)}
            {([0,2,4,6,7,9]).map(i=><Fragment key={i}>
              <line x1={tx(BASIS[i][0])} x2={tx(BASIS[i][0])} y1="12" y2="248"/>
              <text x={tx(BASIS[i][0])} y="265" textAnchor="middle">{BASIS[i][1]}</text>
            </Fragment>)}
          </g>
          <text x="289" y="286" textAnchor="middle">Time since review · log scale</text>
          {parts.map((p,i)=>p.weight>0 || hover===i ? <polyline key={i} points={line(p.value)} className={basis && hover===i?'basis hl':'basis'}
            style={basis?{}:{stroke:GCOL[i],strokeOpacity:.7}}/> : null)}
          {total>0 && <polyline points={line(mix)} className="mix"/>}
          {probe && <line className="probe" x1={tx(probe)} x2={tx(probe)} y1="12" y2="248"/>}
        </svg>
        <output>{total ? humanT(probe ?? DAY)+' · '+percentage(mix(probe ?? DAY))+' predicted recall' : 'Set a positive weight to see the mixture.'}</output>
      </div>
    </div>
    <p className="explain-box">{basis ? 'Alex uses fixed exponential curves. Stability is the delay where a curve reaches 90% recall. This example uses ten curves and leaves out the correction head.' :
      'Small predicts the weight, time scale S and decay d separately for each power law. Each contributes (1 + t / S) raised to −d.'}</p>
  </>;
}
