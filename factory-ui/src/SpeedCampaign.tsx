import { useState } from 'react';
import { fmt, Load, readText } from './resource';
import { Sections } from './Sections';
import { Pipeline } from './Pipeline';
import { Tooltip } from './Tooltip';

interface Iteration {
  model:string; iteration:number; decision:string; track:string; label?:string; track_name?:string; description?:string;
  reviews_per_second:number | null; accepted_reference_after:number; accepted:boolean; vs_baseline_x?:number;
  block?:{mean_percent:number | null; lower_bound_percent:number | null; n:number};
}
interface Milestone {
  iteration:number; end_iteration?:number; kind?:string; title:string; comment:string;
  gain_vs_previous_accepted_percent?:number; n?:number;
}
export interface Campaign {
  iterations:Iteration[]; milestones:Milestone[]; decision_labels:Record<string,string>;
  generated_utc:string; cohort:string;
  headline:{ model:string; accepted_reviews_per_second:number; accepted_iteration:number; accepted_track:string;
    baseline_reviews_per_second:number; speedup_x:number; latest_iteration:number; iterations_counted:number };
}

const iter = (i:number)=>String(i).padStart(4,'0');
const pct = (n?:number|null)=>n == null ? '–' : (n>0?'+':'')+n.toFixed(2)+'%';
const color = (key:string)=>'var(--c-'+key+', var(--muted))';
const key = (e:Iteration)=>e.label || e.track;
const title = (e:Iteration)=>`${key(e)} (${iter(e.iteration)}) · ${fmt(e.reviews_per_second)} reviews/s · ${e.description??''}`;

function Decisions({id,labels,initial,children}: {
  id:string; labels:Record<string,string>; initial:string[]; children:(selected:string[])=>React.ReactNode;
}) {
  const [selected, set] = useState(initial);
  return <>
    <div id={id} className="legend" role="group" aria-label="Filter decisions">{Object.entries(labels).map(([k,label])=>{
      const on = selected.includes(k);
      return <button key={k} className={'chip'+(on?'':' off')} aria-pressed={on}
        onClick={()=>set(on?selected.filter(s=>s!==k):[...selected,k])}>
        <i style={{background:color(k)}}/>{label}</button>;
    })}</div>
    {children(selected)}
  </>;
}

type Series = 'rps'|'x'|'b';
const captions = {rps:'Throughput in reviews per second',x:'Cumulative speedup',b:'Replicated-block gains'};

function Plot({series, rows, data, selected}: {series:Series; rows:Iteration[]; data:Campaign; selected?:string[]}) {
  const base = data.headline.baseline_reviews_per_second;
  const blocks = rows.filter(r=>r.block?.mean_percent!=null);
  const values = rows.flatMap(r=>[r.accepted_reference_after, r.reviews_per_second??0]);
  const changes = blocks.flatMap(r=>[r.block!.mean_percent!,r.block!.lower_bound_percent??0]);
  const low = series==='b'? Math.floor(Math.min(0,...changes)) : 0;
  const high = series==='b'?Math.ceil(Math.max(1,...changes)):series==='x'?
    Math.ceil(Math.max(...values)/base):Math.ceil(Math.max(...values)/25000)*25000;
  const last = Math.max(...rows.map(e=>e.iteration),1);
  const x = (it:number)=>78+it*892/(last+1);
  const y = (v:number)=>290-238*(v-low)/(high-low);
  const scale = series==='x'?base:1;
  const line = rows.reduce((path,e)=>path+' H'+x(e.iteration)+' V'+y(e.accepted_reference_after/scale), 'M'+x(1)+' '+y(base/scale));
  const cell = 892/Math.max(1,blocks.length);
  return <Tooltip><div className="plot-wrap"><svg id={'ch-'+series} viewBox="0 0 1000 340" role="img" aria-label={captions[series]}>
    {Array.from({ length:6 },(_,i)=>{
      const v = low + (high-low)*i/5;
      return <g key={i} transform={'translate(0 '+y(v)+')'}><line x1="78" x2="970" stroke="var(--line)"/>
        <text x="69" y="5" textAnchor="end">{series==='rps'?fmt(v):v.toFixed(1)+(series==='x'?'×':'%')}</text></g>;
    })}
    {series==='b' ? <>
      <line x1="78" x2="970" y1={y(0)} y2={y(0)} stroke="var(--muted)"/>
      {blocks.map((e,i)=>{
        const v=e.block!.mean_percent!, l=e.block!.lower_bound_percent;
        return <g key={e.iteration} transform={'translate('+(78+cell*(i+.5))+' 0)'}
          data-tip={`${key(e)} (${iter(e.iteration)}) · mean ${pct(v)} · lower bound ${pct(l)} · ${e.block!.n} blocks`}>
          <rect y={Math.min(y(v),y(0))} width={cell*.7} x={-cell*.35} height={Math.max(1,Math.abs(y(v)-y(0)))} fill={color(e.decision)}/>
          {l!=null && <circle cy={y(l)} r="3" fill="var(--ink)"/>}
          <text y="307" textAnchor="middle" fontSize="11">{e.iteration}</text>
        </g>;
      })}
    </> : <>
      {data.milestones.map((m,i)=><g key={m.iteration} transform={'translate('+x(m.iteration)+' 0)'} data-tip={m.title}>
        <line y1="43" y2="290" stroke="var(--muted)" strokeOpacity=".38" strokeDasharray="4 5"/>
        <text y={i%2?34:18} textAnchor="middle">{i+1}</text></g>)}
      <path d={line} fill="none" stroke="var(--accent)" strokeWidth="2"/>
      {rows.map(e=>{
        const v = series==='x'?e.accepted_reference_after/base:e.reviews_per_second;
        if(v==null || (selected && !selected.includes(e.decision))) return null;
        return <circle key={e.iteration} cx={x(e.iteration)} cy={y(v)} r={series==='x'?4:5}
          fill={series==='x'?'var(--accent)':color(e.decision)} stroke="var(--surface)"
          data-tip={series==='x'?`Reference at ${iter(e.iteration)} · ${v.toFixed(2)}×`:title(e)}/>;
      })}
      {Array.from({length:Math.floor(last/10)+1},(_,i)=><text key={i} y="310" textAnchor="middle" x={x(i*10)}>{i*10}</text>)}
    </>}
    <text x="520" y="335" textAnchor="middle">Iteration</text>
  </svg></div></Tooltip>;
}

function Timeline({ rows, data, selected }: {rows:Iteration[]; data:Campaign; selected:string[]}) {
  const items = new Map<number,Milestone>();
  if (selected.includes('milestones')) data.milestones.forEach((m,i)=>items.set(m.iteration,{...m,n:i+1}));
  for(const e of rows) if(selected.includes(e.decision) && !items.has(e.iteration))
    items.set(e.iteration,{iteration:e.iteration,title:[key(e),e.track_name].filter(Boolean).join(' · '),comment:e.description??''});
  return <ol id="timeline" className="timeline">{[...items.values()].sort((a,b)=>a.iteration-b.iteration).map(m=>{
    const row = !m.end_iteration ? rows.find(r=>r.iteration===m.iteration) : undefined;
    return <li className="tl" key={m.iteration} style={{'--dc':color(row?.decision??'none')}}>
      <div className="dot">{m.n ?? m.iteration}</div><div className="body">
        <h3>{m.title}</h3>
        <div className="meta">
          {row && <span className="tag dec-tag">{data.decision_labels[row.decision]}</span>}
          {m.kind && <span className="tag neutral">{m.kind}</span>}
          <span>Iteration {iter(m.iteration)}{m.end_iteration && '–'+iter(m.end_iteration)}</span>
          {row?.reviews_per_second && <span>{fmt(row.reviews_per_second)} reviews/s · {row.vs_baseline_x?.toFixed(2)}×</span>}
          {row?.block?.mean_percent!=null ? <span>Mean {pct(row.block.mean_percent)} · lower {pct(row.block.lower_bound_percent)}</span>
            : m.gain_vs_previous_accepted_percent!=null && <span>{pct(m.gain_vs_previous_accepted_percent)} vs previous accepted run</span>}
        </div><p>{m.comment}</p>
      </div>
    </li>;
  })}</ol>;
}

function Iterations({rows,labels}:{rows:Iteration[];labels:Record<string,string>}) {
  const [filter,set] = useState('all');
  return <>
    <div className="panel-head row"><h2>All iterations</h2>
      <label className="sel">Decision <select id="filter" value={filter} onChange={e=>set(e.target.value)}>
        <option value="all">All</option>{Object.entries(labels).map(([key,l])=><option key={key} value={key}>{l}</option>)}
      </select></label>
    </div>
    <div className="table-wrap"><table id="tbl">
      <thead><tr>{['Iteration','Track','Reviews/s','× baseline','Decision','Block mean','Lower bound'].map(h=><th key={h}>{h}</th>)}</tr></thead>
      <tbody>{rows.filter(e=>filter==='all'||filter===e.decision).reverse().map(e=>
        <tr key={e.iteration}><td>{iter(e.iteration)}</td><td title={e.description}>{key(e)}</td>
          <td className="r">{fmt(e.reviews_per_second)}</td><td className="r">{e.vs_baseline_x?.toFixed(2)??'–'}</td>
          <td><span className="dec"><i style={{background:color(e.decision)}}/>{labels[e.decision]}</span></td>
          <td className="r">{pct(e.block?.mean_percent)}</td><td className="r">{pct(e.block?.lower_bound_percent)}</td></tr>)}</tbody>
    </table></div>
  </>;
}

export function SpeedReport({data}:{data:Campaign}) {
  const h=data.headline, rows=data.iterations.filter(e=>e.model===h.model);
  const labels = Object.fromEntries(Object.entries(data.decision_labels).filter(([k])=>rows.some(r=>r.decision===k)));
  const count = (decision:string)=>rows.filter(r=>r.decision===decision).length;
  const stats = [
    ['rps','Accepted reviews/s',fmt(h.accepted_reviews_per_second),h.accepted_track+' · iteration '+iter(h.accepted_iteration)],
    ['x','Cumulative speedup',h.speedup_x.toFixed(2)+'×','Baseline of '+fmt(h.baseline_reviews_per_second)+' reviews/s'],
    ['it','Latest iteration',h.latest_iteration,h.iterations_counted+' full comparisons'],
    ['acc','Promotions',rows.filter(r=>r.accepted).length,count('stack_candidate')+' stack candidates · '+count('rejected')+' rejected'],
  ];
  return <Sections before={<section className="cards">{stats.map(([id,title,value,note])=>
    <div key={id} className="card"><div className="k">{title}</div><div id={'c-'+id} className="v">{value}</div><div className="s">{note}</div></div>)}</section>}
    panels={[
      { id:'throughput',label:'Throughput',content:<>
        <h2>Throughput over iterations</h2><p className="hint">The step line tracks the accepted reference. Filter the candidate dots by decision. Numbers mark the milestones below.</p>
        <Decisions id="legend" labels={labels} initial={Object.keys(labels)}>{selected=><Plot series="rps" rows={rows} data={data} selected={selected}/>}</Decisions>
      </> },
      { id:'speedup',label:'Speedup',content:<><h2>Cumulative speedup</h2><p className="hint">Accepted throughput divided by the original baseline.</p><Plot series="x" rows={rows} data={data}/></> },
      { id:'blocks',label:'Block gains',content:<><h2>Replicated-block gains</h2><p className="hint">Bars show mean per-update gain. Points show the one-sided lower confidence bound.</p><Plot series="b" rows={rows} data={data}/></> },
      { id:'milestones',label:'Milestones',content:<>
        <h2>Milestones</h2><Decisions id="tl-filter" labels={{milestones:'Milestones',...labels}} initial={['milestones']}>
          {selected=><Timeline rows={rows} data={data} selected={selected}/>}</Decisions>
      </> },
      { id:'pipeline',label:'Pipeline',content:<Pipeline/> },
      { id:'method',label:'Method',content:<div className="prose">
    <h2>How to read this</h2>
    <ul>
      <li><strong>Reviews/s</strong> is training throughput on a fixed cohort of 80 users (7,654,975 review presentations), including data loading, worker start-up, transfers and updates. Model: compact model (outside research). The original Alex/default model was only measured in early iterations and is not plotted.</li>
      <li><strong>Exact parity gate.</strong> A candidate must reproduce the accepted run&rsquo;s four loss values, every update, gradient norms and final weights bit for bit. Faster-but-different variants are kept separately (&ldquo;fastmode&rdquo;) and never become the reference.</li>
      <li><strong>Machine-state noise.</strong> Identical single runs differ by roughly 5&ndash;10% depending on GPU clocks, background load and Windows scheduling, so a single full run can go <em>down</em> even when a change helps. That is why the accepted line is not monotonic (for example, around 0072).</li>
      <li><strong>Replicated blocks.</strong> From iteration 0048 onward, candidates are measured in interleaved reference/candidate blocks. A block records the per-update gain; the campaign promotes only when the lower confidence bound is positive, marks a <em>stack candidate</em> when the mean is promising but not proven, <em>extends</em> with more blocks when undecided, and rejects otherwise.</li>
      <li><strong>Decisions.</strong> &ldquo;Accepted&rdquo; becomes the new reference; everything else is kept only as an optional component or discarded.</li>
    </ul>

        <p id="gen" className="muted">{data.generated_utc} · {data.cohort}</p>
      </div> },
      { id:'iterations',label:'Iterations',content:<Iterations rows={rows} labels={labels}/> },
    ]}/>;
}

async function readCampaign(signal:AbortSignal):Promise<Campaign> {
  const d=JSON.parse(await readText('r01.json',signal));
  if(!Array.isArray(d?.iterations) || !d.headline?.baseline_reviews_per_second) throw new Error('Invalid speed snapshot');
  return d;
}

export function SpeedCampaign() {
  return <Load read={readCampaign} label="speed campaign">{data=><SpeedReport data={data}/>}</Load>;
}
