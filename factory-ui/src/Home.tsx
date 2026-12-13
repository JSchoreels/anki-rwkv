import { Fragment, useState, useEffect } from 'react';
import { fmt, readText } from './resource';
import { Tooltip } from './Tooltip';
import { Sections } from './Sections';
import { alex, small, type Stream } from './architecture';
import {
  CARDS, G, GNAME, REVIEWS, STREAM_NOTE, SEQ, KCOL, KNAME, KEYS, fmt2, cellColor, memoryAt, matVec,
} from './examples';
import { CurveLab } from './CurveLab';

function History() {
  const [stream,setStream] = useState<Stream>('card');
  const [selected,select] = useState(16);
  const [queries,show] = useState(false);
  const sel = REVIEWS[selected];
  const lanes = [...new Set(REVIEWS.map(r=>r[stream]))];
  const rows = REVIEWS.flatMap(r=>queries && !r.first ? [{...r,q:true},{...r,q:false}] : [{...r,q:false}]);
  const step = queries ? 28 : 40, width = 148 + step * rows.length;
  const x = (i: number)=>132 + step*(i+0.5);
  return <Tooltip>
    <h2>One history, five timelines</h2>
    <p>Pick a review. The highlighted row shows which earlier reviews share its memory in the selected stream.</p>
    <div className="controls"><div id="stream-pick" className="seg" role="group" aria-label="Stream">
      {alex.streams.map(([s])=><button key={s} data-s={s} aria-pressed={stream===s} onClick={()=>setStream(s)}>{s}</button>)}
    </div><label><input id="show-q" type="checkbox" checked={queries} onChange={e=>show(e.target.checked)} /> Show query rows</label></div>
    <div id="hist" className="hist"><svg viewBox={`0 0 ${width} ${lanes.length*44+44}`} style={{minWidth:width}} aria-label="Example review history">
      {lanes.map((lane,i)=><g key={lane}>
        <rect className="lane" x="0" y={26+44*i} rx="6" width={width} height="40"/>
        <text x="8" y={50+44*i} className="lanelbl">{stream === 'card' ? CARDS[lane as keyof typeof CARDS].label : lane}</text>
      </g>)}
      {rows.map((r,i)=>{
        const card = CARDS[r.card], y = 46 + lanes.indexOf(r[stream])*44;
        const earlier = rows.findLastIndex((v,j)=> j<i && !v.q && v[stream]===r[stream]);
        const size = step-7;
        const tip = `Day ${r.day} · ${card.label} · ${r.q?'query':GNAME[r.grade]}`;
        return <Fragment key={i}>
          {rows[i-1]?.day!==r.day && <text x={x(i)} y="17" textAnchor="middle">d{r.day}</text>}
          {r[stream]===sel[stream] && r.i<=selected && earlier>=0 &&
            <path d={`M${x(earlier)} ${y} L${x(i)} ${y}`} className="arc" stroke={card.color}/>}
          <g className={'tok'+(r.q?' q':'')+(r[stream]!==sel[stream] || r.i>selected?' dim':'')}
            role="button" aria-label={tip} data-tip={tip} aria-pressed={r.i===selected} tabIndex={0} style={{'--fc':card.color}}
            onClick={()=>select(r.i)} onKeyDown={e=>{if(['Enter',' '].includes(e.key)){ e.preventDefault();select(r.i); }}}>
            <rect x={x(i)-size/2} y={y-size/2} height={size} width={size} rx="5" fill={card.color}
              style={r.i===selected?{stroke:'var(--ink)',strokeWidth:3}:undefined} />
            <text x={x(i)} y={y+4} textAnchor="middle">{r.q?'?':G[r.grade]}</text>
          </g>
        </Fragment>;
      })}
    </svg></div>
    <div className="keys" id="card-keys">{Object.values(CARDS).map(c=><span key={c.label}><i style={{background:c.color}}/>{c.label}</span>)}</div>
    <div className="explain-box" id="stream-explain">{STREAM_NOTE[stream]}
      <p>Review {selected+1} ({CARDS[sel.card].label}, day {sel.day}) has these earlier reviews in memory.</p>
      {alex.streams.map(([s])=><span key={s}><b>{s}</b> {REVIEWS.filter(r=>r[s]===sel[s] && r.i<selected).length}　</span>)}
      {queries && <p>Dashed squares read the memory to predict a grade. Their updates are discarded before the real review writes to memory.</p>}
    </div>
  </Tooltip>;
}

function MemoryLab() {
  const [rule,change] = useState('delta');
  const [t,step] = useState(0);
  const [playing,play] = useState(false);
  const [w,decay] = useState(0.97);
  const [a,rate] = useState(1);
  const {state,last} = memoryAt(t,rule,w,a);
  const current = SEQ[t-1];
  useEffect(()=>{
    if (!playing) return;
    if (t===SEQ.length) { play(false); return; }
    const timer = setTimeout(()=>step(t+1),900);
    return ()=>clearTimeout(timer);
  },[playing,t]);
  return <Tooltip>
    <h2>A small matrix that learns while it reads</h2>
    <p>Each card has a key and each review writes a value. Step through this four-dimensional example and compare the two update rules.</p>
    <div className="controls">
      <button className="btn" id="wkv-step" onClick={()=>{play(false);step(t===SEQ.length?1:t+1);}}>Step</button>
      <button className="btn" id="wkv-play" onClick={()=>{if(t===SEQ.length)step(0);play(!playing);}}>{playing?'Pause':'Play'}</button>
      <button className="btn" id="wkv-reset" onClick={()=>{step(0);play(false);}}>Reset</button>
      <div className="seg" id="wkv-rule">{['delta','add'].map(r=>
        <button key={r} data-rule={r} aria-pressed={r===rule} onClick={()=>{change(r);play(false);}}>{r==='delta'?'RWKV-7 delta rule':'Add only'}</button>)}</div>
    </div>
    <div className="controls">
      <label>Decay w <input type="range" id="wkv-w" min=".5" max="1" step=".01" value={w} onChange={e=>decay(+e.target.value)}/><output>{w.toFixed(2)}</output></label>
      <label>In-context rate a <input type="range" id="wkv-a" min="0" max="1" step=".05" value={a} onChange={e=>rate(+e.target.value)}/><output>{a.toFixed(2)}</output></label>
    </div>
    <div className="seq" id="wkv-seq">{SEQ.map(([idx,v],i)=><span key={i} style={{'--fc':KCOL[idx]}}
      data-tip={v ? 'Write '+v.map(fmt2).join(', ') : 'Read without writing'}
      className={(i===t-1?'now':i<t?'done':'')+(v?'':' read')}><i/>{v?'write':'read'} {KNAME[idx]}</span>)}</div>
    <div id="wkv-formula" className="formula">S ← S·w {rule==='delta' && '− a·(S·k)·kᵀ'} + a·v·kᵀ</div>
    <div className="wkv">
      <div><h3>Memory state</h3><div className="statem" id="wkv-state">
        <div className="h"/>{KEYS.map((_,j)=><div className="h" key={j}>k{j+1}</div>)}
        {state.map((row,i)=><Fragment key={i}><div className="h">v{i+1}</div>
          {row.map((v,j)=><div key={j} style={{background:cellColor(v)}}>{fmt2(v)}</div>)}</Fragment>)}
      </div></div>
      <div><h3>Readout and error</h3><div id="wkv-read" className="readout">
        {KEYS.map((key,i)=>{
          const out = matVec(state,key), target = last[i];
          return <div key={i} className="ro"><div className="nm" style={{'--fc':KCOL[i]}}><i/>{KNAME[i]}</div>
            <div className="bars">{out.map((x,j)=><div key={j} className={x<0?'neg':''}
              data-tip={`Read ${fmt2(x)} · last written ${target?fmt2(target[j]):'–'}`} style={{'--v':Math.min(1,Math.abs(x)/1.2)}}>
              {target && <span className="tgt" style={{top:(50-50*target[j]/1.2)+'%'}}/>}</div>)}</div>
            <div className="err">{target?Math.sqrt(out.reduce((s,x,j)=>s+(x-target[j])**2,0)/4).toFixed(2):'–'}</div></div>;
        })}
      </div></div>
    </div>
    <p id="wkv-explain" className="explain-box" aria-live="polite">
      {!current?'Press Step or Play. The ticks show the most recent values written for each card.':
        !current[1]?'A query reads '+KNAME[current[0]]+' without changing the state.':
        rule==='delta'?'The delta rule erases the previous response to this key before writing the new value. Overlapping keys can still cause small errors.':
        'The new value adds to older ones. Watch the error when card A is rewritten.'}
    </p>
  </Tooltip>;
}
function Hub() {
  const [values,set] = useState<Record<string,string>>({});
  useEffect(()=>{
    const controller = new AbortController();
    for (const file of ['r01','train-8k','donations']) {
      readText(file + '.json',controller.signal).then(text=>{
        const d = JSON.parse(text);
        const value = file === 'r01' ? `${d.headline.speedup_x.toFixed(2)}× · ${fmt(d.headline.accepted_reviews_per_second)} reviews/s` :
          file==='train-8k' ? `${d.mock?'Preview':d.status} · ${d.epochs.filter((e:{users_done:number})=>e.users_done>=d.training_users).length}/${d.epochs_planned} epochs` :
          `${fmt(d.donations.donors_with_reviews)} donors · ${d.goals.pct_of_dataset_reviews}% of the 10k dataset’s reviews`;
        set(prev=>({...prev,[file]:value}));
      }).catch(()=>{ /* The links and interactive examples work without these optional counters. */ });
    }
    return ()=>controller.abort();
  },[]);
  const links = [
    ['factory','Factory overview','Current leaders, recent models, live experiments and research plans.',''],
    ['factory-archive','Research archive','Search findings and inspect earlier benchmarks and plans.',''],
    ['models','Model architectures','Compare Alex and Small, from their 92 inputs to the two output heads.',fmt(alex.total)+' vs '+fmt(small.total)+' parameters'],
    ['small-vs-big','Small vs Big','How often do the two models disagree about the chance of remembering a card?',''],
    ['campaign','R01 speed campaign','Follow changes in GPU throughput, milestones and timing comparisons.',values.r01],
    ['train','8k/2k training run','Training progress and evaluation scores for each epoch.',values['train-8k']],
    ['donations','Data collection campaign','Follow the campaign, its sources and progress towards the next goals.',values.donations],
  ];
  return <nav className="hub" aria-label="Project pages">{links.map(([file,title,note,stat])=>
    <a key={file} className="card" href={file+'.html'}><h2>{title}</h2><p>{note}</p>
      <div className="stat" id={'hub-'+file}>{stat}</div></a>)}</nav>;
}

export function Home() {
  return <Sections panels={[
    {id:'project', label:'Explore', content:<><h2>Explore the project</h2><Hub /></>},
    {id:'streams', label:'Review streams', content:<History />},
    {id:'wkv', label:'Memory', content:<MemoryLab />},
    {id:'curve', label:'Forgetting curve', content:<CurveLab />},
    {id:'summary', label:'Summary', content:<>
    <h2>Putting it together</h2>
    <ul>
      <li><strong>Inputs.</strong> Each review becomes 92 numbers: intervals, the grade, the answer time, today&rsquo;s workload, day cycles and random ID tags. See the <a href="models.html">architecture page</a>.</li>
      <li><strong>Streams.</strong> The encoded review passes through the card stream, then deck, note, preset and user streams. Each stream is a stack of RWKV-7 layers whose memory is shared only among reviews with the same ID.</li>
      <li><strong>Two questions per review.</strong> A <em>query</em> copy with the grade hidden predicts the grade (Instant); its update to memory is discarded. The real review then writes to memory and predicts recall at the next review&rsquo;s delay (Curve).</li>
      <li><strong>Training.</strong> All of this runs in parallel on the GPU over thousands of users&rsquo; histories. The <a href="campaign.html">R01 campaign</a> made that training several times faster without changing a single bit of the result.</li>
    </ul>

    </>},
  ]}/>;
}
