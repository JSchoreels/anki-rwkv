import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { BacklogItem, Plan, Result, TaskGraph } from './types';
import { buildGraph, defaultFilters, projectGraph, type GraphFilters, type GraphNode, type Granularity, type Period } from './graphModel';
import { initiatives } from './graphMapping';
import { jobReason, status, statusKey, statusNames, timing } from './jobView';
import { Text } from './ui';
import './jobs.css';

const columnWidth = 240, rowHeight = 158;
type LayoutNode = {id:string; needs:string[]; level:number; effective:number; state?:string};

// Pack disconnected work in a bounded grid. Connected work remains in
// dependency order, with children aligned close to their real parents.
export function layout(nodes: LayoutNode[], pack = false, historical = false) {
  const pos = new Map<string,{x:number;y:number}>();
  const linked = new Set(nodes.flatMap(n => n.needs.length ? [n.id,...n.needs] : []));
  const singles = pack ? nodes.filter(n => !linked.has(n.id)).sort((a,b)=>a.effective-b.effective || a.id.localeCompare(b.id)) : [];
  const levels = new Map<number,LayoutNode[]>();
  for (const n of nodes) if (!singles.includes(n)) levels.set(n.level,[...(levels.get(n.level) ?? []),n]);
  const width = Math.max(1,Math.min(historical ? 7 : 4,singles.length),...[...levels.keys()].map(x=>x+1));
  const openSingles = singles.filter(n=>n.state && n.state!=='done');
  const pastSingles = singles.filter(n=>!n.state || n.state==='done');
  const firstRows = Math.ceil(openSingles.length/width);
  for (const [i,n] of openSingles.entries()) pos.set(n.id,{x:i%width,y:Math.floor(i/width)});
  let height = firstRows;
  for (let x=0;x<width;x++) {
    const row = levels.get(x) ?? [];
    const center = (n:LayoutNode) => n.needs.reduce((sum,id)=>sum+(pos.get(id)?.y ?? 0),0)/Math.max(n.needs.length,1);
    row.sort((a,b)=>center(a)-center(b) || a.effective-b.effective || a.id.localeCompare(b.id));
    const used = new Set<number>();
    for (const n of row) {
      let y=Math.max(firstRows,Math.round(center(n)));
      while (used.has(y)) y++;
      used.add(y); pos.set(n.id,{x,y}); height=Math.max(height,y+1);
    }
  }
  for (const [i,n] of pastSingles.entries()) pos.set(n.id,{x:i%width,y:height+Math.floor(i/width)});
  return {pos,width,height:height+Math.ceil(pastSingles.length/width)};
}

export function edgePath(a:{x:number;y:number}, b:{x:number;y:number}) {
  const x1=a.x*columnWidth+220, x2=b.x*columnWidth+20, y1=(a.y+.5)*rowHeight, y2=(b.y+.5)*rowHeight;
  if (b.x-a.x===1) return `M${x1} ${y1} C${x1+25} ${y1} ${x2-25} ${y2} ${x2} ${y2}`;
  // Use the row gutter for long and backward edges, keeping intermediate
  // cards readable. Short edges use a gentle curve in the column gutter.
  const gutter=(Math.max(a.y,b.y)+1)*rowHeight;
  return `M${x1} ${y1} H${x1+8} V${gutter} H${x2-8} V${y2} H${x2}`;
}

const fields = ['view','period','goal','size','status','query'] as const;
function readUrl(hasMilestones: boolean) {
  const params = typeof window === 'undefined' ? new URLSearchParams() : new URLSearchParams(window.location.search);
  const filters = {...defaultFilters};
  const view = params.get('g-view'), period = params.get('g-period');
  filters.view = view === 'tasks' || !hasMilestones ? 'tasks' : 'milestones';
  if (period && ['open','24h','7d','30d','all'].includes(period)) filters.period = period as Period;
  for (const key of ['goal','size','status','query'] as const) filters[key] = params.get('g-'+key) ?? filters[key];
  return {filters, picked:params.get('g-node') ?? '', focus:params.get('g-focus') ?? '', branch:params.get('g-branch') ?? '',
    scale:Math.max(.05,Math.min(2,Number(params.get('g-scale')) || 1))};
}
type ViewState = ReturnType<typeof readUrl> & {left:number;top:number};
interface GraphProps {graph:TaskGraph; backlog?:BacklogItem[]; results?:Result[]; plans?:Plan[]}

function label(n:GraphNode) { return n.task ? status(n.task) : n.kind === 'unassigned' ? 'Unassigned' : 'Reported'; }
function day(n:GraphNode) {
  if (n.task) { const result = timing(n.task).compact; if (result) return result; }
  const value = n.rows.find(r=>r.day)?.day;
  return value ? new Intl.DateTimeFormat('en-GB',{day:'numeric',month:'short',year:'numeric',timeZone:'UTC'}).format(new Date(value+'T12:00:00Z')) : '';
}
function countTasks(count:number) { return count+' '+(count===1?'task':'tasks'); }
function displayId(n:GraphNode) { return n.id.startsWith('@record-') ? 'No recorded ID' : n.id; }
function refs(n:GraphNode) {
  return (n.task?.models ?? []).map(m=>m.match(/\(([^)]+)\)$/)?.[1] ?? m).filter(id=>id!==n.id);
}
function safeLink(url: string) {
  if (!url || url !== url.trim() || url.startsWith('//') || url.startsWith('\\')) return false;
  return /^[a-z][a-z0-9+.-]*:/i.test(url) ? /^https?:\/\//i.test(url) : true;
}

function TaskMap({graph,results=[],plans=[]}:GraphProps) {
  const model = useMemo(()=>buildGraph(graph,results,plans),[graph,results,plans]);
  const initial = useMemo(()=>readUrl(!!graph.milestones?.length),[]);
  const [filters,setFilters] = useState(initial.filters);
  const [picked,setPicked] = useState(initial.picked);
  const [focus,setFocus] = useState(initial.focus);
  const [branch,setBranch] = useState(initial.branch);
  const [scale,setScale] = useState(initial.scale);
  const [stack,setStack] = useState<ViewState[]>([]);
  const [detailsOpen,setDetailsOpen] = useState(true);
  const [reservedHeight,setReservedHeight] = useState<number|null>(null);
  const expanded = reservedHeight !== null;
  const viewport = useRef<HTMLDivElement>(null), inline = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null), toggle = useRef<HTMLButtonElement>(null);
  const restore = useRef<{left:number;top:number}|null>(null);
  const heading = useId(), marker = useId(), detailsId = useId();
  const visible = useMemo(()=>projectGraph(model,filters,Date.now(),focus,branch),[model,filters,focus,branch]);
  const current = visible.find(n=>n.id===picked) ?? visible.find(n=>['running','claimed','queued'].includes(n.state))
    ?? visible.find(n=>n.state==='ready') ?? visible.find(n=>n.state!=='done') ?? visible[0];
  const allNodes = filters.view === 'tasks' ? model.tasks : model.milestones;
  const fullCurrent = allNodes.find(n=>n.id===current?.id) ?? current;
  const {pos,width,height} = layout(visible,true,true);
  const parent = current?.milestone ? model.milestones.find(n=>n.id===current.milestone) : undefined;
  const initiative = initiatives[(current?.initiative ?? parent?.initiative) ?? ''];
  const children = current ? allNodes.filter(n=>n.needs.includes(current.id)) : [];
  const neighbors = new Set([...(current?.needs ?? []),...children.map(n=>n.id)]);
  const active = graph.nodes.filter(n=>['running','queued','claimed'].includes(n.state));
  const decisions = graph.nodes.filter(n=>statusKey(n)==='held');
  const prerequisite = graph.nodes.find(n=>n.id===current?.task?.focus && n.prepares && n.state!=='done');
  const availableGoals = [...new Set([...model.tasks,...model.milestones].map(n=>n.goal))].sort();

  useEffect(()=>{
    const url = new URL(window.location.href);
    for (const key of fields) {
      const value=filters[key];
      if (value === defaultFilters[key]) url.searchParams.delete('g-'+key); else url.searchParams.set('g-'+key,value);
    }
    for (const [key,value] of Object.entries({node:picked,focus,branch,scale:scale===1?'':String(Number(scale.toFixed(3)))})) {
      if (value) url.searchParams.set('g-'+key,value); else url.searchParams.delete('g-'+key);
    }
    window.history.replaceState(window.history.state,'',url);
  },[filters,picked,focus,branch,scale]);
  useEffect(()=>{
    const pop = () => { const s=readUrl(!!model.milestones.length); setFilters(s.filters); setPicked(s.picked); setFocus(s.focus); setBranch(s.branch); setScale(s.scale); };
    window.addEventListener('popstate',pop); return ()=>window.removeEventListener('popstate',pop);
  },[model.milestones.length]);
  useLayoutEffect(()=>{
    const panel=dialog.current!;
    if (expanded && !panel.open) panel.showModal(); else if (!expanded && panel.open) panel.close(); else return;
    toggle.current?.focus({preventScroll:true});
  },[expanded]);
  useLayoutEffect(()=>{
    const area = viewport.current;
    if (!area) return;
    if (restore.current) {
      area.scrollLeft = restore.current.left;
      area.scrollTop = restore.current.top;
      restore.current = null;
      return;
    }
    // Reveal the selection in this scroll container only. On a phone the
    // current job can be several columns to the right of its prerequisites.
    const card = area.querySelector<HTMLElement>('.job-node[aria-pressed=true]')?.getBoundingClientRect();
    if (!card) return;
    const box = area.getBoundingClientRect();
    if (card.left < box.left || card.right > box.left + area.clientWidth)
      area.scrollLeft += card.left - box.left + (card.width - area.clientWidth) / 2;
    if (card.top < box.top || card.bottom > box.top + area.clientHeight)
      area.scrollTop += card.top - box.top + (card.height - area.clientHeight) / 2;
  },[filters,focus,branch,expanded,current?.id,detailsOpen]);

  function snapshot():ViewState { return {filters:{...filters},picked:current?.id ?? picked,focus,branch,scale,
    left:viewport.current?.scrollLeft ?? 0,top:viewport.current?.scrollTop ?? 0}; }
  function drill(next:Partial<ViewState>) {
    setStack(previous=>[...previous,snapshot()]);
    if (next.filters) setFilters(next.filters);
    setPicked(next.picked ?? ''); setFocus(next.focus ?? ''); setBranch(next.branch ?? '');
    restore.current=null;
  }
  function back() {
    const state=stack.at(-1); if (!state) return;
    setStack(stack.slice(0,-1)); setFilters(state.filters); setPicked(state.picked); setFocus(state.focus); setBranch(state.branch); setScale(state.scale);
    restore.current={left:state.left,top:state.top};
  }
  function switchView(view:Granularity) {
    setFilters({...filters,view}); setFocus(''); setBranch('');
    setPicked(view===filters.view ? current?.id ?? '' : view==='milestones'
      ? current?.milestone ?? '__unassigned' : current?.task?.focus ?? current?.members[0] ?? '');
  }
  function change(patch:Partial<GraphFilters>) { setFilters({...filters,...patch}); setFocus(''); setBranch(''); }
  function fit() {
    const area=viewport.current;
    if (area && height) setScale(Math.max(.05,Math.min(2,(area.clientWidth-4)/(width*columnWidth),(area.clientHeight-4)/(height*rowHeight+8))));
  }
  function locate(id:string) {
    if (!visible.some(n=>n.id===id)) { drill({picked:id,branch:id}); return; }
    setPicked(id);
  }
  function rememberPosition() { restore.current={left:viewport.current?.scrollLeft ?? 0,top:viewport.current?.scrollTop ?? 0}; }
  function close() { rememberPosition(); setReservedHeight(null); }
  function expand() { rememberPosition(); setDetailsOpen(false); setReservedHeight(inline.current!.getBoundingClientRect().height); }
  const nodeLink=(id:string)=>{
    const n=allNodes.find(v=>v.id===id);
    return n ? <button className="job-link" key={id} onClick={()=>locate(id)}>{n.title} ({id})</button> : <span key={id}>{id}</span>;
  };
  const content=<>
    <div className="panel-head row job-toolbar">
      <h2 id={heading}>Job graph</h2>
      <div role="group" aria-label="Graph detail" className="filters job-levels">
        <button className="chip" aria-pressed={filters.view==='milestones'} disabled={!model.milestones.length} onClick={()=>switchView('milestones')}>Milestones</button>
        <button className="chip" aria-pressed={filters.view==='tasks'} onClick={()=>switchView('tasks')}>Tasks</button>
      </div>
      <div className="job-view-actions">
        <button type="button" className="btn" aria-label="Zoom out" onClick={()=>setScale(Math.max(.05,scale/1.25))}>−</button>
        <span className="job-zoom" aria-live="polite">{Math.round(scale*100)}%</span>
        <button type="button" className="btn" aria-label="Zoom in" onClick={()=>setScale(Math.min(2,scale*1.25))}>+</button>
        <button type="button" className="btn job-fit" disabled={!height} onClick={fit}>Fit graph</button>
        {expanded && <button type="button" className="btn job-inspect" aria-controls={detailsId} aria-expanded={detailsOpen} onClick={()=>setDetailsOpen(!detailsOpen)}>Inspector</button>}
        <button type="button" className="btn job-expand" ref={toggle} aria-haspopup={expanded?undefined:'dialog'} title={expanded?'Close expanded view (Esc)':'Expand job graph'} onClick={()=>expanded?close():expand()}>{expanded?'Close':'Expand'}</button>
      </div>
    </div>
    <div className="job-controls">
      <label>Time <select aria-label="Time window" value={filters.period} onChange={e=>change({period:e.target.value as Period})}>
        <option value="open">Open only</option><option value="24h">Last 24 hours</option><option value="7d">Last 7 days</option><option value="30d">Last 30 days</option><option value="all">All time</option>
      </select></label>
      <label>Objective <select aria-label="Objective" value={filters.goal} onChange={e=>change({goal:e.target.value})}><option value="all">All objectives</option>{availableGoals.map(v=><option key={v}>{v}</option>)}</select></label>
      <label>Size <select aria-label="Model size" value={filters.size} onChange={e=>change({size:e.target.value})}><option value="all">All sizes</option>{['Big','Medium','Small','Tiny','Dataset'].map(v=><option key={v}>{v}</option>)}</select></label>
      <label>Status <select aria-label="Status" value={filters.status} onChange={e=>change({status:e.target.value})}>
        <option value="all">All statuses</option><option value="open">Open</option>
        {Object.entries(statusNames).map(([key,name])=><option key={key} value={key}>{name}{key==='blocked'?' · external':key==='held'?' · your input':''}</option>)}
      </select></label>
      <label className="job-query">Search <input type="search" aria-label="Search graph" value={filters.query} placeholder="Name or ID" onChange={e=>change({query:e.target.value})}/></label>
    </div>
    <div className="job-context">
      {stack.length>0 && <button className="job-link" onClick={back}>← Back</button>}
      <span>{focus ? (focus==='__unassigned'?'Unassigned historical work':model.milestones.find(n=>n.id===focus)?.title) + ' · Tasks' : branch ? 'Connected branch · All dates' : 'All initiatives'}</span>
      <span>{visible.length} {visible.length===1?'node':'nodes'} · {visible.reduce((sum,n)=>sum+n.needs.length,0)} documented links</span>
      <span>{model.assigned} results assigned · {model.unassigned} unassigned</span>
    </div>
    {!expanded && <div className="job-strip"><span>{graph.paused?'Factory paused':active.length?active.map(n=>n.title+' ('+n.id+')').join(' · '):'No active assignment'}</span><span>{decisions.length?'Decision needed from you':'No decision needed from you'}</span>
      {graph.alerts.map(a=><span className="job-warning" key={a}>{a.startsWith('unclaimed:')?'Available, awaiting pickup':a==='missing-milestone'?'Milestone mapping needs review':a.replaceAll('-',' ')}</span>)}
    </div>}
    {!!((graph.reviews?.length ?? 0)+model.mappingReviews.length) && <details className="job-reviews"><summary>{(graph.reviews?.length ?? 0)+model.mappingReviews.length} graph items to review</summary>
      {[...(graph.reviews ?? []),...model.mappingReviews].map((r,i)=><div key={i}>{r.id} · {r.detail}</div>)}
    </details>}
    <div className="job-map" ref={viewport} role="group" aria-label="Job dependencies, from left to right">
      {!visible.length?<p className="hint">No matching work. Change the filters or choose All time.</p>:
      <div className="job-grid" style={{width:width*columnWidth,gridTemplateColumns:`repeat(${width}, ${columnWidth}px)`,gridTemplateRows:`repeat(${height}, ${rowHeight}px)`,zoom:scale}}>
        <svg aria-hidden="true" viewBox={`0 0 ${width*columnWidth} ${height*rowHeight}`} preserveAspectRatio="none">
          <defs><marker id={marker} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L8 4L0 8Z" fill="currentColor"/></marker></defs>
          {visible.flatMap(n=>n.needs.map(id=>{
            const a=pos.get(id)!,b=pos.get(n.id)!;
            return <path key={id+'>'+n.id} data-from={id} data-to={n.id} className={'job-edge'+([id,n.id].includes(current?.id ?? '')?' nearby':'')} d={edgePath(a,b)} markerEnd={`url(#${marker})`}/>;
          }))}
        </svg>
        {visible.map(n=>{const p=pos.get(n.id)!; const references=refs(n); const group=initiatives[n.initiative ?? '']; return <button type="button" key={n.id} data-job-id={n.id} data-kind={n.kind} data-state={n.task ? statusKey(n.task) : n.state} aria-pressed={current?.id===n.id}
          className={'job-node'+(neighbors.has(n.id)?' neighbour':'')} style={{gridColumn:p.x+1,gridRow:p.y+1}} onClick={()=>{setPicked(n.id);setDetailsOpen(true);}}>
          <span className="job-category" data-goal={n.goal}><span>{n.kind==='unassigned'?'Needs assignment':n.goal}</span><span>{n.sizes.join(' + ') || 'Unspecified'}</span></span>
          <strong><Text value={n.title}/></strong><small>{n.kind==='unassigned'?'Browsing group':displayId(n)}{references.length>0 && <span className="job-models"> · {references.join(' + ')}</span>}</small>
          {group && group.toLowerCase()!==n.goal.toLowerCase() && <span className="job-initiative">{group}</span>}
          <span className="job-label"><b>{label(n)}</b><span>{n.kind==='unassigned'||n.kind==='milestone'?countTasks(n.members.length):n.task?.lane ?? 'Historical'}</span></span>
          {day(n) && <span className="job-time">{day(n)}</span>}
        </button>;})}
      </div>}
    </div>
    <div className="job-detail" id={detailsId} aria-live="polite" hidden={expanded && !detailsOpen}>
      {current && <>
        <div className="job-breadcrumb">{initiative && <span>{initiative} › </span>}{parent && <button className="job-link" onClick={()=>drill({filters:{...filters,view:'milestones'},picked:parent.id})}>{parent.title}</button>}{parent && ' › '}<b><Text value={current.title}/> {current.kind!=='unassigned'&&'('+displayId(current)+')'}</b></div>
        <div>{label(current)}{current.task?.ticket && ' · Ticket '+current.task.ticket}</div>
        {(current.task ? timing(current.task).detail : day(current)) && <div className="job-timing">{current.task ? timing(current.task).detail : day(current)}</div>}
        {!!current.task?.models?.length && <div className="job-models">Related: {current.task.models.join(' · ')}</div>}
        {current.task?.action && <p><Text value={current.task.action}/></p>}
        {current.task?.outcome && <p><Text value={current.task.outcome}/></p>}
        {current.rows.find(r=>r.result?.takeaway && r.result.takeaway!=='pending')?.result?.takeaway &&
          <p className="job-outcome"><Text value={current.rows.find(r=>r.result?.takeaway && r.result.takeaway!=='pending')!.result!.takeaway}/></p>}
        {current.task && jobReason(current.task) && <p className="hint">{jobReason(current.task)}</p>}
        {current.task && statusKey(current.task)==='blocked' && <>
          <div>External owner · {current.task.owner}</div>
          <div>To resume · {current.task.resume_when}</div>
        </>}
        {prerequisite && <div>Factory prerequisite <button className="job-link" onClick={()=>drill({
          filters:{...defaultFilters,view:'tasks',period:'all'},picked:prerequisite.id,focus:current.id,
        })}>{prerequisite.title} ({prerequisite.id})</button></div>}
        {current.kind==='unassigned' && <p>These recorded results have no verified milestone assignment. They remain searchable as individual tasks.</p>}
        <div className="job-inspector-actions">
          {current.kind!=='task' && <button className="job-link" onClick={()=>drill({filters:{...filters,view:'tasks'},focus:current.id})}>View tasks</button>}
          {current.kind!=='unassigned' && <button className="job-link" onClick={()=>drill({picked:current.id,branch:current.id})}>Explore branch</button>}
          {current.rows.find(r=>r.result?.link?.href && safeLink(r.result.link.href))?.result?.link && (()=>{const link=current.rows.find(r=>r.result?.link?.href && safeLink(r.result.link.href))!.result!.link!; return <a className="job-link" href={link.href}>Read report →</a>;})()}
        </div>
        {fullCurrent.needs.length>0 && <div>Requires {fullCurrent.needs.map(nodeLink)}</div>}
        {!!current.task?.blocked_by?.length && <div>Waiting on {current.task.blocked_by.map(nodeLink)}</div>}
        {children.length>0 && <div>{current.task?.prepares?'Factory prerequisite for ':'Unlocks '}{children.map(n=>nodeLink(n.id))}</div>}
        {Object.entries(current.sources).map(([id,why])=><div className="hint" key={id}>{id}: {why}</div>)}
        {current.rows.length>0 && <details className="job-evidence"><summary>{current.rows.length} {current.rows.length===1?'record':'records'} and results</summary>
          {current.rows.map((r,i)=><div className="job-evidence-row" key={i}><b><Text value={r.title}/></b> <span className="hint">{r.day || 'Date unknown'}{r.result?.gpu_minutes != null && ' · '+r.result.gpu_minutes+' GPU minutes'}</span>
            {r.result?.ended_at && <div className="job-timing">{timing({state:'done',started_at:r.result.started_at,ended_at:r.result.ended_at}).detail}</div>}
            {r.result?.takeaway && <p><Text value={r.result.takeaway}/></p>}{r.plan?.decides && <p><Text value={r.plan.decides}/></p>}
            {r.result?.link?.href && safeLink(r.result.link.href) && <a href={r.result.link.href}>{r.result.link.text || 'Read report'} →</a>}</div>)}
        </details>}
      </>}
    </div>
  </>;
  return <><div ref={inline} style={{height:reservedHeight ?? undefined}}>{!expanded && content}</div>
    <dialog className="job-dialog" ref={dialog} aria-labelledby={heading} onCancel={e=>{e.preventDefault();close();}}>{expanded && content}</dialog></>;
}

export function JobGraph(props:GraphProps) {
  if (props.graph.version!==1 || !props.graph.nodes?.length) return <><h2>Job graph</h2><p role="status">Dependency data is unavailable for this snapshot.</p></>;
  return <TaskMap {...props}/>;
}
