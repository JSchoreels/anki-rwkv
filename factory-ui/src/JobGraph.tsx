import { useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { BacklogItem, FactoryTask, Plan, Result, TaskGraph } from './types';
import { HistoryCard, HistoryControls, HistoryDetails } from './JobHistory';
import { historyEntries, historicalGraph, type HistoryFilter, type HistoryNode } from './historyEntries';
import { compact, jobReason, openJobs, origin, status, timing } from './jobView';
import './jobs.css';

type Scope = 'open' | 'plan' | 'steps' | 'branch' | 'all';
const columnWidth = 235;
const allRecords: HistoryFilter = {query:'', month:'', source:'all'};

type Node = FactoryTask | HistoryNode;
const byPriority = (a: Node, b: Node) => a.effective - b.effective || a.id.localeCompare(b.id);

// Prefer the parents' rows. Leave room for an intervening route when
// two prerequisites of a later task finish at different graph depths.
export function layout(nodes: Node[], pack = false, historical = false) {
  const pos = new Map<string, { x: number; y: number }>();
  const linked = new Set(nodes.flatMap(n => n.needs.length ? [n.id, ...n.needs] : []));
  const singles = new Set(pack ? nodes.filter(n => !linked.has(n.id)).sort(byPriority) : []);
  const levels = new Map<number, Node[]>();
  for (const n of nodes) {
    if (singles.has(n)) continue;
    if (!levels.has(n.level)) levels.set(n.level, []);
    levels.get(n.level)!.push(n);
  }
  const width = Math.max(1, Math.min(historical ? 5 : 3, singles.size), ...[...levels.keys()].map(x => x+1));
  const independentRows = Math.ceil(singles.size / width);
  const firstLinked = Math.min(...nodes.filter(n => linked.has(n.id)).map(n => n.effective));
  const independentFirst = !historical && !!singles.size && [...singles][0].effective < firstLinked;
  let height = 0;
  for (let x = 0; x < width; x++) {
    const row = levels.get(x) ?? [];
    const center = (node: Node) => node.needs.reduce((sum, id) => sum + pos.get(id)!.y, 0)
      / Math.max(node.needs.length, 1);
    row.sort((a,b) => center(a)-center(b) || byPriority(a,b));
    const used = new Set<number>();
    for (const n of row) {
      let y = Math.round(center(n));
      while (used.has(y)) y++;
      used.add(y);
      pos.set(n.id, { x, y });
      height = Math.max(height, y + 1);
    }
  }
  // Independent milestones fill their own rows without drawing artificial edges.
  if (independentFirst) for (const point of pos.values()) point.y += independentRows;
  let i = 0;
  for (const n of singles) {
    pos.set(n.id, { x: i % width, y: (independentFirst ? 0 : height) + Math.floor(i / width) });
    i++;
  }
  return { pos, width, height: height + independentRows };
}

function related<T extends Node>(nodes: T[], root: string) {
  const edges = new Map(nodes.map(n => [n.id, [...n.needs]]));
  for (const n of nodes) for (const p of n.needs) edges.get(p)!.push(n.id);
  const seen = new Set([root]);
  for (const id of seen) for (const neighbor of edges.get(id)!) seen.add(neighbor);
  return nodes.filter(n => seen.has(n.id));
}

function centerSelection(area: HTMLDivElement | null) {
  const item = area?.querySelector<HTMLButtonElement>('.job-node[aria-pressed=true]');
  if (!area || !item) return;
  const box = area.getBoundingClientRect();
  const node = item.getBoundingClientRect();
  area.scrollLeft += node.left - box.left - area.clientLeft + (node.width - area.clientWidth) / 2;
  area.scrollTop += node.top - box.top - area.clientTop + (node.height - area.clientHeight) / 2;
}

interface GraphProps { graph: TaskGraph; backlog?: BacklogItem[]; results?: Result[]; plans?: Plan[] }

function TaskMap({ graph, backlog = [], results = [], plans = [] }: GraphProps) {
  const jobs = graph.nodes;
  const milestones = graph.milestones;
  const [scope, setScope] = useState<Scope>(milestones?.length ? (milestones.some(m => m.state !== 'done') ? 'open' : 'plan') : 'all');
  const overview = scope === 'open' || scope === 'plan';
  const nodes = overview && milestones ? milestones : jobs;
  const groupOf = (id: string) => jobs.find(n => n.id === id)?.milestone;
  const ready = overview ? graph.ready.map(groupOf).filter((key): key is string => !!key) : graph.ready;
  const open = openJobs(nodes);
  const preferred = nodes.find(n => n.id === ready[0])
    ?? nodes.find(n => ['stale','failed','running','claimed','queued'].includes(n.state))
    ?? open.find(n => n.user_action) ?? open.filter(n => !n.blocked_by?.length).sort(byPriority)[0] ?? open[0] ?? nodes[0];
  const [picked, setPicked] = useState(preferred.id);
  const viewport = useRef<HTMLDivElement>(null);
  const inline = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const toggle = useRef<HTMLButtonElement>(null);
  const [reservedHeight, setReservedHeight] = useState<number | null>(null);
  const expanded = reservedHeight !== null;
  const [fit, setFit] = useState(false);
  const [past, setPast] = useState(false);
  const [filter, setFilter] = useState<HistoryFilter>(allRecords);
  const [record, setRecord] = useState('');
  const [focus, setFocus] = useState(false);
  const entries = useMemo(() => past ? historyEntries(results, plans, milestones ?? []) : [],
    [past, results, plans, milestones]);
  const complete = useMemo(() => historicalGraph(entries, past ? milestones ?? [] : [], allRecords),
    [entries, past, milestones]);
  const archive = useMemo(() => !past || focus || (!filter.month && !filter.query && filter.source === 'all') ?
    complete : historicalGraph(entries, milestones ?? [], filter), [complete, past, milestones, filter, focus, entries]);
  const historic = archive.nodes.find(n => n.id === record) ?? archive.first;
  const relatives = historic ? related(complete.nodes, historic.id) : [];
  const rowHeight = past ? 178 : overview ? 154 : 178;
  const [detailsOpen, setDetailsOpen] = useState(false);
  const detailsId = useId();
  const heading = useId();
  const marker = useId();
  const selected = nodes.find(n => n.id === picked) ?? preferred;
  const group = milestones?.find(m => m.id === (overview ? selected.id : selected.milestone));
  const steps = jobs.filter(j => group?.members?.includes(j.id));
  const branch = related(nodes, selected.id);
  const visible: Node[] = past ? (focus ? relatives : archive.nodes) : scope === 'open' ? open : scope === 'branch' ? branch :
    scope === 'steps' && steps.length ? compact(steps) : nodes;
  const detail = timing(selected).detail;
  const reason = jobReason(selected);
  const { pos, width, height } = layout(visible, overview || past, past);
  const current = past ? historic : selected;
  const children = (past ? archive.nodes : nodes).filter(n => n.needs.includes(current?.id ?? '')).map(n => n.id);
  const neighbours = new Set([...(current?.needs ?? []), ...children]);
  const active = nodes.filter(n => ['running','queued','claimed'].includes(n.state));
  const decisions = jobs.filter(n => n.user_action);
  const inspectStep = (id: string) => {
    setFit(false);
    setPicked(id);
    setScope('steps');
  };
  const select = (id: string) => {
    if (past) {
      if (id === historic?.id) centerSelection(viewport.current);
      setRecord(id);
      return;
    }
    if (scope === 'open' && nodes.find(n => n.id === id)?.state === 'done') setScope('plan');
    if (id === selected.id) centerSelection(viewport.current);
    setPicked(id);
  };
  const toggleHistory = () => {
    if (!past && !record) setRecord(group?.id ?? selected.id);
    setFit(false);
    setPast(!past);
  };
  const collapse = () => {
    setFit(false);
    setDetailsOpen(false);
    setReservedHeight(null);
  };
  const expand = () => {
    // Enlarge a compact overview on wide screens without shrinking a dense branch on entry.
    setFit(!past && overview && width*columnWidth < window.innerWidth && height*rowHeight+100 < window.innerHeight);
    setReservedHeight(inline.current!.getBoundingClientRect().height);
  };
  useLayoutEffect(() => {
    const panel = dialog.current!;
    if (expanded) panel.showModal();
    else if (panel.open) panel.close();
    else return;
    toggle.current?.focus({ preventScroll: true });
  }, [expanded]);
  useLayoutEffect(() => {
    if (!height) return;
    const area = viewport.current!;
    const grid = area.querySelector<HTMLElement>('.job-grid')!;
    const resize = () => {
      if (fit) {
        const ratio = Math.min(1.6, (area.clientWidth-2)/(width*columnWidth), (area.clientHeight-2)/(height*rowHeight+8));
        grid.style.zoom = String(Math.max(0.01, ratio));
      } else {
        grid.style.removeProperty('zoom');
      }
      centerSelection(area);
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(area);
    return () => observer.disconnect();
  }, [expanded, scope, current?.id, width, height, rowHeight, fit, past, focus, filter]);
  const links = (ids: string[]) => ids.map(id => {
    const n = nodes.find(v => v.id === id);
    if (!n) return null;
    return <button type="button" className="job-link" key={id} onClick={() => select(id)}>
      {n.title} ({n.id}) · {status(n)}</button>;
  });
  const search = <label className="job-search">{overview ? 'Milestone' : 'Find a job'} <select value={selected.id} onChange={event => select(event.target.value)}>
    {nodes.map(n => <option key={n.id} value={n.id}>{n.title} ({n.id}) · {status(n)}</option>)}
  </select></label>;
  const content = <>
    <div className="panel-head row job-toolbar">
      <h2 id={heading}>Job graph</h2>
      {expanded && !past && search}
      <div role="group" aria-label="Graph scope" className="filters">
        {past ? <button type="button" className="chip" data-scope="return" onClick={toggleHistory}>Current plan</button> : <>
        {milestones?.length ? <button className="chip" data-scope="open" aria-pressed={overview} onClick={() => {
          setPicked(group?.id ?? '');
          setScope((!overview && group?.state === 'done') || !milestones.some(m => m.state !== 'done') ? 'plan' : 'open');
          if (overview && selected.state === 'done') setPicked(preferred.id);
        }}>Milestones · {milestones.filter(m => m.state !== 'done').length} open</button> : null}
        {overview ? <label className="job-history"><input type="checkbox" checked={scope === 'plan'} disabled={!open.length}
          onChange={event => {
            if (!event.target.checked && selected.state === 'done') setPicked(preferred.id);
            setScope(event.target.checked ? 'plan' : 'open');
          }} /><span>Done<span className="job-qualifier"> in plan</span> · {nodes.length-open.length}</span></label>
          : <button className="chip" data-scope="branch" aria-pressed={scope === 'branch'} onClick={() => setScope('branch')}>Branch · {branch.length}</button>}
        <button className="chip" data-scope="all" aria-pressed={scope === 'all'} onClick={() => {
          if (overview) setPicked(group?.focus ?? '');
          setFit(false);
          setScope('all');
        }}>All jobs · {jobs.length}</button>
        </>}
        {(results.length > 0 || plans.length > 0) && <button type="button" className="chip" data-scope="past"
          aria-pressed={past} onClick={toggleHistory}>History</button>}
      </div>
      <div className="job-view-actions">
        {expanded && <button type="button" className="btn job-inspect" aria-controls={detailsId}
          aria-expanded={detailsOpen} onClick={() => setDetailsOpen(!detailsOpen)}>Details</button>}
        {expanded && <button type="button" className="btn job-fit" disabled={!height} onClick={() => setFit(!fit)}>
          {fit ? 'Actual size' : 'Fit graph'}
        </button>}
        <button type="button" className="btn job-expand" ref={toggle}
          aria-haspopup={expanded ? undefined : 'dialog'} title={expanded ? 'Close expanded view (Esc)' : past ? 'Expand job history' : 'Expand job graph'}
          onClick={expanded ? collapse : expand}>
          <svg width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor"
            strokeLinecap="round" strokeLinejoin="round" strokeWidth="1.7" aria-hidden="true">
            <path d={expanded ? 'M4 4L16 16M16 4L4 16' : 'M3 8V3H8M12 3H17V8M17 12V17H12M8 17H3V12'} />
          </svg>
          {expanded ? 'Close' : 'Expand'}
        </button>
      </div>
    </div>
    {past ? <HistoryControls entries={entries} filter={filter} count={visible.length}
      edges={visible.reduce((sum,n) => sum + n.needs.length,0)} linked={relatives.length > 1}
      focus={focus} onFocus={() => { setRecord(historic?.id ?? ''); setFocus(!focus); setFit(false); }}
      update={patch => { setRecord(''); setFit(false); setFocus(false); setFilter({...filter,...patch}); }} /> : <>
    {!expanded && <div className="job-strip">
      {graph.paused && <strong>Factory paused</strong>}
      {active.length ? links(active.map(n => n.id)) : <span>No active assignment</span>}
      {ready.length > 0 && <span>Next unclaimed {links(ready.slice(0, 1))}</span>}
      {decisions.length ? <span>Needs you {decisions.map(n =>
        <button key={n.id} className="job-link" onClick={() => inspectStep(n.id)}>{n.title} ({n.id})</button>
      )}</span> : <span>No decision needed from you</span>}
      {search}
    </div>}
    {!expanded && graph.alerts.length > 0 && <p className="job-warning" role="status">
      {graph.alerts.map(alert => {
        const [type, key] = alert.split(':');
        if (key) return <span key={alert}>{type === 'unclaimed' ? 'Available, awaiting pickup' : 'Needs review'} {links([overview ? groupOf(key) ?? key : key])}</span>;
        return <span key={alert}>{type === 'unlinked-gpu' ? 'GPU ticket awaiting a graph match'
          : type === 'missing-plan' ? 'Planned work missing from graph'
          : type === 'missing-milestone' ? 'Milestone mapping needs review. Showing individual jobs.' : 'Backlog review due'}</span>;
      })}
    </p>}
    {scope === 'steps' && group && <div className="job-origin">{group.title} ({group.id}) · {steps.length} {steps.length === 1 ? 'step' : 'steps'}</div>}
    <div className="job-key">
      <span><b>On hold</b> needs your input</span>
      <span><b>Blocked</b> needs a prerequisite</span>
      <span><b>Queued</b> has a ticket</span>
      <span>Brussels time</span>
    </div>
    </>}
    <div className="job-map" ref={viewport} role="group" aria-label="Job dependencies, from left to right">
      {!visible.length ? <p className="hint">No matching records. Try another ID or month.</p> :
      <div className="job-grid" style={{ minWidth: width * columnWidth, maxWidth: width * 310,
        gridTemplateColumns: 'repeat(' + width + ', 1fr)', gridTemplateRows: 'repeat(' + height + ', ' + rowHeight + 'px)' }}>
        <svg aria-hidden="true" viewBox={'0 0 ' + width*240 + ' ' + height*rowHeight} preserveAspectRatio="none">
          <defs><marker id={marker} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M0 0L8 4L0 8Z" fill="currentColor" /></marker></defs>
          {visible.flatMap(n => n.needs.map(d => {
            const a = pos.get(d)!;
            const b = pos.get(n.id)!;
            const x1 = a.x*240 + 221, x2 = b.x*240 + 18;
            const y1 = (a.y+.5)*rowHeight, y2 = (b.y+.5)*rowHeight;
            const path = b.x - a.x === 1 ? ' C' + (x1+25)+' '+y1+' '+(x2-25)+' '+y2+' '+x2+' '+y2
              : ' H'+ (x1+18) +' V'+ (a.y+1)*rowHeight +' H'+(x2-18)+' V'+y2+' H'+x2;
            return <path key={d+'>'+n.id} data-from={d} data-to={n.id}
              className={'job-edge' + ([d,n.id].includes(current?.id ?? '') ? ' nearby' : '')}
              d={'M'+x1+' '+y1+path} markerEnd={'url(#'+marker+')'} />;
          }))}
        </svg>
        {visible.map(n => {
          const point = pos.get(n.id)!;
          if ('rows' in n) return <button type="button" key={n.id} data-job-id={n.id}
            data-state={n.milestone?.state ?? 'reported'} aria-pressed={historic?.id === n.id}
            className={'job-node job-archive-node' + (neighbours.has(n.id) ? ' neighbour' : '')}
            style={{gridColumn: point.x+1, gridRow:point.y+1}} onClick={() => select(n.id)}>
            <HistoryCard node={n} />
          </button>;
          const time = timing(n);
          const parent = overview ? n : milestones?.find(m => m.id === n.milestone);
          const refs = parent?.models?.map(m => m.match(/\(([^)]+)\)$/)?.[1] ?? m)
            .filter(id => id !== n.id && id !== n.milestone).join(' + ');
          return <button type="button" key={n.id} data-job-id={n.id} data-state={n.state} data-decision={n.user_action ? 'yes' : undefined} aria-pressed={selected.id === n.id}
            className={'job-node' + (neighbours.has(n.id) ? ' neighbour' : '')}
            style={{gridColumn: point.x+1, gridRow:point.y+1}} onClick={() => select(n.id)}>
            {parent?.goal && <span className="job-category" data-goal={parent.goal}>
              <span>{parent.goal}</span><span>{parent.sizes?.join(' + ') || 'Dataset'}</span>
            </span>}
            <strong>{n.title}</strong>
            <small>{n.id}{n.milestone && n.milestone !== n.id ? ' · ' + n.milestone : ''}
              {refs && <span className="job-models"> · {refs}</span>}
            </small>
            <span className="job-label"><b>{status(n)}</b>
              {n.members ? <span>{n.completed}/{n.members.length} {n.members.length === 1 ? 'step' : 'steps'}</span>
                : n.wait_for !== 'lane' && <span>{n.lane}</span>}</span>
            {time.compact && <span className="job-time" title={time.detail + ' · Brussels time'}>{time.compact}</span>}
          </button>;
        })}
      </div>}
    </div>
    <div className="job-detail" id={detailsId} aria-live="polite" hidden={expanded && !detailsOpen}>
      {past ? historic && <HistoryDetails node={historic} nodes={archive.nodes} onSelect={select} onLocate={target => {
        setPicked(target.id);
        setScope(target.state === 'done' ? 'plan' : 'open');
        setPast(false);
        setFit(false);
      }} /> : <>
      <div><b>{selected.title} ({selected.id})</b> · {status(selected)}{!overview && ' · ' + selected.lane}
        {selected.ticket && ' · Ticket ' + selected.ticket} · Priority {selected.effective}
        {selected.priority !== selected.effective && ' (inherited)'}</div>
      {group && <div className="job-milestone">
        {overview ? <button className="job-link" onClick={() => inspectStep(group.focus!)}>
          View {steps.length} {steps.length === 1 ? 'step' : 'steps'} · {group.completed} done</button> :
          <button className="job-link" onClick={() => {
            setPicked(group.id); setScope(group.state === 'done' ? 'plan' : 'open');
          }}>Milestone · {group.title} ({group.id})</button>}
        {group.models?.join(' · ')}
      </div>}
      {!overview && <div className="job-origin">{origin(selected, nodes, backlog)}</div>}
      <p>{selected.action}</p>
      {overview && selected.outcome && <p>{selected.outcome}</p>}
      {detail && <div className="job-timing">{detail}</div>}
      {overview && steps.length > 1 && selected.state !== 'done' &&
        <div>{selected.state === 'held' ? 'Blocked at' : 'Current step'} <button className="job-link"
          onClick={() => inspectStep(selected.focus!)}>{steps.find(n => n.id === selected.focus)?.title} ({selected.focus})</button></div>}
      {!!selected.blocked_by?.length && <div>Blocked by {links(selected.blocked_by)}</div>}
      {reason && <div className="hint">{reason}</div>}
      {overview && steps.length > 1 && selected.deliverables?.map(id =>
        <div key={id}>Final step <button className="job-link" onClick={() => inspectStep(id)}>
          {steps.find(n => n.id === id)?.title} ({id})</button></div>)}
      {selected.needs.length > 0 && <div>Requires {links(selected.needs)}</div>}
      {children.length > 0 && <div>Unlocks {links(children)}</div>}
      <details className="job-rules">
        <summary>How jobs are chosen</summary>
        <p>Factory Log uses results and the roadmap to choose a decision or deliverable for each milestone.
          A numbered experiment can have several steps, including short checks.
          Blue IDs identify related models or experiments. A follow-up can use earlier results without creating a new model.</p>
        <p>The scheduler checks prerequisites, permissions and free resources first.
          Lower priority numbers go first. Steps inherit the priority of work they unlock.
          Ties favor the longest remaining chain, then the original priority and job ID.</p>
      </details>
      </>}
    </div>
  </>;
  // Keep the original space in the page while the single graph occupies the top layer.
  return <>
    <div ref={inline} style={{ height: reservedHeight ?? undefined }}>{!expanded && content}</div>
    <dialog className="job-dialog" ref={dialog} aria-labelledby={heading} onCancel={event => {
      event.preventDefault();
      collapse();
    }}>{expanded && content}</dialog>
  </>;
}

export function JobGraph(props: GraphProps) {
  const { graph } = props;
  if (graph.version !== 1 || !graph.nodes?.length) {
    return <><h2>Job graph</h2><p role="status">Dependency data is unavailable for this snapshot.</p></>;
  }
  return <TaskMap {...props} />;
}
