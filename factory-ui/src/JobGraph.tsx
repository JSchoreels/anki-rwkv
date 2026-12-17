import { useId, useRef, useState } from 'react';
import type { FactoryTask, TaskGraph, TaskState } from './types';
import './jobs.css';

const names: Record<TaskState, string> = {
  done: 'Done', held: 'On hold', running: 'Running', queued: 'Queued', claimed: 'Taken',
  waiting: 'Waiting', ready: 'Ready', failed: 'Failed', stale: 'Check owner',
};

const byPriority = (a: FactoryTask, b: FactoryTask) => a.effective - b.effective || a.id.localeCompare(b.id);

// Prefer the parents' rows. Leave room for an intervening route when
// two prerequisites of a later task finish at different graph depths.
export function layout(nodes: FactoryTask[]) {
  const pos = new Map<string, { x: number; y: number }>();
  const levels = new Map<number, FactoryTask[]>();
  for (const n of nodes) {
    if (!levels.has(n.level)) levels.set(n.level, []);
    levels.get(n.level)!.push(n);
  }
  const width = Math.max(...levels.keys()) + 1;
  let height = 0;
  for (let x = 0; x < width; x++) {
    const row = levels.get(x) ?? [];
    const center = (node: FactoryTask) => node.needs.reduce((sum, id) => sum + pos.get(id)!.y, 0)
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
  return { pos, width, height };
}

function related(nodes: FactoryTask[], root: string) {
  const edges = new Map(nodes.map(n => [n.id, [...n.needs]]));
  for (const n of nodes) for (const p of n.needs) edges.get(p)!.push(n.id);
  const seen = new Set([root]);
  for (const id of seen) for (const neighbor of edges.get(id)!) seen.add(neighbor);
  return nodes.filter(n => seen.has(n.id));
}

function TaskMap({ graph }: { graph: TaskGraph }) {
  const { nodes, ready } = graph;
  const preferred = nodes.find(n => n.id === ready[0])
    ?? nodes.find(n => ['stale','failed','running','claimed','queued'].includes(n.state)) ?? nodes[0];
  const [picked, setPicked] = useState(preferred.id);
  const [all, setAll] = useState(false);
  const viewport = useRef<HTMLDivElement>(null);
  const marker = useId();
  const selected = nodes.find(n => n.id === picked) ?? preferred;
  const branch = related(nodes, selected.id);
  const visible = all ? nodes : branch;
  const { pos, width, height } = layout(visible);
  const children = nodes.filter(n => n.needs.includes(selected.id)).map(n => n.id);
  const neighbours = new Set([...selected.needs, ...children]);
  const active = nodes.filter(n => ['running','queued','claimed'].includes(n.state));
  const select = (id: string) => {
    setPicked(id);
    requestAnimationFrame(() => {
      const area = viewport.current;
      const item = area?.querySelector<HTMLButtonElement>('[aria-pressed=true]');
      if (area && item) {
        area.scrollLeft = item.offsetLeft + (item.offsetWidth - area.clientWidth)/2;
        area.scrollTop = item.offsetTop + (item.offsetHeight - area.clientHeight)/2;
      }
    });
  };
  const links = (ids: string[]) => ids.map(id => {
    const n = nodes.find(v => v.id === id)!;
    return <button type="button" className="job-link" key={id} onClick={() => select(id)}>
      {n.title} · {names[n.state]}</button>;
  });
  return <>
    <div className="panel-head row">
      <h2>Job graph</h2>
      <div role="group" aria-label="Graph scope" className="filters">
        <button className="chip" aria-pressed={!all} onClick={() => {setAll(false); select(selected.id);}}>Branch · {branch.length}</button>
        <button className="chip" aria-pressed={all} onClick={() => {setAll(true); select(selected.id);}}>All jobs · {nodes.length}</button>
      </div>
    </div>
    <div className="job-strip">
      {graph.paused && <strong>Factory paused</strong>}
      {active.length ? links(active.map(n => n.id)) : <span>No active assignment</span>}
      {ready.length > 0 && <span>Next unclaimed {links(ready.slice(0, 1))}</span>}
      <label>Find a job <select value={selected.id} onChange={event => select(event.target.value)}>
        {nodes.map(n => <option key={n.id} value={n.id}>{n.title} ({n.id})</option>)}
      </select></label>
    </div>
    {graph.alerts.length > 0 && <p className="job-warning" role="status">
      {graph.alerts.map(alert => {
        const [type, key] = alert.split(':');
        if (key) return <span key={alert}>{type === 'unclaimed' ? 'Available, awaiting pickup' : 'Needs review'} {links([key])}</span>;
        return <span key={alert}>{type === 'unlinked-gpu' ? 'GPU ticket awaiting a graph match'
          : type === 'missing-plan' ? 'Planned work missing from graph' : 'Backlog review due'}</span>;
      })}
    </p>}
    <div className="job-map" ref={viewport} role="group" aria-label="Job dependencies, from left to right">
      <div className="job-grid" style={{ minWidth: width * 205, maxWidth: width * 310,
        gridTemplateColumns: 'repeat(' + width + ', 1fr)', gridTemplateRows: 'repeat(' + height + ', 112px)' }}>
        <svg aria-hidden="true" viewBox={'0 0 ' + width*240 + ' ' + height*112} preserveAspectRatio="none">
          <defs><marker id={marker} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
            <path d="M0 0L8 4L0 8Z" fill="currentColor" /></marker></defs>
          {visible.flatMap(n => n.needs.map(d => {
            const a = pos.get(d)!;
            const b = pos.get(n.id)!;
            const x1 = a.x*240 + 221, x2 = b.x*240 + 18;
            const y1 = a.y*112 + 56, y2 = b.y*112 + 56;
            const path = b.x - a.x === 1 ? ' C' + (x1+25)+' '+y1+' '+(x2-25)+' '+y2+' '+x2+' '+y2
              : ' H'+ (x1+18) +' V'+ (a.y+1)*112 +' H'+(x2-18)+' V'+y2+' H'+x2;
            return <path key={d+'>'+n.id} className={'job-edge' + ([d,n.id].includes(selected.id) ? ' nearby' : '')}
              d={'M'+x1+' '+y1+path} markerEnd={'url(#'+marker+')'} />;
          }))}
        </svg>
        {visible.map(n => {
          const point = pos.get(n.id)!;
          return <button type="button" key={n.id} data-state={n.state} aria-pressed={selected.id === n.id}
            className={'job-node' + (neighbours.has(n.id) ? ' neighbour' : '')}
            style={{gridColumn: point.x+1, gridRow:point.y+1}} onClick={() => select(n.id)}>
            <span className="job-label"><b>{names[n.state]}</b><span>{n.lane}</span></span>
            <strong>{n.title}</strong><small>{n.id}</small>
          </button>;
        })}
      </div>
    </div>
    <div className="job-detail" aria-live="polite">
      <div><b>{selected.title} ({selected.id})</b> · {names[selected.state]} · {selected.lane}
        {selected.ticket && ' · Ticket ' + selected.ticket} · Priority {selected.effective}
        {selected.priority !== selected.effective && ' (inherited)'}</div>
      <p>{selected.action}</p>
      {selected.reason && <div className="hint">{selected.reason}</div>}
      {selected.needs.length > 0 && <div>Requires {links(selected.needs)}</div>}
      {children.length > 0 && <div>Unlocks {links(children)}</div>}
    </div>
  </>;
}

export function JobGraph({ graph }: { graph: TaskGraph }) {
  if (graph.version !== 1 || !graph.nodes?.length) {
    return <><h2>Job graph</h2><p role="status">Dependency data is unavailable for this snapshot.</p></>;
  }
  return <TaskMap graph={graph} />;
}
