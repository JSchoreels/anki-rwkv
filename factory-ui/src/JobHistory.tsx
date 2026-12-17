import type { FactoryTask } from './types';
import type { Entry, HistoryFilter, HistoryNode } from './historyEntries';
import { ResultCard } from './Results';
import { Text } from './ui';
import { status, timing } from './jobView';

const monthFormat = new Intl.DateTimeFormat('en-GB', {month:'long',year:'numeric',timeZone:'UTC'});
const dayFormat = new Intl.DateTimeFormat('en-GB', {day:'numeric',month:'short',year:'numeric',timeZone:'UTC'});
const dayLabel = (day: string) => day ? dayFormat.format(new Date(day)) : 'Date unknown';

export function HistoryControls({entries, filter, update, count, edges, linked, focus, onFocus}: {
  entries: Entry[]; filter: HistoryFilter; update: (patch:Partial<HistoryFilter>) => void;
  count: number; edges: number; linked: boolean; focus: boolean; onFocus: () => void;
}) {
  const months = [...new Set(entries.map(e => e.day.slice(0,7)).filter(Boolean))];
  return <div className="job-past-tools">
    {focus ? <span className="hint">Connected work · All dates</span> : <>
    <input className="btn" type="search" value={filter.query} aria-label="Search job history"
      placeholder="Search by model, ID or outcome" onChange={e => update({query:e.target.value})} />
    <select className="btn" aria-label="History month" value={filter.month} onChange={e => update({month:e.target.value})}>
      <option value="">All months</option>
      {months.map(m => <option key={m} value={m}>{monthFormat.format(new Date(m+'-01'))}</option>)}
    </select>
    <select className="btn" aria-label="History records" value={filter.source}
      onChange={e => update({source:e.target.value as HistoryFilter['source']})}>
      <option value="all">All records</option>
      <option value="results">Results · {entries.filter(e => e.result).length}</option>
      <option value="jobs">Completed jobs · {entries.filter(e => e.plan).length}</option>
    </select>
    </>}
    <button className="chip job-focus" aria-pressed={focus} disabled={!linked && !focus}
      onClick={onFocus}>{focus ? 'Back to history' : 'Branch'}</button>
    <span className="hint" aria-live="polite">{count} {count === 1 ? 'node' : 'nodes'} · {edges} documented {edges === 1 ? 'link' : 'links'}</span>
  </div>;
}

export function HistoryCard({node}: {node:HistoryNode}) {
  const { rows, title, id, milestone } = node;
  const latest = rows[0];
  const reports = rows.filter(r => r.result).length;
  const jobs = rows.filter(r => r.plan).length;
  const track = latest?.result?.track ?? latest?.plan?.track;
  const goal = milestone?.goal ?? (track?.endsWith(' model') ? 'Model study' : track) ?? 'Research';
  const sizes = milestone?.sizes ?? [...new Set(title.match(/\b(?:Big|Medium|Small|Tiny)\b/g) ?? [])];
  return <>
    <span className="job-category" data-goal={goal}>
      <span>{goal}</span><span>{sizes.join(' + ') || (track?.startsWith('data') ? 'Dataset' : 'Archive')}</span>
    </span>
    <strong><Text value={title} /></strong>
    <small>{latest?.id || milestone?.id || 'No recorded ID'}
      {milestone?.models?.length ? <span className="job-models">
        {milestone.models.map(m => m.match(/\(([^)]+)\)$/)?.[1]).filter(ref => ref && ref !== id).map(ref => ' · '+ref)}
      </span> : null}
    </small>
    <span className="job-label">
      <b>{milestone ? status(milestone) : reports ? 'Reported' : 'Done'}</b>
      <span>{[reports && (reports+' result'+(reports === 1 ? '' : 's')),jobs && (jobs+' job'+(jobs === 1 ? '' : 's'))].filter(Boolean).join(' · ')}</span>
    </span>
    <span className="job-time">{latest ? dayLabel(latest.day) : milestone && timing(milestone).compact}</span>
  </>;
}

export function HistoryDetails({node, nodes, onLocate, onSelect}: {
  node: HistoryNode; nodes: HistoryNode[]; onLocate:(m:FactoryTask) => void; onSelect:(id:string) => void;
}) {
  const {rows, milestone} = node;
  const children = nodes.filter(n => n.needs.includes(node.id));
  const link = (n: HistoryNode) => <button key={n.id} className="job-link" onClick={() => onSelect(n.id)}>
    <Text value={n.title} /> ({n.id})</button>;
  return <div className="job-history-body">
    <b><Text value={node.title} />{(rows[0]?.id || milestone) && ' (' + node.id + ')'}</b>
    {milestone && <button className="job-link" onClick={() => onLocate(milestone)}>View in current plan →</button>}
    {milestone?.state !== 'done' && milestone && <div>Current plan · {status(milestone)} · {milestone.reason || milestone.action}</div>}
    {node.needs.map(id => <div key={id}>Input {link(nodes.find(n => n.id === id)!)} {node.sources[id]}</div>)}
    {!!children.length && <div>Used by {children.map(link)}</div>}
    {!node.needs.length && !children.length && <div className="hint">No documented connections in this view.</div>}
    {rows.map(({result,plan,milestone:closed},i) => result ? <div key={i}>
      <ResultCard row={result} />
      {result.link?.href?.startsWith('https://github.com/JSchoreels/') &&
        <a className="section-link" href={result.link.href}>{result.link.text || 'Read report'} →</a>}
    </div> : <div className="job-history-record" key={i}>
      <div className="hint">{plan ? 'Completed job' : 'Milestone'} · {timing({...(plan ?? closed), state:'done'}).detail}</div>
      <b><Text value={plan?.what ?? closed?.title} /></b>
      <div><Text value={plan?.decides ?? closed?.outcome} /></div>
    </div>)}
  </div>;
}
