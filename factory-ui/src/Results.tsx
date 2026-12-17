import { useEffect, useMemo, useState } from 'react';
import { isRecent, resultSearchText, resultTime, resultWindow } from './data';
import type { Result } from './types';
import { Filters, Name, Paged, Tag, Text } from './ui';

// Wake only when a result enters or leaves the window. A suspended page catches up on return.
function useClock(rows: Result[]) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    let deadline = Infinity;
    for (const row of rows) {
      const start = resultTime(row);
      if (start > now) deadline = Math.min(deadline, start);
      else if (isRecent(row, now)) deadline = Math.min(deadline, start + resultWindow);
    }
    if (!Number.isFinite(deadline)) return;
    const wake = () => setNow(Date.now());
    const resume = () => { if (Date.now() >= deadline) wake(); };
    const timer = window.setTimeout(wake, Math.min(2147483647, deadline - Date.now() + 5));
    window.addEventListener('pageshow', resume);
    document.addEventListener('visibilitychange', resume);
    return () => {
      clearTimeout(timer);
      window.removeEventListener('pageshow', resume);
      document.removeEventListener('visibilitychange', resume);
    };
  }, [now, rows]);
  return now;
}

function Loss({ value, delta }: { value?: number | null; delta?: number }) {
  return <>{value == null ? '–' : value.toFixed(value < 0.4 ? 5 : 4)}
    {delta != null && <span className={delta <= 1 ? 'pct good' : 'pct'}> {delta > 0 ? '+' : ''}{delta.toFixed(2)}%</span>}</>;
}

function Evidence({ row }: { row: Result }) {
  const { detail, started_at: start, ended_at: end, gpu_minutes: mins, tickets } = row;
  const table = detail?.table;
  const notes = detail?.notes ?? [];
  const duration = mins == null ? '' : mins < 60 ? `${mins} min`
    : `${Math.floor(mins / 60)} h ${Number((mins % 60).toFixed(2))} min`;
  return <>
    <p className="hint">{row.eval}{row.fork && ' · ' + row.fork}
      {start && end && ` · ${start.slice(5, 16).replace('T', ' ')} → ${end.slice(0, 10) === start.slice(0, 10) ? end.slice(11, 16) : end.slice(5, 16).replace('T', ' ')}`}
      {duration && ` · GPU time ${duration}`}{tickets && tickets > 1 ? `, ${tickets} jobs` : ''} <Tag value={row.track} />
    </p>
    {row.takeaway && row.takeaway !== 'pending' && row.takeaway !== detail?.verdict &&
      <p><Text value={row.takeaway} /></p>}
    {detail && <div className="tk">
      {table && <div className="tk-wrap"><table className="tk-table">
        <thead><tr>{table.head.map((h, i) => <th key={i}>{h}</th>)}</tr></thead>
        <tbody>{table.rows.map((cells, i) => <tr key={i}>{cells.map((c, j) =>
          <td key={j}><Text value={String(c)} /></td>)}</tr>)}</tbody>
      </table></div>}
      {notes.length > 0 && <ul>{(Array.isArray(notes) ? notes : [notes]).map((note, i) =>
        <li key={i}><Text value={note} /></li>)}</ul>}
    </div>}
  </>;
}

export function ResultCard({ row }: { row: Result }) {
  const title = row.name.split(': ')[0];
  const verdict = row.detail?.verdict || (row.takeaway === 'pending' ? 'Analysis pending' : '');
  const date = Number.isFinite(resultTime(row)) ? row.ended_at : undefined;
  return <article className="result">
    <div className="result-top">
      <span className="result-date">{date ? date.slice(0, 10) + ' · ' + date.slice(11, 16) : row.date}</span>
      <h3><Name title={title} id={row.id} /></h3><Tag value={row.kind} />
    </div>
    {(row.curve != null || row.instant != null) && <div className="ll">
      <span>Curve <Loss value={row.curve} delta={row.curve_pct} /></span>
      <span>Instant <Loss value={row.instant} delta={row.instant_pct} /></span>
      {row.inputs !== 'show-time' && <span className="tag" title="These inputs include the interval to the answer and differ from show-time inputs.">normal inputs</span>}
    </div>}
    {verdict && <div className="verdict">{verdict}</div>}
    {row.link?.href?.startsWith('docs/') &&
      <a className="section-link" href={row.link.href}>{row.link.text} →</a>}
    <details open={!verdict}>
      <summary>Evidence and evaluation</summary>
      {row.name !== title && <p>{row.name}</p>}
      <Evidence row={row} />
    </details>
  </article>;
}

function Cards({ rows }: { rows: Result[] }) {
  return rows.map(r => <ResultCard key={`${r.ended_at ?? r.date}-${r.name}-${r.id}`} row={r} />);
}

export function RecentResults({ rows }: { rows: Result[] }) {
  const now = useClock(rows);
  const recent = rows.filter(r => isRecent(r, now)).sort((a, b) => resultTime(b) - resultTime(a));
  return <>
    <div className="panel-head row">
      <h2>Results in the last 48 hours</h2>
      <a href="factory-archive.html#sec-results" className="section-link">Search the archive →</a>
    </div>
    <p className="hint" id="recent-count" aria-live="polite">{recent.length
      ? `${recent.length} result${recent.length === 1 ? '' : 's'} · Brussels time`
      : 'No results in the last 48 hours. Earlier results are in the archive.'}</p>
    <div id="recent-list"><Cards rows={recent} /></div>
  </>;
}

const groups: Record<string, string> = { 'gpu-eval': 'gpu-score', 'cpu-score': 'cpu', 'cpu-analysis': 'cpu' };

export function ResultArchive({ rows }: { rows: Result[] }) {
  const now = useClock(rows);
  const [query, setQuery] = useState('');
  const [scope, setScope] = useState('older');
  const [kind, setKind] = useState('all');
  const index = useMemo(() => rows.map(row => ({
    row, group: groups[row.kind] ?? row.kind,
    text: resultSearchText(row),
  })), [rows]);
  const older = index.filter(entry => !isRecent(entry.row, now));
  const terms = query.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const matches = (scope === 'older' ? older : index).filter(entry => terms.every(t => entry.text.includes(t)));
  const kinds = matches.map(entry => entry.group);
  const visible = matches.filter(entry => kind === 'all' || entry.group === kind).map(entry => entry.row);
  return <>
    <div className="panel-head row">
      <h2>Research results</h2>
      <a className="section-link" href="factory.html#recent-results">Last 48 hours on the overview →</a>
    </div>
    <div className="result-tools">
      <input className="btn" type="search" id="result-search" placeholder="Search by model, ID or finding"
        aria-label="Search results" value={query} onChange={event => setQuery(event.target.value)} />
      <select className="btn" id="result-scope" aria-label="Result dates" value={scope}
        onChange={event => setScope(event.target.value)}>
        <option value="older">Older than 48 hours ({older.length})</option>
        <option value="all">All dates ({rows.length})</option>
      </select>
    </div>
    <Filters id="kinds" label="Filter by kind" items={kinds} selected={kind} onSelect={setKind} />
    <p className="hint">Lower LogLoss is better. Check the reference, users and precision before comparing runs.</p>
    <Paged id="results" label="results" size={10} key={JSON.stringify([scope, query, kind])} rows={visible}>
      {slice => <div id="results"><Cards rows={slice} /></div>}
    </Paged>
  </>;
}
