import { useState, type ReactNode } from 'react';
import type { Page, Panel } from './Page';
import { CurrentLeaders, Leaderboard } from './Leaders';
import { Backlog, ExperimentPlan } from './Work';
import { RecentResults } from './Results';
import { Charts } from './Charts';
import { JobGraph } from './JobGraph';
import { Tag, Name } from './ui';
import { isOpenItem, isPastPlan } from './data';
import type { Roadmap, Running, Snapshot } from './types';

function Job({ row }: { row: Running }) {
  const [model, legacyTicket] = (row.id ?? '').split(', ticket ');
  const ticket = row.ticket?.slice(0, 6) || legacyTicket;
  const pct = row.progress == null ? null : Math.round(row.progress * 100);
  return <div className="card">
    <div className="k"><Tag value={row.kind} /> <Tag value={row.track} />
      {ticket && ' · ticket ' + ticket} · started {row.started}{row.eta && ' · job estimate ' + row.eta}
    </div>
    {pct != null && <>
      <div className="bar"><i style={{ width: pct + '%' }} /></div>
      <div className="s">{pct}% done{row.rev_s ? ' · ' + row.rev_s.toLocaleString('en-US') + ' reviews/s' : ''}</div>
    </>}
    <div className="fld what"><Name title={row.what} id={model === row.ticket ? undefined : model} /></div>
    <div className="fld">{row.decides || (row.linked === false && <span className="id">This job has no matching plan entry yet.</span>)}</div>
    {row.why && <div className="fld"><b>Why</b>{row.why}</div>}
    {row.job && row.job !== row.what && <div className="fld job">Queue job · {row.job}</div>}
  </div>;
}

function MiniTable({ headers, children }: { headers: string[]; children: ReactNode }) {
  return <div className="table-wrap"><table className="mini">
    <thead><tr>{headers.map(h => <th key={h}>{h}</th>)}</tr></thead><tbody>{children}</tbody>
  </table></div>;
}

function LiveWork({ data }: { data: Snapshot }) {
  return <>
    <div className="panel-head row"><h2><span className="ordinal">2.</span> What's going on</h2>
      <p className="hint" id="now-asof">Queue snapshot · {data.updated} Brussels time</p></div>
    <div className="now" id="now">
      {data.now.length ? data.now.map(row => <Job key={row.ticket ?? JSON.stringify([row.id, row.what, row.started])} row={row} />)
        : <div className="card"><div className="v">No running queue ticket</div></div>}
      <Charts data={data} archive={false} />
      {data.waiting.length > 0 && <>
        <h3>Waiting in the queue ({data.waiting.length})</h3>
        <MiniTable headers={['Ticket', 'Description', 'Flags']}>{data.waiting.map(w =>
          <tr key={w.ticket}><td className="w">{w.ticket.slice(0, 6)}</td>
            <td className="d"><Name title={w.what} id={w.id} /></td><td className="w">{w.flags}</td></tr>
        )}</MiniTable>
      </>}
      {data.recent.length > 0 && <details>
        <summary>Recent jobs ({data.recent.length})</summary>
        <MiniTable headers={['Ticket', 'Description', 'Finished', 'Status', 'Duration']}>{data.recent.map(w =>
          <tr key={w.ticket} className={w.exit && !w.outcome ? 'fail' : undefined}>
            <td className="w">{w.ticket.slice(0, 6)}</td><td className="d"><Name title={w.what} id={w.id} /></td>
            <td className="w">{w.date} {w.ended}</td>
            <td>{w.outcome ? `${w.outcome} (exit ${w.exit})` : w.exit == null ? '—' :
              w.exit === 0 ? <Tag value="ok" /> : <Tag value="fail" label={`${w.exit === 143 ? 'stopped' : 'failed'}, exit ${w.exit}`} />}</td>
            <td className="w n">{w.ran || '–'}</td>
          </tr>
        )}</MiniTable>
      </details>}
    </div>
  </>;
}

const hours = (seconds: number) => (seconds / 3600).toFixed(1) + ' h';

function RoadmapPanel({ road, data }: { road: Roadmap; data: Snapshot }) {
  const [index, setIndex] = useState(0);
  const window = road.windows[index];
  const total = Object.values(window.seconds).reduce((a, b) => a + b, 0);
  return <>
    <div className="panel-head row">
      <h2><span className="ordinal">3.</span> What's the plan</h2>
      <div className="filters" id="periods" role="group" aria-label="GPU time period">
        {road.windows.map((w, i) => <button key={w.label} className="chip" aria-pressed={i === index}
          onClick={() => setIndex(i)}>{w.label}</button>)}
      </div>
    </div>
    <div className="road-plan">
      <div><b>Weekly priorities</b><span id="weekly">{road.weekly}</span></div>
      <div><b>Monthly milestones</b><span id="monthly">{road.monthly}</span></div>
    </div>
    <div className="factory-links">
      <a href="#sec-plan">Active and planned experiments ({data.plan.filter(r => !isPastPlan(r)).length})</a>
      <a href="#sec-backlog">Open backlog ({data.backlog.filter(isOpenItem).length})</a>
    </div>
    <p id="allocation" className="hint" aria-live="polite">
      {window.start} to {window.end} · {hours(total)} of completed GPU jobs, including failed attempts. Bars show actual time shares. Markers show targets.
      {window.seconds.unassigned > 0 && ' Unassigned work accounts for ' + hours(window.seconds.unassigned) + '.'}
    </p>
    <div className="road-grid" id="goals">{road.goals.map(goal => {
      const time = window.seconds[goal.key] ?? 0;
      const pct = total ? time / total * 100 : 0;
      return <article key={goal.key}>
        <h3>{goal.name}</h3>
        <div className="road-number"><strong>{total ? pct.toFixed(1) + '%' : '—'}</strong>
          <span className="hint">{hours(time)} · target {goal.target}%</span></div>
        <div className="road-line" aria-hidden="true"><span style={{ width: pct + '%' }} /><i style={{ left: goal.target + '%' }} /></div>
        <p>{goal.milestone}</p><p className="hint">{goal.metric}</p>
      </article>;
    })}</div>
    <p className="hint" id="reviewed">Reviewed {road.reviewed}. Priorities are reviewed weekly and milestones monthly. Targets guide the ranking. Each job counts once under its main goal.</p>
  </>;
}

export const overview: Page = {
  archive: false,
  panels(data) {
    const panels: Panel[] = [{ id: 'leaders', label: 'Current leaders', content: <CurrentLeaders data={data.leaders} /> }];
    if (data.leaders?.ranking?.length) panels.push({ id: 'leaderboard', label: 'Leaderboard', content: <Leaderboard data={data.leaders} /> });
    panels.push({ id: 'sec-now', label: "What's going on", content: <LiveWork data={data} /> });
    if (data.graph) panels.push({ id: 'jobs', label: 'Job graph', content: <JobGraph graph={data.graph} backlog={data.backlog} results={data.results} plans={data.plan} /> });
    panels.push({ id: 'recent-results', label: 'Results · 48h', content: <RecentResults rows={data.results} /> });
    if (data.roadmap) panels.push({ id: 'sec-roadmap', label: "What's the plan", content: <RoadmapPanel road={data.roadmap} data={data} /> });
    panels.push(
      { id: 'sec-plan', label: 'Experiment plan', summary: 'Experiment plan', content: <ExperimentPlan data={data} archive={false} /> },
      { id: 'sec-backlog', label: 'Backlog', summary: 'Open backlog', content: <Backlog rows={data.backlog} archive={false} /> },
    );
    return panels;
  },
};
