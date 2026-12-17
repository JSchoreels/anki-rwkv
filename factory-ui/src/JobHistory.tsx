import { useLayoutEffect, useMemo, useRef } from 'react';
import type { FactoryTask, Plan, Result } from './types';
import { historyEntries, historyGroups, type HistoryFilter } from './historyEntries';
import { ResultCard } from './Results';
import { Name, Text } from './ui';
import { timing } from './jobView';

interface Props {
  results: Result[];
  plans: Plan[];
  milestones: FactoryTask[];
  onLocate: (milestone: FactoryTask) => void;
  filter: HistoryFilter;
  setFilter: (filter: HistoryFilter) => void;
  picked: string;
  setPicked: (key:string) => void;
}

const monthFormat = new Intl.DateTimeFormat('en-GB', {month:'long',year:'numeric',timeZone:'UTC'});
const dayFormat = new Intl.DateTimeFormat('en-GB', {day:'numeric',month:'short',year:'numeric',timeZone:'UTC'});
const dayLabel = (day: string) => day ? dayFormat.format(new Date(day)) : 'Date unknown';

export function JobHistory({ results, plans, milestones, onLocate, filter, setFilter, picked, setPicked }: Props) {
  const entries = useMemo(() => historyEntries(results, plans, milestones), [results, plans, milestones]);
  const list = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const region = list.current;
    const row = region?.querySelector('.job-history-row[aria-expanded=true]');
    if (region && row) region.scrollTop += row.getBoundingClientRect().top - region.getBoundingClientRect().top - region.clientTop;
  }, [picked]);
  const groups = useMemo(() => historyGroups(entries, filter), [entries, filter]);
  const months = [...new Set(entries.map(e => e.day.slice(0,7)).filter(Boolean))];
  const jobs = entries.filter(e => e.plan).length;
  const dates = entries.filter(e => e.day);
  const update = (patch: Partial<HistoryFilter>) => {
    setFilter({...filter,...patch});
    setPicked('');
  };
  return <div className="job-past">
    <div className="job-past-tools">
      <input className="btn" type="search" value={filter.query} aria-label="Search job history"
        placeholder="Search by model, ID or outcome" onChange={e => update({query:e.target.value})} />
      <select className="btn" aria-label="History month" value={filter.month} onChange={e => update({month:e.target.value})}>
        <option value="">All months</option>
        {months.map(m => <option key={m} value={m}>{monthFormat.format(new Date(m+'-01'))}</option>)}
      </select>
      <select className="btn" aria-label="History records" value={filter.source}
        onChange={e => update({source:e.target.value as HistoryFilter['source']})}>
        <option value="all">All records</option>
        <option value="results">Results · {results.length}</option>
        <option value="jobs">Completed jobs · {jobs}</option>
      </select>
      <span className="hint" aria-live="polite">{groups.length} {groups.length === 1 ? 'entry' : 'entries'}</span>
    </div>
    <div className="job-past-info">
      {dates.length > 0 && <span>{dayLabel(dates.at(-1)!.day)} – {dayLabel(dates[0].day)} · Brussels time</span>}
      <span>Grouped by ID, latest activity first. Earlier reports lack dependency records.</span>
    </div>
    <div className="job-timeline" ref={list} key={JSON.stringify(filter)} role="region" aria-label="Factory history">
      {!groups.length && <p className="hint">No matching records. Try another ID or month.</p>}
      {groups.map(([key, rows]) => {
        const latest = rows[0];
        const reports = rows.filter(r => r.result);
        const finished = rows.filter(r => r.plan).length;
        const decision = rows.find(r => r.milestone)?.milestone;
        const first = reports[0]?.result;
        const related = milestones.find(m => m.id === latest.id);
        const outcome = decision?.outcome || first?.detail?.verdict || first?.takeaway;
        const open = key === picked;
        return <article className="job-history-item" key={key}>
          <button type="button" className="job-history-row" aria-expanded={open} onClick={() => setPicked(open ? '' : key)}>
            <span className="job-history-day">{dayLabel(latest.day)}</span>
            <span className="job-history-title">
              <strong><Name title={decision?.title ?? reports[0]?.title ?? latest.title} id={latest.id} /></strong>
              {outcome && <span><Text value={outcome} /></span>}
            </span>
            <span className="job-history-tags">
              {decision && <span>Milestone</span>}
              {!!reports.length && <span>{reports.length} {reports.length === 1 ? 'result' : 'results'}</span>}
              {!!finished && <span>{finished} {finished === 1 ? 'job' : 'jobs'}</span>}
            </span>
            <span aria-hidden="true">{open ? '−' : '+'}</span>
          </button>
          {open && <div className="job-history-body">
            {related && <button className="job-link" onClick={() => onLocate(related)}>Show {related.title} ({related.id}) in graph →</button>}
            {rows.map(({result,plan,milestone},i) => result ? <div key={i}>
              <ResultCard row={result} />
              {result.link?.href?.startsWith('https://github.com/JSchoreels/') &&
                <a className="section-link" href={result.link.href}>{result.link.text || 'Read report'} →</a>}
            </div> : <div className="job-history-record" key={i}>
              <div className="hint">{plan ? 'Completed job' : 'Milestone'} · {timing({...(plan ?? milestone), state:'done'}).detail}</div>
              <b><Text value={plan?.what ?? milestone?.title} /></b>
              <div><Text value={plan?.decides ?? milestone?.outcome} /></div>
            </div>)}
          </div>}
        </article>;
      })}
    </div>
  </div>;
}
