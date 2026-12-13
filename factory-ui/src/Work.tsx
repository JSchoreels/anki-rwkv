import { useState } from 'react';
import { isOpenItem, isPastPlan, planState } from './data';
import type { BacklogItem, Plan, Snapshot } from './types';
import { Filters, Name, Paged, ResponsiveTable, Tag, Text } from './ui';

function at(date: Date, now: Date, estimate = false) {
  const tomorrow = new Date(now);
  tomorrow.setDate(now.getDate() + 1);
  const day = date.toDateString() === now.toDateString() ? ''
    : date.toDateString() === tomorrow.toDateString() ? 'tomorrow '
    : date.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' }) + ' ';
  return day + (estimate ? '~' : '') + date.toTimeString().slice(0, 5);
}

function nextBreak(config: Snapshot['gpu_break'], start: Date) {
  if (!config?.until) return;
  const until = Date.parse(config.until);
  if (!Number.isFinite(until) || until <= +start) return;
  const [sh, sm] = config.start.split(':').map(Number);
  const [eh, em] = config.end.split(':').map(Number);
  const end = new Date(start);
  end.setHours(eh, em, 0, 0);
  if (end <= start) end.setDate(end.getDate() + 1);
  if (+end > until) return;
  const begin = new Date(end);
  begin.setHours(sh, sm, 0, 0);
  if (begin >= end) begin.setDate(begin.getDate() - 1);
  return { begin, end, label: config.label || 'Break in GPU work', when: config.start + ' – ' + config.end };
}

interface ScheduleRow {
  job: Plan;
  when: string;
}

export function schedule(data: Snapshot, archive: boolean, now: Date): ScheduleRow[] {
  const rows = data.plan.filter(r => isPastPlan(r) === archive);
  if (archive) {
    return rows.sort((a, b) => (b.ended_at ?? '').localeCompare(a.ended_at ?? '')).map(job => {
      const start = job.started_at ? at(new Date(job.started_at), now) + ' – ' : 'ended ';
      return { job, when: job.ended_at ? start + at(new Date(job.ended_at), now) : job.when ?? '' };
    });
  }

  const scheduled: ScheduleRow[] = [], fixed: ScheduleRow[] = [];
  let cursor = now;
  for (const job of rows.filter(r => r.state === 'running')) {
    const start = job.started_at ? 'since ' + at(new Date(job.started_at), now) : job.when ?? '';
    let end = job.ends_at ? new Date(job.ends_at) : null;
    if (end && end < now) end = new Date(+now + 5 * 60000);
    if (end && end > cursor) cursor = end;
    scheduled.push({ job, when: start + (end ? ', ends ' + at(end, now, true) : '') });
  }
  for (const job of rows.filter(r => r.state !== 'running')) {
    if (!job.minutes) {
      fixed.push({ job, when: job.when ?? '' });
      continue;
    }
    const duration = job.minutes * 60000;
    const pause = nextBreak(data.gpu_break, cursor);
    if (pause && +cursor + duration > +pause.begin) {
      scheduled.push({ when: pause.when, job: { state: 'planned', what: pause.label, kind: 'break' } });
      cursor = pause.end;
    }
    const end = new Date(+cursor + duration);
    const finish = cursor.toDateString() === end.toDateString() ? '~' + end.toTimeString().slice(0, 5) : at(end, now, true);
    scheduled.push({ job, when: at(cursor, now, true) + ' – ' + finish });
    cursor = end;
  }
  return [...scheduled, ...fixed];
}

function Status({ job }: { job: Plan }) {
  if (job.kind === 'break') return null;
  const statuses = {
    running: ['running', 'running'], waiting: ['next', 'queued'], partial: ['idea', 'partly done'],
    planned: ['idea', 'planned'], hold: ['parked', 'on hold'], dropped: ['dropped', 'dropped'],
    done: ['done', job.exit ? 'failed, exit ' + job.exit : 'done'],
  };
  const [value, label] = statuses[planState(job)];
  return <Tag value={value} label={label} />;
}

export function ExperimentPlan({ data, archive }: { data: Snapshot; archive: boolean }) {
  const [now] = useState(() => new Date());
  const rows = schedule(data, archive, now);
  return <>
    <div className="panel-head"><p className="hint">{archive
      ? <>Completed, deferred and dropped experiments. <a href="factory.html#sec-plan">See the active plan →</a></>
      : <>Estimated times (~) are in your local time. Each experiment may include several jobs. <a href="factory-archive.html#sec-plan">Earlier and deferred plans →</a></>
    }</p></div>
    <Paged id="plan" label="experiments" rows={rows}>{slice =>
      <ResponsiveTable id="plan" headers={['When', 'Status', 'Kind', 'What', 'Decides']}
        cards={slice.map(({ job, when }, i) => <div className="rc" key={i}>
          <div className="l1"><span className="t"><Text value={when} /></span><Status job={job} /></div>
          <div className="tx"><Name title={job.what} id={job.id} /></div>
          {job.decides && <div className="sub">{job.decides}</div>}
          <div className="tg"><Tag value={job.kind} /><Tag value={job.track} /></div>
        </div>)}>
        {slice.map(({ job, when }, i) => <tr key={i} className={job.kind === 'break' ? 'brk' : undefined}>
          <td className={when.length > 32 ? 'when note' : 'when'}><Text value={when} /></td>
          <td><Status job={job} /></td><td>{job.kind ? <Tag value={job.kind} /> : '—'}</td>
          <td><Name title={job.what} id={job.id} track={job.track} /></td><td>{job.decides}</td>
        </tr>)}
      </ResponsiveTable>}
    </Paged>
  </>;
}

export function Backlog({ rows, archive }: { rows: BacklogItem[]; archive: boolean }) {
  const [status, setStatus] = useState('all');
  const items = rows.filter(row => isOpenItem(row) !== archive);
  const visible = items.filter(row => status === 'all' || row.status === status);
  return <>
    <div className="panel-head"><p className="hint">{archive
      ? <a href="factory.html#sec-backlog">See open work →</a>
      : <a href="factory-archive.html#sec-backlog">Parked, completed and dropped items →</a>
    }</p></div>
    <Filters id="filters" label="Filter by status" items={items.map(r => r.status)} selected={status} onSelect={setStatus} />
    <Paged id="backlog" label="items" rows={visible} key={status}>{slice =>
      <ResponsiveTable id="backlog" headers={['Status', 'Item', 'Why / next step']}
        cards={slice.map((r, i) => <div className="rc" key={i}>
          <div className="l1"><Tag value={r.status} /></div>
          <div className="tx"><Name title={r.item} id={r.id} track={r.track} /></div>
          <div className="sub">{r.why}</div>
        </div>)}>
        {slice.map((r, i) => <tr key={i}>
          <td><Tag value={r.status} /></td>
          <td><Name title={r.item} id={r.id} track={r.track} /></td>
          <td>{r.why}</td>
        </tr>)}
      </ResponsiveTable>}
    </Paged>
  </>;
}
