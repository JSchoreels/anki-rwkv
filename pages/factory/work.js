import { $, tag, trk, name, T, chips, pager } from './ui.js';
import { isPastPlan, isOpenItem } from './data.js';

// ---- live timetable: laid out here, at page load, from the generated states and the current time
const pad = (n) => String(n).padStart(2, '0');
const hm = (d) => `${pad(d.getHours())}:${pad(d.getMinutes())}`;
const sameDay = (a, b) => a.toDateString() === b.toDateString();
const dayWord = (d, ref) => {
  if (sameDay(d, ref)) return '';
  const next = new Date(ref); next.setDate(next.getDate() + 1);
  return sameDay(d, next) ? 'tomorrow ' : `${d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' })} `;
};
const at = (d, ref, est) => `${dayWord(d, ref)}${est ? '~' : ''}${hm(d)}`;
const STATE = {
  running: () => '<span class="tag running">running</span>',
  waiting: () => '<span class="tag next">queued</span>',
  done: (r) => `<span class="tag done">${r.exit ? 'failed, exit ' + r.exit : 'done'}</span>`,
  partial: () => '<span class="tag idea">partly done</span>',
  planned: () => '<span class="tag idea">planned</span>',
  hold: () => '<span class="tag parked">on hold</span>',
  dropped: () => '<span class="tag dropped">dropped</span>',
};

// Break config {start:"22:00", end:"02:00", until:"2026-10-18T02:00", label}: a daily break, the last one ending at
// `until`. No GPU job starts unless it also ends before the break starts; otherwise it starts when the break ends.
// Returns the first break ending after `t` (t may be inside it), or null past `until` (drop the key to remove it).
function breakWindow(cfg, t) {
  if (!cfg || !cfg.until) return null;
  const until = new Date(cfg.until);
  if (isNaN(until) || until <= t) return null;
  const [sh, sm] = cfg.start.split(':').map(Number); const [eh, em] = cfg.end.split(':').map(Number);
  const len = (((eh * 60 + em) - (sh * 60 + sm)) + 1440) % 1440 || 1440;
  let end = new Date(t); end.setHours(eh, em, 0, 0);
  if (end <= t) end = new Date(end.getTime() + 86400000);
  if (end > until) return null;
  return { start: new Date(end.getTime() - len * 60000), end, label: cfg.label || 'Break: no GPU work', text: `${cfg.start} &ndash; ${cfg.end}` };
}

function layout(D, nowD) {
  let brk = null;
  const done = [], running = [], pending = [], fixed = [];
  (D.plan || []).forEach((r) => {
    if (r.state === 'done' && r.ended_at) done.push(Object.assign({}, r, { s: r.started_at ? new Date(r.started_at) : null, e: new Date(r.ended_at) }));
    else if (r.state === 'running' && r.started_at) {
      let e = r.ends_at ? new Date(r.ends_at) : null;
      if (e && e < nowD) e = new Date(nowD.getTime() + 5 * 60000); // overrun: assume a few more minutes
      running.push(Object.assign({}, r, { s: new Date(r.started_at), e }));
    } else if (isPastPlan(r) || (r.when && !r.minutes)) fixed.push(r);
    else pending.push(r);
  });
  done.sort((a, b) => a.e - b.e);
  let cursor = new Date(Math.max(nowD.getTime(), ...running.map((r) => (r.e ? r.e.getTime() : 0))));
  const laid = []; let breakAt = -1;
  pending.forEach((r) => {
    const m = r.minutes || 0;
    let s = new Date(cursor);
    const b = breakWindow(D.gpu_break, s);
    if (b && (s >= b.start || s.getTime() + m * 60000 > b.start.getTime())) {
      s = new Date(b.end);
      if (breakAt < 0) { breakAt = laid.length; brk = b; }
    }
    const e = new Date(s.getTime() + m * 60000);
    laid.push(Object.assign({}, r, { s, e }));
    cursor = e;
  });
  return { done, running, laid, fixed, brk, breakAt };
}

function whenText(r, nowD) {
  if (r.state === 'done') return r.e ? `${r.s ? at(r.s, nowD, false) + ' &ndash; ' : 'ended '}${at(r.e, nowD, false)}` : r.when || '';
  if (r.state === 'running') return `since ${at(r.s, nowD, false)}${r.e ? `, ends ${at(r.e, nowD, true)}` : ''}`;
  if (r.state === 'hold' || r.state === 'dropped' || (r.when && !r.minutes)) return r.when || '';
  return `${at(r.s, nowD, true)} &ndash; ${sameDay(r.s, r.e) ? '' : dayWord(r.e, nowD)}~${hm(r.e)}`;
}

export function drawPlan(data, archive) {
  const now = new Date();
  const { done, running, laid, fixed, brk, breakAt } = layout(data, now);
  const items = archive ? [...done.reverse(), ...fixed.filter(isPastPlan)]
    : [...running, ...laid, ...fixed.filter(r => !isPastPlan(r))];
  if (!archive && breakAt >= 0) items.splice(running.length + breakAt, 0, { brk });
  if (!archive && $('n-plan')) $('n-plan').textContent = `(${items.filter(row => !row.brk).length})`;

  const setRows = pager('plan-pages', 'experiments', 12, rows => {
    const trs = [], cards = [];
    for (const r of rows) {
      if (r.brk) {
        const b = r.brk;
        trs.push(`<tr class="brk"><td class="when">${b.text}</td><td></td><td>${tag('break')}</td><td>${b.label}</td><td></td></tr>`);
        cards.push(`<div class="rc brk">${b.text} · ${b.label}</div>`);
        continue;
      }
      const when = whenText(r, now), status = STATE[r.state]?.(r) || '';
      trs.push(`<tr><td class="when${when.length > 32 ? ' note' : ''}">${when}</td><td>${status}</td><td>${tag(r.kind) || '—'}</td><td>${name(r.what, r.id, r.track)}</td><td>${r.decides || ''}</td></tr>`);
      cards.push(`<div class="rc"><div class="l1"><span class="t">${when}</span>${status}</div><div class="tx">${name(r.what, r.id, '')}</div>`
        + (r.decides ? `<div class="sub">${r.decides}</div>` : '') + `<div class="tg">${tag(r.kind)}${trk(r.track)}</div></div>`);
    }
    T('plan', ['When', 'Status', 'Kind', 'What', 'Decides'], trs);
    $('plan-cards').innerHTML = cards.join('');
  });
  setRows(items);
}

export function drawBacklog(backlog, archive) {
  const items = backlog.filter(row => isOpenItem(row) !== archive);
  if (!archive && $('n-backlog')) $('n-backlog').textContent = `(${items.length})`;
  const setRows = pager('backlog-pages', 'items', 12, rows => {
    T('backlog', ['Status', 'Item', 'Why / next step'], rows.map(r =>
      `<tr><td>${tag(r.status)}</td><td>${name(r.item, r.id, r.track)}</td><td>${r.why}</td></tr>`));
    $('backlog-cards').innerHTML = rows.map(r =>
      `<div class="rc"><div class="l1">${tag(r.status)}</div><div class="tx">${name(r.item, r.id, r.track)}</div><div class="sub">${r.why}</div></div>`).join('');
  });
  chips('filters', [...new Set(items.map(r => r.status))], items, 'status', key =>
    setRows(key === 'all' ? items : items.filter(r => r.status === key)));
  setRows(items);
}
