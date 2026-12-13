import { $, name, tag, ll, none, chips, pager } from './ui.js';
import { resultWindow, resultTime, isRecent } from './data.js';

// Times: started_at / ended_at / gpu_minutes / tickets come from the queue history (GPU rows only).
// Takeaway: `detail` {verdict, table {head, rows}, notes[]} when present, else the plain `takeaway` string.
const hm = (s) => s.slice(11, 16);
const dur = (m) => (m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, '0')}`);
const ran = (r) => (r.started_at ? `${r.started_at.slice(5, 10)} ${hm(r.started_at)} &rarr; ${r.ended_at.slice(5, 10) === r.started_at.slice(5, 10) ? '' : `${r.ended_at.slice(5, 10)} `}${hm(r.ended_at)}` : '');
const took = (r) => (none(r.gpu_minutes) ? '&ndash;' : `${dur(r.gpu_minutes)} GPU${r.tickets > 1 ? `<br><span class="id">${r.tickets} jobs</span>` : ''}`);
const take = (r) => {
  if (r.takeaway === 'pending') return '<span class="id">takeaway pending</span>';
  const d = r.detail;
  if (!d) return r.takeaway;
  const tb = d.table ? `<div class="tk-wrap"><table class="tk-table"><thead><tr>${d.table.head.map((h) => `<th>${h}</th>`).join('')}</tr></thead>`
    + `<tbody>${d.table.rows.map((row) => `<tr>${row.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>` : '';
  const notes = d.notes ? [].concat(d.notes) : [];  // a single string is accepted as one note
  const ul = notes.length ? `<ul>${notes.map((n) => `<li>${n}</li>`).join('')}</ul>` : '';
  return `<div class="tk">${tb}${ul}</div>`;
};
// Show-time inputs are the standard since 11-11; rows whose LogLoss columns were scored on normal inputs say so.
const inp = (r) => ((none(r.curve) && none(r.instant)) || r.inputs === 'show-time') ? '' : ' <span class="tag" title="Scored on normal inputs (the interval runs to the answer); not comparable with show-time numbers">normal inputs</span>';

// Refresh when a row crosses a boundary, even when a tab stays open for days.
// No recurring fetch, server task or additional publication is needed.
function watchWindow(rows, render) {
  let timer, deadline = 0;
  function refresh() {
    const now = Date.now();
    if (now < deadline) return;
    clearTimeout(timer);
    deadline = Infinity;
    const recent = new Set();
    for (const row of rows) {
      const start = resultTime(row);
      if (isRecent(row, now)) {
        recent.add(row);
        deadline = Math.min(deadline, start + resultWindow);
      } else if (start > now) deadline = Math.min(deadline, start);
    }
    render(recent);
    if (Number.isFinite(deadline)) timer = setTimeout(refresh, Math.min(2147483647, deadline - now + 5));
  }
  window.addEventListener('pageshow', refresh);
  document.addEventListener('visibilitychange', refresh);
  refresh();
}

function resultCard(r) {
  const score = none(r.curve) && none(r.instant) ? '' :
    `<div class="ll"><span>Curve ${ll(r.curve, r.curve_pct)}</span><span>Instant ${ll(r.instant, r.instant_pct)}${inp(r)}</span></div>`;
  const title = r.name.includes('<') ? r.name : r.name.split(': ')[0];
  const timing = r.started_at && r.ended_at ? ' · ' + ran(r) : '';
  const duration = none(r.gpu_minutes) ? '' : ' · ' + took(r).replace('<br>', ', ');
  const verdict = r.detail?.verdict || (r.takeaway === 'pending' ? 'Analysis pending' : '');
  return `<article class="result">
    <div class="result-top"><span class="result-date">${r.ended_at ? r.ended_at.slice(0, 10) + ' · ' + hm(r.ended_at) : r.date}</span>
      <h3>${name(title, r.id, '')}</h3>${tag(r.kind)}</div>
    ${score}
    ${verdict ? `<div class="verdict">${verdict}</div>` : ''}
    <details${verdict ? '' : ' open'}><summary>Evidence and evaluation</summary>
      ${title === r.name ? '' : `<p>${r.name}</p>`}
      <p class="hint">${r.eval || ''}${r.fork ? ' · ' + r.fork : ''}${timing}${duration} ${r.track ? tag(r.track) : ''}</p>
      ${take(r)}
    </details>
  </article>`;
}

export function drawRecent(rows) {
  watchWindow(rows, recent => {
    $('recent-count').textContent = recent.size
      ? `${recent.size} result${recent.size === 1 ? '' : 's'} · Brussels time`
      : 'No results in the last 48 hours. Earlier results are in the archive.';
    $('recent-list').innerHTML = [...recent].sort((a,b) => resultTime(b) - resultTime(a)).map(resultCard).join('');
  });
}

export function drawArchive(results) {
  const scope = $('result-scope'), search = $('result-search');
  const rows = results.map(row => ({
    ...row,
    group: ({ 'gpu-eval': 'gpu-score', 'cpu-score': 'cpu', 'cpu-analysis': 'cpu' })[row.kind] || row.kind,
    query: [row.id, row.name, row.track, row.takeaway, row.eval, row.fork, JSON.stringify(row.detail)].join(' ').toLowerCase()
  }));
  const setRows = pager('results-pages', 'results', 10, matches => {
    $('results').innerHTML = matches.map(resultCard).join('');
  });
  let active = 'all', matches = [];
  function filter(keepPage = false) {
    const terms = search.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
    const found = matches.filter(row => terms.every(term => row.query.includes(term)));
    const groups = [...new Set(matches.map(row => row.group))];
    if (!groups.includes(active)) active = 'all';
    $('kinds').replaceChildren();
    chips('kinds', groups, found, 'group', key => {
      active = key;
      setRows(found.filter(row => key === 'all' || row.group === key));
    }, active);
    setRows(found.filter(row => active === 'all' || row.group === active), keepPage);
  }
  search.addEventListener('input', () => filter());
  watchWindow(rows, recent => {
    scope.options[0].textContent = `Older than 48 hours (${rows.length - recent.size})`;
    scope.options[1].textContent = `All dates (${rows.length})`;
    function selectDates(keepPage) {
      matches = scope.value === 'all' ? rows : rows.filter(row => !recent.has(row));
      filter(keepPage);
    }
    scope.onchange = () => selectDates(false);
    selectDates(true);
  });
}
