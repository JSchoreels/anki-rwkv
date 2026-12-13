import { $, none, trk } from './ui.js';
import { startPage } from './page.js';
import { activeChart, epochChart } from './chart.js';
import { drawArchive } from './results.js';
import { drawPlan, drawBacklog } from './work.js';

// Headline comparison: rows {variant, note, curve, instant, curve_pct, instant_pct, eval, ref} (variant = short name, note = details; ships = the Anki fork build that ships it, ships_href its release, ships_pending = only on fork main); the `ref` row is the big model.
// `quant` per row: one shared value becomes a footnote under the table, mixed values get a Quant. column.
// Missing gaps are computed against the ref row (positive = worse than the big model).
const QUANT = { 'w8+s8': '8-bit weights and 8-bit card/note state (w8+s8). The app runs the big model with full-precision weights and 8-bit state; 8-bit weights change its LogLoss by &le; 0.01%',
  'fp32': 'none, full precision (fp32)' };
const cmpTable = (all) => {
  // reference first, then leak-free rows, then rows trained on the deleted-card leak inputs (flagged)
  const rows = [...all.filter((r) => r.ref), ...all.filter((r) => !r.ref && !r.leak), ...all.filter((r) => !r.ref && r.leak)];
  const ref = rows.find((r) => r.ref) || {};
  const leaky = rows.some((r) => r.leak);
  const gap = (v, p, f) => (!none(p) ? p : (none(v) || none(f) ? null : (v / f - 1) * 100));
  const num = (v) => (none(v) ? '&ndash;' : v.toFixed(v < 0.4 ? 5 : 4));
  const pc = (p, isRef) => (isRef ? '<td class="n">&ndash;</td>' : none(p) ? '<td class="n">&ndash;</td>'
    : `<td class="n ${p <= 0.25 ? 'good' : p <= 0.5 ? 'mid' : 'far'}">${p > 0 ? '+' : ''}${p.toFixed(2)}%</td>`);
  const dated = rows.some((r) => r.date);  // date column only when a row carries one
  const quants = [...new Set(rows.map((r) => r.quant || ''))];
  const qcol = quants.length > 1;
  const trs = rows.map((r, i) => `<tr class="${r.leak ? 'leak' : r.ref ? 'ref' : i === rows.findIndex((x) => !x.ref) ? 'top' : ''}"><td>${r.variant}${r.leak ? ' <span class="tag leak">leak inputs</span>' : ''}${r.ships ? (r.ships_href ? ` <a class="tag ship${r.ships_pending ? ' pending' : ''}" href="${r.ships_href}">${r.ships}</a>` : ` <span class="tag ship${r.ships_pending ? ' pending' : ''}">${r.ships}</span>`) : ''}${r.note ? `<div class="vnote">${r.note}</div>` : ''}</td>`
    + `<td class="n">${num(r.curve)}</td><td class="n">${num(r.instant)}</td>`
    + (leaky ? '' : pc(gap(r.curve, r.curve_pct, ref.curve), r.ref) + pc(gap(r.instant, r.instant_pct, ref.instant), r.ref))
    + (qcol ? `<td class="n ev">${QUANT[r.quant] ? r.quant : (r.quant || '&ndash;')}</td>` : '')
    + `<td class="n ev">${r.eval || ''}</td>` + (dated ? `<td class="n ev">${r.date || ''}</td>` : '') + '</tr>').join('');
  return `<div class="cmp"><table><thead><tr><th>Variant</th><th class="n">Curve</th><th class="n">Instant</th>`
    + (leaky ? '' : '<th class="n">&Delta; curve</th><th class="n">&Delta; instant</th>') + (qcol ? '<th class="n">Quant.</th>' : '')
    + '<th class="n">Eval</th>' + (dated ? '<th class="n">Date</th>' : '') + `</tr></thead><tbody>${trs}</tbody></table>`
    + (!qcol && quants[0] ? `<div class="foot">All rows quantized: ${QUANT[quants[0]] || quants[0]}.</div>` : '')
    + '</div>';
};
// The RWKV family: one row per size x variant, show-time LogLoss and % vs the reference big model.
function drawFamily(F) {
  if (!F) { $('sec-family').hidden = true; return; }
  // One row per size; the Big two-head model is the reference, Tiny also shows its delta against Small.
  const get = (size, variant) => F.rows.find((r) => r.size === size && r.variant === variant);
  const big = get('Big', 'Two-head'), num = (x) => x.toLocaleString('en-US');
  const sizes = [...new Set(F.rows.map((r) => r.size))];
  const pc = (v, r) => (v / r - 1) * 100, sg = (p) => `${p > 0 ? '+' : '&minus;'}${Math.abs(p).toFixed(Math.abs(p) >= 10 ? 1 : 2)}%`;
  // LogLoss: green = better, orange = worse, grey = within 0.05% (the minimum effect); size: share saved
  const dLL = (v, r) => { const p = pc(v, r); return `<span class="d ${p <= 0.25 ? 'good' : p <= 0.5 ? 'mid' : 'bad'}">${sg(p)}</span>`; };
  const dSz = (v, r) => `<span class="d ${v < r ? 'good' : v > r ? 'bad' : 'flat'}">${sg(pc(v, r))}</span>`;
  const REF = '<span class="d ref">reference</span>';
  const vsSmall = (x) => x ? `<div class="vs">${x} <span class="id">vs Small</span></div>` : '';
  const st = (k) => `<span class="tag fam-${k}">${{ done: 'ready', running: 'training', queued: 'queued' }[k] || k}</span>`;
  const model = (r) => `<b>${r.id}</b>`;
  const stat = (r) => st(r.state);
  const eta = (r) => r.eta ? `<span class="eta">${r.eta}</span>` : '<span class="id">&ndash;</span>';
  // one LogLoss cell: value, delta vs Big's two-head (reference cell for Big's own two-head), and for Tiny vs Small
  const ll = (r, head) => {
    const v = r[head];
    if (none(v)) return '<span class="id">not scored yet</span>';
    if (r === big) return `<b>${v.toFixed(5)}</b><div>${REF}</div>`;
    const sm = r.size === 'Tiny' ? get('Small', r.variant) : null;
    return `<b>${v.toFixed(5)}</b><div>${dLL(v, big[head])}</div>${sm && !none(sm[head]) ? vsSmall(dLL(v, sm[head])) : ''}`;
  };
  const sz = (size, key, unit) => {
    const r = get(size, 'Two-head'), v = r[key];
    if (size === 'Big') return `${num(v)}${unit}<div>${REF}</div>`;
    const sm = size === 'Tiny' ? get('Small', 'Two-head')[key] : null;
    return `${num(v)}${unit}<div>${dSz(v, big[key])}</div>${sm ? vsSmall(dSz(v, sm)) : ''}`;
  };
  $('family-eval').innerHTML = `${F.eval}. Every % is against the Big two-head model (${big.id}); the Tiny rows also show the change against Small. `
    + `LogLoss: lower is better; same colour code as the headline: <span class="d good">&le; +0.25%</span>, <span class="d mid">+0.25 to +0.50%</span>, `
    + `<span class="d bad">above +0.50%</span>. Parameters and memory: <span class="d good">&minus;%</span> = saved.`;
  const trs = [], cs = [];
  sizes.forEach((size) => {
    const rows = F.rows.filter((r) => r.size === size), n = rows.length;
    rows.forEach((r, k) => {
      const io = r.variant === 'Instant-Only';
      trs.push(`<tr class="${k === 0 ? 'grp' : ''}">`
        + (k === 0 ? `<td class="size" rowspan="${n}">${size}</td><td class="num" rowspan="${n}">${sz(size, 'params', '')}</td>`
          + `<td class="num" rowspan="${n}">${sz(size, 'mem_b', ' B')}</td>` : '')
        + `<td class="v"><b>${r.variant}</b></td><td>${model(r)}</td>`
        + `<td class="num">${io && none(r.curve) ? '<span class="id">not trained</span>' : ll(r, 'curve')}</td><td class="num">${ll(r, 'instant')}</td>`
        + `<td class="m">${stat(r)}</td><td class="e">${eta(r)}</td></tr>`);
    });
    cs.push(`<div class="card"><div class="k"><b>${size}</b></div>`
      + `<div class="fld"><b>Parameters</b>${sz(size, 'params', '')}</div><div class="fld"><b>Memory per card + note</b>${sz(size, 'mem_b', ' B')}</div>`
      + rows.map((r) => `<div class="fld"><b>${r.variant}</b>${model(r)} ${stat(r)}${r.eta ? `<div><b>ETA</b> ${eta(r)}</div>` : ''}`
        + `<div>${r.variant === 'Two-head' ? `<b>Curve</b> ${ll(r, 'curve')} ` : ''}<b>Instant</b> ${ll(r, 'instant')}</div></div>`).join('') + '</div>');
  });
  $('family').innerHTML = '<thead><tr><th>Size</th><th>Parameters</th><th>Memory per card + note</th><th>Variant</th><th>Model</th>'
    + '<th>Curve</th><th>Instant</th><th>Status</th><th>ETA</th></tr></thead><tbody>' + trs.join('') + '</tbody>';
  $('family-cards').innerHTML = cs.join('');
  const uses = [...new Map(F.rows.map((r) => [r.variant, r.use])).entries()];
  $('family-note').innerHTML = uses.map(([v, u]) => `<b>${v}</b>: ${u}.`).join(' ')
    + ' Curve and instant are show-time LogLoss. ' + (F.note || '');
  drawGen(F.gen);
}

// Previous family generation -> current candidates: one row per size x variant, paired change with CI.
function drawGen(G) {
  if (!G || !G.rows) return;
  $('gen-wrap').hidden = false;
  const f2 = (x) => `${x > 0 ? '+' : x < 0 ? '&minus;' : ''}${Math.abs(x).toFixed(3)}`;
  const nm = (m) => `${m.name} <span class="id">(${m.id})</span>`;
  const llv = (m, head) => (m && !none(m[head]) ? m[head].toFixed(5) : null);
  // change cell: % with CI, green when CI below 0 and at least 0.05% better, grey otherwise
  const dc = (d, bw) => {
    if (!d) return '<span class="id">&ndash;</span>';
    const cls = d[2] < 0 && d[0] <= -0.05 ? 'good' : d[1] > 0 ? 'bad' : 'flat';
    return `<span class="d ${cls}">${f2(d[0])}%</span><div class="vs"><span class="id">[${f2(d[1])}, ${f2(d[2])}]</span></div>`
      + (bw ? `<div class="vs"><span class="id">${bw} users</span></div>` : '');
  };
  const head = (r, h) => {
    const io = r.variant === 'Instant-Only' && h === 'curve';
    if (io) return { p: '<span class="id">not trained</span>', c: '', d: '' };
    const p = llv(r.prev, h), c = llv(r.cur, h);
    return { p: p ? `<b>${p}</b>` : '&ndash;', c: r.cur ? (c ? `<b>${c}</b>` : '&ndash;') : '<span class="id">unchanged</span>', d: r.cur ? dc(r['d_' + h], r['bw_' + h]) : '' };
  };
  $('gen-title').innerHTML = G.title;
  $('gen-eval').innerHTML = `Previous = ${G.prev}; current = ${G.cur}. ${G.eval}.`;
  const sizes = [...new Set(G.rows.map((r) => r.size))], trs = [], cs = [];
  sizes.forEach((size) => {
    const rows = G.rows.filter((r) => r.size === size);
    rows.forEach((r, k) => {
      const cu = head(r, 'curve'), ins = head(r, 'instant');
      const cur = r.cur ? `${nm(r.cur)}${r.cur.go ? ` <span class="tag fam-done">go ${r.cur.go}</span>` : ''}` : `<span class="id">${r.why}</span>`;
      trs.push(`<tr class="${k === 0 ? 'grp' : ''}">` + (k === 0 ? `<td class="size" rowspan="${rows.length}">${size}</td>` : '')
        + `<td class="v"><b>${r.variant}</b></td><td>${nm(r.prev)}</td><td>${cur}</td>`
        + `<td class="num sep">${cu.p}</td><td class="num">${cu.c}</td><td class="num">${cu.d}</td>`
        + `<td class="num sep">${ins.p}</td><td class="num">${ins.c}</td><td class="num">${ins.d}</td>`
        + `<td class="sep">${r.time_prev}</td><td>${r.time_cur}</td></tr>`);
      cs.push(`<div class="card"><div class="k"><b>${size} ${r.variant}</b></div>`
        + `<div class="fld"><b>Previous</b>${nm(r.prev)}</div><div class="fld"><b>Current</b>${cur}</div>`
        + (r.variant === 'Two-head' ? `<div class="fld"><b>Curve</b>${cu.p} &rarr; ${cu.c} ${cu.d}</div>` : '')
        + `<div class="fld"><b>Instant</b>${ins.p} &rarr; ${ins.c} ${ins.d}</div>`
        + `<div class="fld"><b>Answer time</b>${r.time_prev} &rarr; ${r.time_cur}</div></div>`);
    });
  });
  $('family-gen').innerHTML = '<thead><tr><th rowspan="2">Size</th><th rowspan="2">Variant</th><th rowspan="2">Previous (11-13 release)</th><th rowspan="2">Current candidate</th>'
    + '<th class="grp sep" colspan="3">Curve LogLoss</th><th class="grp sep" colspan="3">Instant LogLoss</th><th class="grp sep" colspan="2">Answer-time head</th></tr>'
    + '<tr><th class="sep">previous</th><th>current</th><th>change</th><th class="sep">previous</th><th>current</th><th>change</th><th class="sep">previous</th><th>current</th></tr></thead>'
    + '<tbody>' + trs.join('') + '</tbody>';
  $('gen-cards').innerHTML = cs.join('');
  $('gen-note').innerHTML = G.note + '.';
}

function drawBenchmarks(D) {
  for (const h of D.headline || []) {
    const excluded = h.compare?.some(r => r.leak);
    const destination = !h.compare ? 'training-cards' : excluded ? 'excluded-cards' : 'headline-cards';
    const rows = excluded ? h.compare.map(r => ({...r, variant: r.variant.replace(/^Best: /, '')})) : h.compare;
    $(destination).insertAdjacentHTML('beforeend', `<div class="card${h.big ? ' big' : ''}${rows ? ' wide' : ''}"><div class="k">${h.k}${trk(h.track)}</div>`
      + (excluded ? '' : `<div class="v">${h.v}</div>`)
      + (rows ? cmpTable(rows) : `<div class="s">${h.s || ''}</div>`)
      + (h.link ? `<div class="s"><a href="${h.link.href}">${h.link.text}</a></div>` : '') + '</div>');
  }
  $('excluded-benchmarks').hidden = !$('excluded-cards').childElementCount;
  $('past-charts').innerHTML = (D.charts || []).filter(c => !activeChart(D, c)).map(epochChart).join('');
}

startPage({
  'sec-results': data => drawArchive(data.results || []),
  headline: drawBenchmarks,
  'sec-family': data => drawFamily(data.family),
  'sec-plan': data => drawPlan(data, true),
  'sec-backlog': data => drawBacklog(data.backlog || [], true)
});
