// One small SVG line chart per head (curve, instant) from D.charts: points [epoch, curve, instant], a dashed
// reference line (ref) and optional result markers (marks).
export function epochChart(c) {
  const W = 320, H = 190, L = 46, R = 10, T = 10, B = 30;
  const panel = (head, idx) => {
    const ys = c.points.map((p) => p[idx]).concat(c.ref ? [c.ref[head]] : [], (c.marks || []).map((m) => m[head]));
    let lo = Math.min(...ys), hi = Math.max(...ys); const pad = (hi - lo) * 0.08 || 0.001; lo -= pad; hi += pad;
    const n = Math.max(c.epochs || 0, ...c.points.map((p) => p[0]));
    const x = (e) => L + (W - L - R) * (e - 1) / Math.max(1, n - 1), y = (v) => T + (H - T - B) * (hi - v) / (hi - lo);
    const ticks = [0, 1, 2, 3, 4].map((i) => lo + (hi - lo) * i / 4);
    let s = ticks.map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" font-size="10" fill="var(--muted)">${v.toFixed(3)}</text>`).join('');
    for (let e = 1; e <= n; e++) if (n <= 12 || e === 1 || e % 4 === 0) s += `<text x="${x(e)}" y="${H - B + 14}" text-anchor="middle" font-size="10" fill="var(--muted)">${e}</text>`;
    s += `<text x="${(L + W - R) / 2}" y="${H - 2}" text-anchor="middle" font-size="10" fill="var(--muted)">epoch</text>`;
    if (c.ref) s += `<line x1="${L}" x2="${W - R}" y1="${y(c.ref[head])}" y2="${y(c.ref[head])}" stroke="var(--muted)" stroke-dasharray="5 4"><title>${c.ref.label}: ${c.ref[head].toFixed(5)}</title></line>`;
    s += `<polyline fill="none" stroke="var(--accent)" stroke-width="2" stroke-linejoin="round" points="${c.points.map((p) => `${x(p[0])},${y(p[idx])}`).join(' ')}"/>`;
    s += c.points.map((p) => `<circle cx="${x(p[0])}" cy="${y(p[idx])}" r="3" fill="var(--accent)"><title>epoch ${p[0]}: ${p[idx].toFixed(5)}</title></circle>`).join('');
    s += (c.marks || []).map((m) => `<rect x="${x(m.epoch) - 4}" y="${y(m[head]) - 4}" width="8" height="8" fill="var(--c-extend)"><title>${m.label}: ${m[head].toFixed(5)}</title></rect>`).join('');
    return `<div style="flex:1 1 280px;min-width:0"><div class="s"><b>${head}</b> (last: ${c.points[c.points.length - 1][idx].toFixed(5)})</div><svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${head} LogLoss per epoch">${s}</svg></div>`;
  };
  const key = (sw, label) => `<span style="display:inline-flex;align-items:center;gap:5px;margin-right:14px">${sw}${label}</span>`;
  const legend = key('<svg width="18" height="8"><line x1="0" x2="18" y1="4" y2="4" stroke="var(--accent)" stroke-width="2"/></svg>', 'per epoch')
    + (c.ref ? key('<svg width="18" height="8"><line x1="0" x2="18" y1="4" y2="4" stroke="var(--muted)" stroke-dasharray="5 4"/></svg>', c.ref.label) : '')
    + (c.marks || []).map((m) => key('<svg width="8" height="8"><rect width="8" height="8" fill="var(--c-extend)"/></svg>', m.label)).join('');
  return `<h3>${c.title}${c.id ? ` <span class="id">(${c.id})</span>` : ''}</h3><div class="s">${legend}</div>`
    + `<div style="display:flex;flex-wrap:wrap;gap:16px">${panel('curve', 1)}${panel('instant', 2)}</div>${c.note ? `<div class="s">${c.note}</div>` : ''}`;
}

export function activeChart(data, chart) {
  return chart.id && (data.now || []).some(row => (row.id || '').split(',')[0] === chart.id);
}
