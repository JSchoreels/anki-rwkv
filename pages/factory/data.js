// Display rules are independent of the DOM and the viewer's time zone.
export const isPastPlan = row => ['done', 'hold', 'dropped'].includes(row.state);
export const isOpenItem = row => ['next', 'idea'].includes(row.status);
export const resultWindow = 48 * 60 * 60 * 1000;

export function resultTime(row) {
  // Old date-only records have no reliable time or year. Keep them in the archive.
  const stamp = row.ended_at || (row.auto && row.first_seen);
  return stamp ? Date.parse(stamp) : NaN;
}

export function isRecent(row, now) {
  const age = now - resultTime(row);
  return age >= 0 && age < resultWindow;
}

export function rankModels(models, metric, size = '') {
  const scored = models.filter(row => Number.isFinite(row[metric]));
  // The baseline stays fixed even when the size filter hides it.
  const baseline = scored.find(row => row.size === 'Big' && row.id === 'SM187' && row.curve != null);
  const base = baseline?.[metric];
  const best = new Map();
  for (const row of scored) {
    best.set(row.size, Math.min(row[metric], best.get(row.size) ?? Infinity));
  }
  // LogLoss is not a probability. Both pp differences use the same normalized index.
  const gap = (value, reference) => base > 0 ? 100 * (value - reference) / base : null;
  const rows = scored.filter(row => !size || row.size === size)
    .sort((a, b) => a[metric] - b[metric])
    .map(row => ({
      ...row, loss: row[metric],
      vsSize: gap(row[metric], best.get(row.size)),
      vsBig: gap(row[metric], base)
    }));
  return { rows, baseline };
}
