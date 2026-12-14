import type { BacklogItem, Head, Plan, RankedModel, Result, ResultTime, Size, Snapshot } from './types';

export function parseSnapshot(text: string, decode: (entity: string) => string): Snapshot {
  const data = JSON.parse(text, (_, value) => typeof value === 'string'
    ? value.replace(/&(?:[a-zA-Z0-9]+|#\d+|#x[\da-fA-F]+);/g, decode) : value);
  // Validate shared page data before rendering. Panel-specific failures stay
  // inside the affected panel so the rest of the snapshot remains accessible.
  if (typeof data?.updated !== 'string' || !/^\d{4}-\d\d-\d\d \d\d:\d\d$/.test(data.updated)
    || !Array.isArray(data.results)) throw new Error('Invalid factory snapshot');
  return data;
}

// Fixed entries without a queue match may only have a description and time.
export const planState = (row: Pick<Plan, 'state'>) => row.state ?? 'planned';
export const isPastPlan = (row: Pick<Plan, 'state'>) => ['done', 'hold', 'dropped'].includes(planState(row));
export const isOpenItem = (row: Pick<BacklogItem, 'status'>) => ['next', 'idea'].includes(row.status);
export const resultWindow = 48 * 60 * 60 * 1000;

export function resultTime(row: ResultTime) {
  // Date-only and offset-free strings would otherwise assume UTC or the viewer's time zone.
  const stamp = row.ended_at || (row.auto && row.first_seen);
  return typeof stamp === 'string' && /^\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)$/.test(stamp)
    ? Date.parse(stamp) : NaN;
}

export function isRecent(row: ResultTime, now: number) {
  const age = now - resultTime(row);
  return age >= 0 && age < resultWindow;
}

// Index the evidence itself. JSON field names and emphasis markup are invisible to readers.
export function resultSearchText(row: Result) {
  const { verdict, notes, table } = row.detail ?? {};
  return [
    row.id, row.name, row.track, row.eval, row.fork, row.takeaway === 'pending' ? 'Analysis pending' : row.takeaway,
    row.link?.text, verdict, ...(Array.isArray(notes) ? notes : [notes]), ...(table?.head ?? []), ...(table?.rows.flat() ?? []),
  ].join(' ').replace(/<\/?strong>/gi, '').toLowerCase();
}

export function rankModels(models: RankedModel[], metric: Head, size: Size | '' = '') {
  const scored = models.flatMap(row => {
    const loss = row[metric];
    return loss != null && Number.isFinite(loss) ? [{ ...row, loss }] : [];
  });
  const baseline = scored.find(row => row.size === 'Big' && row.id === 'SM187' && row.curve != null);
  const best = new Map<Size, number>();
  for (const { size, loss } of scored) best.set(size, Math.min(loss, best.get(size) ?? Infinity));

  // Both pp gaps are on the Big two-head index. Compute before filters or truncation.
  const gap = (value: number, ref?: number) =>
    baseline && baseline.loss > 0 && ref != null ? 100 * (value - ref) / baseline.loss : null;
  const rows = scored.filter(row => !size || row.size === size)
    .sort((a, b) => a.loss - b.loss)
    .map(row => ({ ...row, vsSize: gap(row.loss, best.get(row.size)), vsBig: gap(row.loss, baseline?.loss) }));
  return { rows, baseline };
}
