import type { BacklogItem, Head, Plan, RankedModel, ResultTime, Size } from './types';

export const isPastPlan = (row: Pick<Plan, 'state'>) => ['done', 'hold', 'dropped'].includes(row.state);
export const isOpenItem = (row: Pick<BacklogItem, 'status'>) => ['next', 'idea'].includes(row.status);
export const resultWindow = 48 * 60 * 60 * 1000;

export function resultTime(row: ResultTime) {
  // Date-only legacy rows lack a reliable year and completion time.
  const stamp = row.ended_at || (row.auto && row.first_seen);
  return stamp ? Date.parse(stamp) : NaN;
}

export function isRecent(row: ResultTime, now: number) {
  const age = now - resultTime(row);
  return age >= 0 && age < resultWindow;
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
