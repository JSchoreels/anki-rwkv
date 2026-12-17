import { resultSearchText, resultTime } from './data';
import type { FactoryTask, Plan, Result } from './types';

type Entry = { id?: string; title: string; text: string; stamp: number; day: string;
  result?: Result; plan?: Plan; milestone?: FactoryTask };
export type HistoryFilter = { query: string; month: string; source: 'all' | 'results' | 'jobs' };

const brusselsDay = new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Europe/Brussels', year: 'numeric', month: '2-digit', day: '2-digit',
});

function when(row: {ended_at?: string; date?: string}) {
  const stamp = resultTime(row);
  // The original October 2026 archive recorded only month and day.
  const date = row.date ?? '';
  const fallback = /^10-1[5-9]$/.test(date) ? '2026-' + date : date;
  const day = Number.isFinite(stamp) ? brusselsDay.format(stamp)
    : /^\d{4}-\d{2}-\d{2}$/.test(fallback) && Number.isFinite(Date.parse(fallback)) ? fallback : '';
  return { stamp, day };
}

export function historyEntries(results: Result[], plans: Plan[], milestones: FactoryTask[]) {
  const entries: Entry[] = [];
  for (const result of results) {
    entries.push({ ...when(result), id: result.id, title: result.name.split(': ')[0],
      text: resultSearchText(result), result });
  }
  for (const plan of plans) {
    if (plan.state !== 'done') continue;
    entries.push({ ...when(plan), id: plan.id, title: plan.what,
      text: [plan.id,plan.what,plan.decides,plan.track].join(' ').toLowerCase(), plan });
  }
  for (const milestone of milestones) {
    if (milestone.state !== 'done') continue;
    entries.push({ ...when(milestone), id: milestone.id, title: milestone.title,
      text: [milestone.id,milestone.title,milestone.action,milestone.outcome,...(milestone.models ?? [])].join(' ').toLowerCase(),
      milestone });
  }
  return entries.sort((a,b) => b.day.localeCompare(a.day) ||
    (Number.isFinite(b.stamp) ? b.stamp : 0) - (Number.isFinite(a.stamp) ? a.stamp : 0));
}

export function historyGroups(entries: Entry[], filter: HistoryFilter) {
  const groups = new Map<string, Entry[]>();
  const query = filter.query.toLowerCase().trim();
  const terms = query.split(/\s+/);
  // Group by exact original ID only. Similar names and adjacent dates do not
  // establish dependencies. Unnumbered reports stay separate.
  entries.forEach((entry, i) => {
    if (filter.source === 'results' && !entry.result || filter.source === 'jobs' && !entry.plan) return;
    if (filter.month && !entry.day.startsWith(filter.month)) return;
    if (!terms.every(t => entry.text.includes(t))) return;
    const key = entry.id || '#' + i;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(entry);
  });
  const ordered = [...groups];
  if (query) ordered.sort(([a],[b]) => Number(b.toLowerCase() === query) - Number(a.toLowerCase() === query));
  return ordered;
}
