import { resultSearchText, resultTime } from './data';
import type { FactoryTask, Plan, Result } from './types';

export type Entry = { id?: string; title: string; text: string; stamp: number; day: string;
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

// Anonymous archive rows have no source ID. A canonical content fingerprint
// keeps their graph identity stable when newer rows are inserted or filtered.
// Identical anonymous records receive a deterministic occurrence suffix.
function canonical(value: unknown): string {
  if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
  if (value && typeof value === 'object') {
    const row = value as Record<string,unknown>;
    return '{' + Object.keys(row).sort().map(key=>JSON.stringify(key)+':'+canonical(row[key])).join(',') + '}';
  }
  return JSON.stringify(value) ?? 'null';
}
function fingerprint(entry: Entry) {
  const text = canonical(entry.result ? ['result',entry.result] : entry.plan ? ['plan',entry.plan] : ['milestone',entry.milestone]);
  let hash = 0xcbf29ce484222325n;
  for (let i=0;i<text.length;i++) hash=BigInt.asUintN(64,(hash ^ BigInt(text.charCodeAt(i))) * 0x100000001b3n);
  return hash.toString(16).padStart(16,'0');
}

export function historyGroups(entries: Entry[], filter: HistoryFilter) {
  const groups = new Map<string, Entry[]>();
  const anonymous = new Map<string,number>();
  const query = filter.query.toLowerCase().trim();
  const terms = query.split(/\s+/);
  // Group by exact original ID only. Similar names and adjacent dates do not
  // establish dependencies. Unnumbered reports stay separate.
  entries.forEach(entry => {
    let key = entry.id;
    if (!key) {
      const digest = fingerprint(entry);
      const occurrence = anonymous.get(digest) ?? 0;
      anonymous.set(digest,occurrence+1);
      key = '@record-' + digest + '-' + occurrence;
    }
    if (filter.source === 'results' && !entry.result || filter.source === 'jobs' && !entry.plan) return;
    if (filter.month && !entry.day.startsWith(filter.month)) return;
    if (!terms.every(t => entry.text.includes(t))) return;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(entry);
  });
  const ordered = [...groups];
  if (query) ordered.sort(([a],[b]) => Number(b.toLowerCase() === query) - Number(a.toLowerCase() === query));
  return ordered;
}

// Each target's published protocol or result identifies the prior model,
// recipe or saved output it used. These are provenance links only. They
// must never enter the scheduler or be inferred from dates or ID prefixes.
const evidence: Record<string, Record<string,string>> = {
  SM57: { SM63: 'The first Instant-only run started at release epoch 25.' },
  SM98: { SM96: 'Continued the show-time model from epoch 31.' },
  SM110: { SM98: 'Used epoch 35 of Small Instant-Only.', SM99: 'Used the Big teacher targets.' },
  SM113: { SM110: 'Repeated the teacher recipe over two passes.' },
  SM185: { SM113: 'Repeated the Small Instant-Only recipe.', SM118: 'Repeated the two-head recipe.' },
  SM197: { SM185: 'Continued the Small session models.', SM183: 'Continued the Tiny session models.' },
  SM205: { SM185: 'Repeated the Small session recipe without a teacher.' },
  SM204: { SM183: 'Used the Tiny session recipe for both teaching arms.' },
  SM209: { SM207: 'Extended the distilled two-head Tiny model from arm T.' },
  SM217: { SM204: 'Used the Tiny Instant-Only starting model.', SM209: 'Used the two-head training recipe.' },
  SM222: { SM217: 'Used the reference Tiny pair for the mixed-weight comparison.' },
  SM223: { SM222: 'Repeated the mixed-weight protocol with a second seed.' },
  SM225: { SM223: 'Scored the confirmed Instant-Only checkpoint with six-bit factors.' },
  SM226: { SM223: 'Compared the filtered pair with the earlier mixed-weight pair.' },
  SM227: { SM225: 'Investigated the six-bit parity failure on synthetic inputs.' },
  SM228: { SM226: 'Matched 25 saved training updates against the filtered Tiny run.' },
  'STEP-GAPS': { SM226: 'Compared recorded update start times and durations.' },
  'STEP-PHASES': { SM226: 'Reused the first mixed-weight pass for timing preparation.' },
  SM229: { SM205: 'Held Small Instant-Only fixed while varying query gaps.' },
  'SM229-TIME': { SM229: 'Audited the recorded times in the same three histories.' },
  SM230: { SM113: 'Used prior Small as the scheduling baseline.', SM205: 'Used current Small for live prediction.' },
  SM231: { SM113: 'Replayed prior Small at six bits.', SM205: 'Replayed current Small at six bits.' },
  'SM232-TIME': { SM226: 'Compared saved Tiny update timings against Causal Small.' },
  ISSUE40: { SM231: 'Used saved scores from the matched six-bit replay.' },
  'T24-SNAPSHOT': { 'T24-FRAME': 'Measured full snapshots with the compact headers.', 'T24-PACK': 'Also measured the lossless factor encoding.' },
};

export type HistoryNode = {
  id: string; title: string; needs: string[]; level: number; effective: number;
  rows: Entry[]; milestone?: FactoryTask; sources: Record<string,string>;
};

// Merge only exact IDs. An open milestone with earlier evidence keeps its
// live status. Date/source filters constrain the records before grouping.
export function historicalGraph(entries: Entry[], milestones: FactoryTask[], filter: HistoryFilter) {
  const grouped = new Map(historyGroups(entries,filter));
  const includePlan = !filter.month && filter.source === 'all';
  if (includePlan) for (const m of milestones) {
    const text = [m.id,m.title,m.action,m.goal,...(m.models ?? [])].join(' ').toLowerCase();
    if (!grouped.has(m.id) && filter.query.trim().toLowerCase().split(/\s+/).every(t => text.includes(t))) {
      grouped.set(m.id,[]);
    }
  }
  const nodes = new Map<string,HistoryNode>();
  for (const [id,rows] of grouped) {
    const milestone = includePlan ? milestones.find(m => m.id === id) : rows.find(r => r.milestone)?.milestone;
    const label = rows.find(r => r.result)?.title ?? rows[0]?.title ?? id;
    const title = (milestone?.title ?? label).replace(' (' + id + ')','');
    nodes.set(id,{ id, title, rows, milestone, needs:[], level:0, effective:nodes.size, sources:{} });
  }
  // Retain a plan edge only between its real milestones, never between
  // two older reports whose IDs happen to be reused in an open plan.
  for (const n of nodes.values()) {
    for (const key of n.milestone?.needs ?? []) {
      const source = nodes.get(key);
      if (source?.milestone) n.sources[key] = 'Registered prerequisite';
    }
    if (n.rows.some(r => r.result || r.milestone)) {
      for (const [key,reason] of Object.entries(evidence[n.id] ?? {})) {
        if (nodes.get(key)?.rows.some(r => r.result)) n.sources[key] = reason;
      }
    }
    n.needs = Object.keys(n.sources);
  }
  const visiting = new Set<string>();
  const ordered = new Set<HistoryNode>();
  function visit(n: HistoryNode) {
    if (ordered.has(n)) return;
    if (visiting.has(n.id)) throw new Error('Cycle in historical links at ' + n.id);
    visiting.add(n.id);
    for (const key of n.needs) {
      const parent = nodes.get(key)!;
      visit(parent);
      n.level = Math.max(n.level, parent.level + 1);
    }
    visiting.delete(n.id);
    ordered.add(n);
  }
  for (const node of nodes.values()) visit(node);
  return { nodes:[...ordered], first:nodes.values().next().value };
}
