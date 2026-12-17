import type { FactoryTask, Plan, Result, TaskGraph } from './types';
import { historyEntries, historicalGraph, type Entry } from './historyEntries';
import { historicalMilestones, initiatives, registeredHistory, registeredInitiative } from './graphMapping';
import { status as taskStatus } from './jobView';

export type Granularity = 'milestones' | 'tasks';
export type Period = 'open' | '24h' | '7d' | '30d' | 'all';
export type GraphFilters = {view: Granularity; period: Period; goal: string; size: string; status: string; query: string};
export const defaultFilters: GraphFilters = {view:'milestones', period:'7d', goal:'all', size:'all', status:'all', query:''};
export type GraphNode = {
  id: string; title: string; kind: 'milestone' | 'task' | 'unassigned';
  initiative?: string; milestone?: string; goal: string; sizes: string[];
  state: string; task?: FactoryTask; rows: Entry[]; members: string[];
  needs: string[]; sources: Record<string,string>; level: number; effective: number;
};
export type GraphModel = { tasks: GraphNode[]; milestones: GraphNode[]; assigned: number; unassigned: number;
  mappingReviews: {kind:string; id:string; detail:string}[] };

function category(rows: Entry[]) {
  const track = rows.find(row => row.result?.track || row.plan?.track);
  const name = track?.result?.track ?? track?.plan?.track ?? '';
  return ({accuracy:'Accuracy', speed:'Training speed', size:'Size reduction', delivery:'Delivery',
    'data readiness':'Data quality', 'data export':'Data export'} as Record<string,string>)[name] ?? 'Research';
}
function sizesFrom(rows: Entry[], goal: string) {
  const text = rows.map(r => [r.title,r.result?.track,r.plan?.track].join(' ')).join(' ');
  const sizes = [...new Set(text.match(/\b(?:Big|Medium|Small|Tiny)\b/gi)?.map(s => s[0].toUpperCase()+s.slice(1).toLowerCase()) ?? [])];
  return sizes.length ? sizes : goal.startsWith('Data') ? ['Dataset'] : [];
}
function empty(id: string, title: string, kind: GraphNode['kind']): GraphNode {
  return {id,title,kind,goal:'Research',sizes:[],state:'done',rows:[],members:[],needs:[],sources:{},level:0,effective:9999};
}

// Current registrations and explicitly documented history share one index.
// IDs only merge exact records. No relationship is inferred from names or dates.
export function buildGraph(graph: TaskGraph, results: Result[], plans: Plan[]): GraphModel {
  const history = historicalGraph(historyEntries(results,plans,[]),[],{query:'',month:'',source:'all'}).nodes;
  const jobs = new Map<string,GraphNode>();
  for (const task of graph.nodes) {
    jobs.set(task.id,{...empty(task.id,task.title,'task'), task, state:task.state,
      milestone:task.milestone, needs:[...task.needs],
      sources:Object.fromEntries(task.needs.map(id => [id,'Registered prerequisite'])), effective:task.effective});
  }
  for (const row of history) {
    const task = jobs.get(row.id) ?? empty(row.id,row.title,'task');
    task.rows = row.rows;
    if (!jobs.has(row.id)) jobs.set(row.id,task);
    for (const [id,reason] of Object.entries(row.sources)) task.sources[id] ??= reason;
    task.needs = Object.keys(task.sources);
  }
  const milestones = new Map<string,GraphNode>();
  const mappingReviews: GraphModel['mappingReviews'] = [];
  for (const task of graph.milestones ?? []) {
    milestones.set(task.id,{...empty(task.id,task.title,'milestone'),task, state:task.state,
      initiative:registeredInitiative[task.id],goal:task.goal ?? 'Research',
      sizes:task.sizes ? (task.sizes.length ? task.sizes : ['Dataset']) : [], members:[...(task.members ?? [])],
      needs:[...task.needs],sources:Object.fromEntries(task.needs.map(id => [id,'Registered prerequisite'])),
      effective:task.effective});
  }
  for (const spec of historicalMilestones) if (!milestones.has(spec.id) && spec.members.some(id => jobs.has(id))) {
    milestones.set(spec.id,{...empty(spec.id,spec.title,'milestone'), initiative:spec.initiative,
      goal:spec.goal,sizes:spec.sizes, members:[],effective:2000});
  }
  const assignments = new Map<string,string>();
  for (const milestone of milestones.values()) for (const id of milestone.members) assignments.set(id,milestone.id);
  const additions = [ ...historicalMilestones.map(m => [m.id,m.members] as const), ...Object.entries(registeredHistory) ];
  for (const [milestone,ids] of additions) if (milestones.has(milestone)) for (const id of ids) {
    if (!jobs.has(id)) continue;
    if (assignments.has(id) && assignments.get(id) !== milestone) {
      mappingReviews.push({kind:'conflicting-history-assignment',id,
        detail:`Historical mapping names ${milestone}, but ${assignments.get(id)} already owns this task.`});
      continue;
    }
    assignments.set(id,milestone);
  }
  for (const task of jobs.values()) {
    const owner = assignments.get(task.id);
    if (owner) {
      task.milestone = owner;
      const m = milestones.get(owner)!;
      if (!m.members.includes(task.id)) m.members.push(task.id);
      task.initiative = m.initiative; task.goal = m.goal; task.sizes = m.sizes;
      m.rows.push(...task.rows);
    } else {
      task.goal = category(task.rows);
      task.sizes = sizesFrom(task.rows,task.goal);
    }
  }
  // Lift only real task/record edges to their named milestones.
  for (const task of jobs.values()) for (const [parent,reason] of Object.entries(task.sources)) {
    const source = assignments.get(parent), target = assignments.get(task.id);
    if (source && target && source !== target) milestones.get(target)!.sources[source] ??= reason;
  }
  for (const m of milestones.values()) m.needs = Object.keys(m.sources).filter(id => milestones.has(id));
  // Grouping real task edges can create a cycle between milestones even though
  // individual task edges are acyclic. Preserve those edges and flag the
  // grouping for review; do not make up a chronological order to erase them.
  const visiting = new Set<string>(), visited = new Set<string>();
  function checkCycle(id: string) {
    if (visiting.has(id)) {
      mappingReviews.push({kind:'cyclic-milestone-links',id,detail:'Documented task links form a cycle between these grouped milestones; review the grouping.'});
      return;
    }
    if (visited.has(id)) return;
    visiting.add(id);
    for (const parent of milestones.get(id)?.needs ?? []) checkCycle(parent);
    visiting.delete(id); visited.add(id);
  }
  for (const id of milestones.keys()) checkCycle(id);
  const recorded = [...jobs.values()].filter(n => n.rows.some(r => r.result));
  return {tasks:[...jobs.values()],milestones:[...milestones.values()],
    assigned:recorded.filter(n => n.milestone).reduce((sum,n) => sum+n.rows.filter(r => r.result).length,0),
    unassigned:recorded.filter(n => !n.milestone).reduce((sum,n) => sum+n.rows.filter(r => r.result).length,0),mappingReviews};
}

const brusselsDate = new Intl.DateTimeFormat('sv-SE', {
  timeZone: 'Europe/Brussels', year:'numeric', month:'2-digit', day:'2-digit',
});

export function timeMatches(node: GraphNode, period: Period, now: number) {
  if (node.state !== 'done') return true;
  if (period === 'open') return false;
  if (period === 'all') return true;
  const cutoff = now - ({'24h':24,'7d':168,'30d':720} as Record<string,number>)[period] * 3600000;
  const inWindow = (t: number) => t >= cutoff && t <= now;
  if (node.task?.ended_at && inWindow(Date.parse(node.task.ended_at))) return true;
  // A date-only record represents an unknown instant within that Brussels day.
  return node.rows.some(r => Number.isFinite(r.stamp) ? inWindow(r.stamp) :
    !!r.day && r.day >= brusselsDate.format(cutoff) && r.day <= brusselsDate.format(now));
}
function matches(node: GraphNode, filter: GraphFilters, now: number, extra: GraphNode[] = []) {
  if (!timeMatches(node,filter.period,now)) return false;
  if (filter.goal !== 'all' && node.goal !== filter.goal) return false;
  if (filter.size !== 'all' && !node.sizes.includes(filter.size)) return false;
  if (filter.status === 'open' && node.state === 'done' || filter.status === 'done' && node.state !== 'done') return false;
  if (filter.status === 'active' && !['running','claimed','queued'].includes(node.state)) return false;
  const state = node.task ? taskStatus(node.task) : 'Reported';
  if (filter.status === 'ready' && state !== 'Ready') return false;
  if (filter.status === 'running' && state !== 'Running') return false;
  if (filter.status === 'queued' && state !== 'Queued') return false;
  if (filter.status === 'assigned' && state !== 'Assigned') return false;
  if (filter.status === 'blocked' && !['Blocked','Blocked upstream'].includes(state)) return false;
  if (filter.status === 'held' && state !== 'On hold') return false;
  if (filter.status === 'waiting' && !['Needs prior jobs','Waiting for CPU','Waiting for GPU'].includes(state)) return false;
  const query = filter.query.trim().toLowerCase();
  if (!query) return true;
  const text = [node, ...extra].flatMap(n => [
    n.id, n.title, n.goal, initiatives[n.initiative ?? ''], ...n.sizes, n.task?.action, n.task?.ref,
    ...(n.task?.models ?? []), ...n.rows.map(r => r.text),
  ]).join(' ').toLowerCase();
  return query.split(/\s+/).every(term => text.includes(term));
}

// Recalculate levels and retain only edges with both endpoints in the view.
export function arrange(nodes: GraphNode[]) {
  const visible = new Set(nodes.map(n => n.id));
  const index = new Map(nodes.map(n => [n.id,{...n,needs:n.needs.filter(id => visible.has(id))}]));
  const visited = new Set<string>(), visiting = new Set<string>(), ordered: GraphNode[] = [];
  const visit = (n: GraphNode) => {
    if (visited.has(n.id)) return;
    // A group-level cycle can arise from real cross-group task dependencies.
    // Keep every edge and place the back-edge using the current level.
    if (visiting.has(n.id)) return;
    visiting.add(n.id);
    for (const id of n.needs) visit(index.get(id)!);
    n.level = 1 + Math.max(-1,...n.needs.map(id => index.get(id)!.level));
    visiting.delete(n.id); visited.add(n.id); ordered.push(n);
  };
  for (const node of index.values()) visit(node);
  return ordered;
}

export function projectGraph(model: GraphModel, filter: GraphFilters, now: number, focus = '', branch = '') {
  const byId = new Map(model.tasks.map(n => [n.id,n]));
  const taskCandidates = model.tasks.filter(n => {
    const parent = model.milestones.find(m => m.id === n.milestone);
    return matches(n,filter,now,parent ? [parent] : []);
  });
  const unmatched = taskCandidates.filter(n => !n.milestone);
  let candidates = filter.view === 'tasks' ? taskCandidates.filter(n => !focus ||
    (focus === '__unassigned' ? !n.milestone : n.milestone === focus)) :
    model.milestones.filter(m => matches(m,filter,now,m.members.map(id=>byId.get(id)).filter((n): n is GraphNode => !!n)));
  if (filter.view === 'milestones' && unmatched.length && !focus) {
    candidates = [...candidates,{...empty('__unassigned','Unassigned historical work','unassigned'),
      members:unmatched.map(n=>n.id), state:'done',effective:99999}];
  }
  if (branch) {
    // Branch browsing intentionally includes all dates and restores the previous
    // filters on Back. It never adds an inferred edge.
    const full = filter.view === 'tasks' ? model.tasks : model.milestones;
    const neighbors = new Map(full.map(n => [n.id,new Set(n.needs)]));
    for (const n of full) for (const p of n.needs) neighbors.get(p)?.add(n.id);
    const seen = new Set([branch]);
    for (const id of seen) for (const p of neighbors.get(id) ?? []) seen.add(p);
    candidates = full.filter(n => seen.has(n.id));
  }
  return arrange(candidates);
}
