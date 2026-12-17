import type { BacklogItem, FactoryTask } from './types';

export const statusNames = {
  ready: 'Ready', running: 'Running', queued: 'Queued', assigned: 'Assigned',
  blocked: 'Blocked', held: 'On hold', waiting: 'Waiting', failed: 'Failed',
  stale: 'Check owner', done: 'Done',
};

// Use the same classification for filters, cards and the decision indicator.
// Older snapshots can contain a future gate or a hold without an outside owner.
export function statusKey(n: FactoryTask): keyof typeof statusNames {
  if (n.blocked_by?.length || n.wait_for) return 'waiting';
  if (n.state === 'held') {
    if (n.user_action) return 'held';
    return n.owner && n.resume_when ? 'blocked' : 'waiting';
  }
  if (n.state === 'queued' && !n.ticket) return 'waiting';
  return n.state === 'claimed' ? 'assigned' : n.state;
}

export function status(n: FactoryTask) {
  if (n.wait_for === 'lane') return 'Waiting for ' + n.lane;
  return statusNames[statusKey(n)];
}

// Only an exact experiment ID or explicit ref establishes membership.
// A dependency shows lineage without making the task part of that trial.
export function origin(task: FactoryTask, nodes: FactoryTask[], backlog: BacklogItem[]) {
  const index = new Map(nodes.map(n => [n.id, n]));
  const experiment = (n: FactoryTask) => /^SM\d+$/.test(n.ref ?? n.id) ? (n.ref ?? n.id) : null;
  const name = (id: string) => {
    const title = backlog.find(n => n.id === id)?.item;
    const suffix = '(' + id + ')';
    if (title?.includes(suffix)) return title.slice(0, title.indexOf(suffix) + suffix.length);
    return (index.get(id)?.title ?? 'Experiment') + ' ' + suffix;
  };
  const own = experiment(task);
  if (own) return (own === task.id ? 'Numbered experiment' : 'Experiment step') + ' · ' + name(own);
  const seen = new Set(task.needs);
  for (const id of seen) {
    const parent = index.get(id);
    if (!parent) continue;
    const upstream = experiment(parent);
    if (upstream) return 'Follow-up · Downstream of ' + name(upstream);
    for (const p of parent.needs) seen.add(p);
  }
  return task.ref ? 'Backlog item' : 'Factory task';
}

export function jobReason(n: FactoryTask) {
  switch (statusKey(n)) {
    case 'held': return 'Needs your input · ' + n.user_action;
    case 'waiting':
      if (n.blocked_by?.length || n.wait_for === 'dependencies') return 'Waiting for prerequisites.';
      return n.reason || 'Waiting for review.';
    case 'queued': return 'Ticket submitted. Waiting in the GPU queue.';
    case 'ready': return 'Prerequisites met. Available for assignment.';
    case 'assigned': return 'Factory Log has taken this job.';
    default: return n.reason;
  }
}

// Filter completed prerequisites only in the drawing. The inspector always
// links to the original graph so earlier evidence stays reachable.
export function openJobs(nodes: FactoryTask[]) {
  return compact(nodes.filter(n => n.state !== 'done'));
}

export function compact(nodes: FactoryTask[]) {
  const depths = new Map<string, number>();
  return [...nodes].sort((a,b) => a.level - b.level).map(n => {
    const needs = n.needs.filter(id => depths.has(id));
    const level = 1 + Math.max(-1, ...needs.map(id => depths.get(id)!));
    depths.set(n.id, level);
    return { ...n, needs, level };
  });
}

const fmt = (options: Intl.DateTimeFormatOptions) =>
  new Intl.DateTimeFormat('en-GB', { timeZone: 'Europe/Brussels', ...options });
const date = fmt({day:'numeric', month:'short'});
const clock = fmt({hour:'2-digit', minute:'2-digit', hourCycle:'h23'});
const full = fmt({day:'numeric', month:'short', hour:'2-digit', minute:'2-digit', second:'2-digit', hourCycle:'h23'});

function valid(raw?: string) {
  return raw && /(?:Z|[+-]\d\d:\d\d)$/.test(raw) && Number.isFinite(Date.parse(raw)) ? new Date(raw) : null;
}

export function timing(node: Pick<FactoryTask, 'started_at'|'assigned_at'|'ended_at'|'queued_at'|'eta_at'|'members'|'state'>, now = Date.now()) {
  const started = valid(node.started_at);
  const assigned = valid(node.assigned_at);
  const first = started ?? assigned ?? valid(node.queued_at);
  const label = started ? 'Started' : assigned ? 'Assigned' : 'Queued';
  const firstStep = first && node.members && node.members.length > 1;
  const end = valid(node.ended_at);
  const estimate = valid(node.eta_at);
  const eta = estimate && +estimate > now && !end &&
    ['ready','queued','waiting','running','claimed'].includes(node.state) ? estimate : null;
  const values: string[] = [];
  if (first) values.push((firstStep ? 'First step ' + label.toLowerCase() : label) + ' ' + full.format(first));
  if (end) values.push('Ended ' + full.format(end));
  if (eta) values.push('ETA ' + full.format(eta));
  let compact = '';
  if (first && end && date.format(first) === date.format(end)) {
    compact = date.format(first) + ' · ' + clock.format(first) + '–' + clock.format(end);
  } else if (end) {
    compact = 'Ended ' + date.format(end) + ' · ' + clock.format(end);
  } else if (eta) {
    compact = 'ETA ' + date.format(eta) + ' · ' + clock.format(eta);
  } else if (first) {
    compact = (firstStep ? 'First step' : label) + ' ' + date.format(first) + ' · ' + clock.format(first);
  }
  if (!end && !eta && ['ready','queued','waiting','running','claimed'].includes(node.state)) values.push('No ETA yet');
  if (node.state === 'done' && !values.length) values.push('Times unavailable');
  return { compact, detail: values.join(' · ') };
}
