// The Python publisher owns the on-disk schema. The site reads aggregate snapshots only.
export type Head = 'curve' | 'instant';
export type Size = 'Big' | 'Small' | 'Tiny';
export interface Model {
  id: string;
  name: string;
  curve: number | null;
  instant: number;
}
export interface RankedModel extends Model {
  date: string;
  size: Size;
}
export interface Comparison {
  change: number;
  ci: [number, number];
}
export interface Pair {
  size: Size;
  format: string;
  default: [string, string];
  optional: [string, string];
  curve: Comparison & { optional: number; default: number };
  instant: Comparison & { optional: number; default: number };
}
export interface Leaders {
  fork: string;
  users: number;
  pool: number;
  reviews: number;
  ranking: RankedModel[];
  tinyWeights: [number, number];
  smallVsBig: Comparison;
  rows: Pair[];
}
export interface Roadmap {
  weekly: string;
  monthly: string;
  reviewed: string;
  goals: { key: string; name: string; target: number; metric: string; milestone: string }[];
  windows: { label: string; start: string; end: string; seconds: Record<string, number> }[];
}
interface Entry {
  id?: string;
  track?: string;
  kind?: string;
}
interface Job extends Entry {
  what: string;
}
interface Ticket extends Job {
  ticket: string;
}
export interface Running extends Job {
  // The publisher also includes manually tracked CPU work outside the queue.
  manual?: boolean;
  ticket?: string;
  started: string;
  eta?: string;
  job?: string;
  decides?: string;
  why?: string;
  linked?: boolean;
  progress?: number | null;
  rev_s?: number;
}
export interface Plan extends Entry {
  state?: 'running' | 'waiting' | 'partial' | 'planned' | 'hold' | 'dropped' | 'done';
  what: string;
  when?: string;
  decides?: string;
  minutes?: number;
  started_at?: string;
  ended_at?: string;
  ends_at?: string;
  exit?: number;
}
export interface BacklogItem extends Entry {
  status: string;
  item: string;
  why: string;
}
export interface ResultTime {
  ended_at?: string;
  auto?: boolean;
  first_seen?: string;
}
export interface Result extends Entry, ResultTime {
  name: string;
  kind: string;
  date: string;
  started_at?: string;
  gpu_minutes?: number;
  tickets?: number;
  inputs?: string;
  eval: string;
  fork?: string;
  curve?: number | null;
  instant?: number | null;
  curve_pct?: number;
  instant_pct?: number;
  takeaway?: string;
  link?: { href: string; text: string };
  detail?: {
    verdict: string;
    table?: { head: string[]; rows: string[][] };
    notes?: string | string[];
  };
}
export interface Benchmark {
  variant: string;
  note?: string;
  ref?: boolean;
  leak?: boolean;
  curve: number | null;
  instant: number | null;
  curve_pct?: number;
  instant_pct?: number;
  quant?: string;
  eval?: string;
  date?: string;
  ships?: string;
  ships_pending?: boolean;
  ships_href?: string;
}
export interface Headline {
  k: string;
  v: string;
  s?: string;
  track?: string;
  big?: boolean;
  compare?: Benchmark[];
  link?: { href: string; text: string };
}
export interface EpochChart {
  id: string;
  title: string;
  points: [number, number, number][];
  ref?: { label: string; curve: number; instant: number };
  marks?: { label: string; epoch: number; curve: number; instant: number }[];
  epochs?: number;
  note?: string;
}
export interface Variant extends Model {
  size: Size;
  variant: string;
  params: number;
  mem_b: number;
  use: string;
  state: string;
  eta?: string;
}
export type Interval = [number, number, number];
export interface GenerationRow {
  size: Size;
  variant: string;
  prev: Model;
  cur: (Model & { go?: string }) | null;
  why?: string;
  time_prev: string;
  time_cur: string;
  d_curve?: Interval;
  d_instant?: Interval;
  bw_curve?: string;
  bw_instant?: string;
}
export interface Family {
  eval: string;
  note: string;
  rows: Variant[];
  gen?: { title: string; prev: string; cur: string; eval: string; note: string; rows: GenerationRow[] };
}
export type TaskState = 'done' | 'held' | 'running' | 'queued' | 'claimed' | 'waiting' | 'ready' | 'failed' | 'stale';
export interface FactoryTask {
  id: string;
  milestone?: string;
  members?: string[];
  deliverables?: string[];
  goal?: string;
  sizes?: ('Big' | 'Medium' | 'Small' | 'Tiny')[];
  completed?: number;
  focus?: string;
  models?: string[];
  outcome?: string;
  ref?: string | null;
  wait_for?: 'dependencies' | 'lane' | 'pause' | 'window' | 'review';
  blocked_by?: string[];
  prepares?: string;
  automatic?: boolean;
  owner?: string;
  resume_when?: string;
  user_action?: string;
  queued_at?: string;
  assigned_at?: string;
  started_at?: string;
  ended_at?: string;
  eta_at?: string;
  title: string;
  lane: 'CPU' | 'GPU';
  needs: string[];
  priority: number;
  effective: number;
  level: number;
  minutes?: number;
  state: TaskState;
  reason: string;
  ticket: string | null;
  action: string;
}
export interface TaskGraph {
  version: 1;
  reserve?: {
    gpu_minutes: number;
    target_minutes: number;
    shortfall_minutes: number;
    refill_minutes: number;
    gpu_jobs: string[];
    cpu_milestones: number;
    cpu_target: number;
    needs_refill: boolean;
    watchdog: 'active' | 'off' | 'paused' | 'overdue';
  };
  paused: boolean;
  nodes: FactoryTask[];
  milestones?: FactoryTask[];
  ready: string[];
  alerts: string[];
  reviews?: { kind: string; id: string; detail: string }[];
}
export interface MitModel {
  size: Size;
  id: string;
  state: 'done' | 'training' | 'waiting';
  epochs: number;
  planned: number;
  note?: string;
  cooldown: number;
  cooldown_from: number | null;
  instant: [number, number];
  start: string | null;
  end: string | null;
  eta: string | null;
  hours: number;
  live: { label: string; pct: number; rev_s: number; eta: string } | null;
}
export interface MitScore {
  size: Size;
  head: Head;
  group?: 'test' | 'public';
  epoch?: number;
  users: number;
  mit: number;
  anki: number | null;
  change: number | null;
  ci: [number, number] | null;
}
export interface MitBlock {
  models: MitModel[];
  accuracy: MitScore[];
  interim: MitScore[];
  epochs: ({ epoch: number } & Partial<Record<Size, [number, number]>>)[];
}
export interface Snapshot {
  mit?: MitBlock;
  graph?: TaskGraph;
  updated: string;
  generated_at: string;
  leaders?: Leaders;
  roadmap?: Roadmap;
  now: Running[];
  waiting: (Ticket & { flags?: string })[];
  recent: (Ticket & { date: string; ended: string; ran?: string; outcome?: string; exit?: number })[];
  charts: EpochChart[];
  headline: Headline[];
  family?: Family;
  gpu_break?: { start: string; end: string; label?: string; until: string };
  plan: Plan[];
  backlog: BacklogItem[];
  results: Result[];
}
