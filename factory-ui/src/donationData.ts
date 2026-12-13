import { fmt, readText } from './resource';

export type Sample = { t: string; donors: number; reviews: number };
export type Bin = { lo: number; hi: number | null; donors: number };
export type Goal = {
  id: string; name: string; unlocks: string; users_target: number; reviews_target: number;
  users_pct: number; reviews_pct: number; progress_pct: number;
  train_users?: number; test_users?: number; provisional?: boolean; accuracy_estimate_pct?: number;
};
export type Stats = {
  inventory_run: string; generated: string;
  dataset: { users: number; reviews: number };
  goals: { pct_of_dataset_reviews: number; pct_of_dataset_users: number; current_average_reviews_per_donor: number; goals: Goal[] };
  dataset_goals?: { status: string; donors?: number; reviews?: number; consents_as_of: string; goals: Goal[] };
  dataset_history?: Sample[];
  donations: {
    donors_with_reviews: number; reviews_unique: number; reviews_raw_sum: number; reviews_after_review_dedup?: number;
    collections: number; donors_estimated: number; collections_without_review_history: number;
    first_review: string; last_review: string; donors_10k_plus_reviews?: number;
    donors_by_reviews_hist?: { bins_per_decade: number; bins: Bin[]; median_reviews?: number };
    donors_by_source?: Record<string, number>; reviews_by_source?: Record<string, number>;
  };
};

export async function readCampaign(signal: AbortSignal) {
  const [stats, history] = await Promise.all([
    readText('donations.json', signal).then(text => JSON.parse(text) as Stats),
    readText('donations-history.json', signal).then(text => JSON.parse(text)).catch(() => []),
  ]);
  if (!stats?.donations || !stats.dataset || !Array.isArray(stats.goals?.goals)) throw new Error('Invalid totals');
  return { stats, history: Array.isArray(history) ? history as Sample[] : [] };
}

export const pct = (x:number) => (x >= 10 ? x.toFixed(1) : x >= 1 ? x.toFixed(2) : x.toFixed(3).replace(/0$/, '')) + '%';
export const mill = (n:number) => (n >= 1e9 ? (n / 1e9).toFixed(2) + ' billion' : n >= 1e6 ? (n / 1e6).toFixed(n >= 1e8 ? 1 : 2) + ' million' : n >= 1e3 ? Math.round(n / 1e3).toLocaleString('en-US') + 'k' : fmt(n));
export const day = (s:string) => new Date(s + 'T00:00:00Z').toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' });

// MIT training dataset milestones: coarse figures only (donors floored to a multiple of 5, reviews to 2 significant
// figures), published by scripts/publish_donations_page.py from the releasable uploads
export const sig2 = (n:number) => {  // a figure published with 2 significant figures, shown without false precision
  const [d, u] = n >= 1e9 ? [1e9, ' billion'] : n >= 1e6 ? [1e6, ' million'] : n >= 1e3 ? [1e3, 'k'] : [1, ''];
  return Number((n / d).toPrecision(2)).toLocaleString('en-US') + u;
};

export const REL = Date.parse('2026-11-30T03:00:00Z'), DAY = 86400000, AHEAD = 14 * DAY, MAX_AHEAD = 90 * DAY;
export const plusMonths = (t:number, m:number) => { const d = new Date(t); d.setMonth(d.getMonth() + m); return d.getTime(); };
function fitBasis(xs:number[], ys:number[], g:(x:number)=>number) {
  const n = xs.length, gs = xs.map(g);
  const mg = gs.reduce((a, b) => a + b, 0) / n, my = ys.reduce((a, b) => a + b, 0) / n;
  let sgg = 0, sgy = 0;
  gs.forEach((v, i) => { sgg += (v - mg) ** 2; sgy += (v - mg) * (ys[i] - my); });
  if (sgg <= 0) return null;
  const b = sgy / sgg, a = my - b * mg;
  const sse = gs.reduce((s2, v, i) => s2 + (a + b * v - ys[i]) ** 2, 0);
  return b > 0 ? { a, b, sse } : null;
}
export function fitProjection(h:Sample[]) {
  const pts = h.map((p) => [(Date.parse(p.t) - REL) / DAY, p.reviews]).filter(([x]) => x >= 0);
  if (pts.length < 12) return null;
  const xs = pts.map((q) => q[0]), ys = pts.map((q) => q[1]);
  const best = (mk:(tau:number)=>(x:number)=>number) => {
    let top = null;
    for (let k = 0; k <= 240; k++) {
      const tau = 0.05 * 4000 ** (k / 240), f = fitBasis(xs, ys, mk(tau));
      if (f && (!top || f.sse < top.sse)) top = { ...f, tau };
    }
    return top;
  };
  const lg = best((tau) => (x) => Math.log1p(x / tau)), lv = best((tau) => (x) => 1 - Math.exp(-x / tau));
  if (!lg || !lv) return null;
  // anchor both curves on the latest point, so the dotted lines extend the real line without a jump
  const tl = Date.parse(h[h.length - 1].t), yl = h[h.length - 1].reviews;
  const fl = (t:number) => lg.a + lg.b * Math.log1p(Math.max(0, t - REL) / DAY / lg.tau);
  const fv = (t:number) => lv.a + lv.b * (1 - Math.exp(-Math.max(0, t - REL) / DAY / lv.tau));
  const ol = yl - fl(tl), ov = yl - fv(tl);
  // the levelling-off curve's plateau, and when it is within 1% of it (at least 14 days ahead, at most 90)
  const cap = lv.a + lv.b + ov;
  const near = REL + Math.max(0, lv.tau * Math.log(lv.b / (0.01 * cap))) * DAY;
  const end = Math.min(tl + MAX_AHEAD, Math.max(tl + AHEAD, near));
  return { from: tl, end, near, cap, log: { f: (t:number) => fl(t) + ol }, lev: { f: (t:number) => fv(t) + ov } };
}
// Backtest: both curves fitted only to the points up to 2 days before the latest one, then compared with the latest total
export function checkProjection(h:Sample[]) {
  if (!h.length || !h.at(-1)?.reviews) return null;
  const tl = Date.parse(h[h.length - 1].t), yl = h[h.length - 1].reviews;
  const old = h.filter((p) => Date.parse(p.t) <= tl - 2 * DAY), p = fitProjection(old);
  if (!p) return null;
  return { log: (p.log.f(tl) - yl) / yl, lev: (p.lev.f(tl) - yl) / yl };
}

export function pace(stats: Stats, first?: Sample) {
  if (!first) return;
  const time = Date.parse(stats.inventory_run || stats.generated);
  const days = (time - Date.parse(first.t)) / DAY;
  if (!(days > 0.5)) return;
  const { donors_with_reviews, reviews_unique, reviews_by_source: sources } = stats.donations;
  const donors = Math.max(0, donors_with_reviews - first.donors) / days;
  const reviews = Math.max(0, reviews_unique - first.reviews) / days;
  const bulk = (sources?.LMSherlock || 0) + (sources?.Expertium || 0);
  const remaining = (need: number, rate: number) => need <= 0 ? 0 : rate ? need / rate : Infinity;
  function estimate(goal: Goal) {
    const users = remaining(goal.users_target - donors_with_reviews, donors);
    const logs = remaining(goal.reviews_target - reviews_unique, reviews);
    const total = Math.max(users, logs);
    const date = new Date(time + total * DAY).toLocaleDateString('en-US', { dateStyle: 'medium' });
    return { users, logs, total, date, goal };
  }
  const next = stats.goals.goals.map(estimate).filter(e => e.total > 0).sort((a,b) => a.total - b.total)[0];
  return { donors, reviews, inclusive: reviews + bulk / days, estimate, next };
}
