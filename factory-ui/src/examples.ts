export const CARDS = {
  c1: { label: 'casa → house', note: 'casa', deck: 'Spanish', color: 'var(--s1)' },
  c2: { label: 'house → casa', note: 'casa', deck: 'Spanish', color: 'var(--s2)' },
  c3: { label: 'perro → dog', note: 'perro', deck: 'Spanish', color: 'var(--s3)' },
  c4: { label: '猫 → cat', note: '猫', deck: 'Japanese', color: 'var(--s4)' },
  c5: { label: 'femur', note: 'femur', deck: 'Anatomy', color: 'var(--s5)' },
};
export const PRESET: Record<string,string> = { Spanish: 'Languages', Japanese: 'Languages', Anatomy: 'Default' };
export const G = { 1: 'A', 2: 'H', 3: 'G', 4: 'E' };
export const GNAME = { 1: 'Again', 2: 'Hard', 3: 'Good', 4: 'Easy' };
const RAW: [number,keyof typeof CARDS,keyof typeof G][] = [
  [0, 'c1', 3], [0, 'c2', 3], [0, 'c4', 1], [0, 'c4', 3], [1, 'c1', 3], [1, 'c3', 3], [1, 'c5', 2],
  [2, 'c2', 2], [2, 'c4', 3], [3, 'c5', 3], [4, 'c1', 3], [5, 'c3', 1], [6, 'c4', 4], [8, 'c5', 3],
  [9, 'c2', 3], [10, 'c3', 3], [13, 'c1', 4],
];
const seen = new Set();
export const REVIEWS = RAW.map(([day, card, grade], i) => {
  const c = CARDS[card];
  const r = { i, day, card, grade, first: !seen.has(card), note: c.note, deck: c.deck, preset: PRESET[c.deck], user: 'you' };
  seen.add(card);
  return r;
});
export const STREAM_NOTE = {
  card: 'The card stream links each review only to earlier reviews of the same card. This is where the classic “interval and grade history” lives.',
  deck: 'The deck stream links all reviews in the same deck, so it can notice that a whole deck is hard, or that you are cramming it today.',
  note: 'The note stream links sibling cards: reviewing “casa → house” tells the model something about “house → casa”.',
  preset: 'The preset stream links every card that shares deck options; here Spanish and Japanese share the Languages preset.',
  user: 'The user stream sees every review in order: your overall pace, fatigue within a session, long breaks.',
};
export const K = 4;
export const norm = (v: number[]) => { const n = Math.hypot(...v); return v.map((x) => x / n); };
export const KEYS = Array.from({ length: K }, (_, i) => norm(Array.from({ length: K }, (_, j) => (j === i ? 1 : j === (i + 1) % K ? 0.4 : 0))));
export const KCOL = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)'];
export const KNAME = ['card A', 'card B', 'card C', 'card D'];
// [key index, value or null for a read-only query]
export const SEQ: [number, number[] | null][] = [
  [0, [1, 0, 0.5, 0]], [1, [0, 1, 0, -0.5]], [0, null], [2, [0.5, -0.5, 1, 0]], [0, [-1, 0.5, 0, 0.5]],
  [3, [0, 0, -0.5, 1]], [1, null], [1, [0.5, 0.5, -1, 0]], [0, null], [2, [0, 1, 0.5, 0]], [0, [0, -1, 1, 0]], [3, null],
];
export const fmt2 = (x: number) => (Math.abs(x) < 0.005 ? '0' : x.toFixed(2).replace('-0.', '−.').replace('0.', '.').replace('-', '−'));
export const matVec = (M: number[][], v: number[]) => M.map((row) => row.reduce((a, x, j) => a + x * v[j], 0));
export function cellColor(x: number) {
  const m = Math.min(1, Math.abs(x) / 1.2);
  if (m < 0.02) return 'var(--zero)';
  return `color-mix(in srgb, ${x > 0 ? 'var(--pos)' : 'var(--neg)'} ${Math.round(15 + 70 * m)}%, var(--zero))`;
}
export const MIN = 60, HOUR = 3600, DAY = 86400;
export const BASIS: [number, string][] = [
  [MIN, '1m'], [10 * MIN, '10m'], [HOUR, '1h'], [6 * HOUR, '6h'], [DAY, '1d'],
  [4 * DAY, '4d'], [14 * DAY, '2w'], [60 * DAY, '2mo'], [180 * DAY, '6mo'], [730 * DAY, '2y'],
];
export const PRESETS = {
  'New card': [0, 2, 6, 5, 2, 1, 0.3, 0, 0, 0],
  'Mature card': [0, 0, 0, 0, 0.3, 0.6, 1.5, 5, 4, 1],
  'Leaky memory': [1.5, 3, 1, 0, 0, 0, 0.5, 2.5, 3, 0.5],
  'Single curve': [0, 0, 0, 0, 0, 6, 0, 0, 0, 0],
};
export const GRU = [{ w: 0.3, S: 10 * MIN, d: 0.5 }, { w: 0.4, S: 3 * DAY, d: 0.5 }, { w: 0.3, S: 180 * DAY, d: 0.5 }];
export const GCOL = ['var(--s2)', 'var(--s3)', 'var(--s7)'];
export const P = { x0: 46, y0: 12, w: 496, h: 236 };
export const T0 = Math.log10(30), T1 = Math.log10(5 * 365 * DAY);
export const tx = (t: number) => P.x0 + P.w * (Math.log10(t) - T0) / (T1 - T0);
export const ty = (r: number) => P.y0 + P.h * (1 - r);
export const humanT = (t: number) => t < HOUR ? `${Math.round(t / MIN)} min` : t < DAY ? `${(t / HOUR).toFixed(1)} h` : t < 365 * DAY ? `${(t / DAY).toFixed(t < 10 * DAY ? 1 : 0)} days` : `${(t / 365 / DAY).toFixed(1)} years`;

export function memoryAt(t: number, rule: string, w: number, a: number) {
  let state = KEYS.map(row => row.map(() => 0));
  const last: (number[] | null)[] = KEYS.map(() => null);
  for (const [index, v] of SEQ.slice(0, t)) {
    if (!v) continue;
    const k = KEYS[index], previous = matVec(state,k);
    state = state.map((row,i) => row.map((value,j) =>
      value * w - (rule === 'delta' ? a * previous[i] * k[j] : 0) + a * v[i] * k[j]));
    last[index] = v;
  }
  return { state, last };
}
