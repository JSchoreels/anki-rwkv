import { fmt } from './resource';

export type Stream = 'card' | 'deck' | 'note' | 'preset' | 'user';
interface Config {
  name: string; full: string; C: number; H: number; hd: number;
  F: number; headMult: number; curves: number; points: number;
  inputs?: number; gru?: number; pava?: number; lora?: typeof LORA;
  stripV0?: boolean; mixers?: Record<Stream, number[]>;
  streams: [Stream, number, number][];
}

const LORA = { d: 16, a: 16, v: 8, g: 16 };
export const STREAM_COLORS = { card: 'var(--s2)', deck: 'var(--s3)', note: 'var(--s4)', preset: 'var(--s5)', user: 'var(--s6)' };
export const STREAM_TEXT = {
  card: 'one card’s reviews, in order',
  deck: 'all reviews in the same deck',
  note: 'sibling cards of the same note',
  preset: 'all cards sharing a deck preset',
  user: 'every review the user made',
};
const MODELS: Record<'alex' | 'ours' | 'iter36', Config> = {
  alex: {
    name: 'Alex', full: 'Alex (reference)', C: 128, H: 4, hd: 32, F: 4, headMult: 4, curves: 128, points: 128,
    streams: [['card', 3, 1.5], ['deck', 4, 2], ['note', 2, 1.5], ['preset', 3, 2], ['user', 4, 2]],
  },
  // Ours: the w64 preset at 92 inputs; must total W64_PARAMETERS = 331,511.
  ours: {
    name: 'Small', full: 'Small (w64)', C: 64, H: 4, hd: 16, F: 2, headMult: 2, curves: 3, points: 0, gru: 3,
    inputs: 92, pava: 0, lora: { d: 4, a: 4, v: 2, g: 4 }, stripV0: true,
    mixers: { card: [0], deck: [0, 3], note: [0], preset: [], user: [] },
    streams: [['card', 2, 1], ['deck', 4, 1], ['note', 1, 1], ['preset', 3, 1], ['user', 3, 1]],
  },
  // Older config trained in this repository (iter36 snapshot): 64 fixed curves + 64-point correction head.
  iter36: {
    name: 'iter36', full: 'iter36 snapshot', C: 32, H: 1, hd: 32, F: 4, headMult: 4, curves: 64, points: 64,
    streams: [['card', 1, 1], ['deck', 4, 1], ['note', 3, 1], ['preset', 3, 1], ['user', 3, 1]],
  },
};

// Parameters of one RWKV-7 layer (time mixer + channel mixer), grouped for display. `layer` is the index inside the stream;
// The w64 trunk strips the channel mixer (to a 5-parameter dummy) in most layers and the value-residual LoRA (to 3) in layer 1.
export function layerParams(m: Config, stream: Stream, layer: number, cmf: number) {
  const { C, H } = m;
  const L = m.lora || LORA;
  const mixer = !m.mixers || m.mixers[stream].includes(layer);
  const k = Math.floor(cmf * C);
  const vres = m.stripV0 && layer === 0 ? 3 : 2 * C * L.v + C;
  return {
    rkvo: 4 * C * C,
    ffn: mixer ? 2 * C * k + 3 * C : 5,
    decay: 2 * C * L.d + C,
    arate: 2 * C * L.a + C,
    gate: 2 * C * L.g,
    vres,
    small: 4 * C /* 2 norms */ + 9 * C /* 8 shift mixes + bonus */ + 2 * (C * H + H) /* k/v scales */,
  };
}
export const hasMixer = (m: Config, stream: Stream, layer: number) => !m.mixers || m.mixers[stream].includes(layer);
const streamParams = (m: Config, s: Stream, n: number, f: number) => Array.from({ length: n }, (_, l) => sum(layerParams(m, s, l, f))).reduce((a, b) => a + b, 0);
// fp32 recurrent state of one stream: WKV matrices + a token-shift vector for the time mixer (+ one for each active channel mixer)
export const streamBytes = (m: Config, s: Stream, n: number) => Array.from({ length: n }, (_, l) => (m.H * m.hd * m.hd + m.C + (hasMixer(m, s, l) ? m.C : 0)) * 4).reduce((a, b) => a + b, 0);
export const sum = (o: Record<string, number>) => Object.values(o).reduce((a, b) => a + b, 0);

function components(m: Config) {
  const { C, H, F, headMult: hm, curves, points } = m;
  const Fd = F * C, hd = hm * C;
  const nin = m.inputs || 92;
  const out = [{ id: 'enc', label: 'Input encoder', color: 'var(--s1)', n: nin * Fd + Fd + 2 * Fd + Fd * C + C,
    desc: `${nin} → ${Fd} → ${C}, SiLU + LayerNorm` }];
  for (const [s, n, f] of m.streams) {
    const tot = streamParams(m, s, n, f);
    out.push({ id: s, label: `${s[0].toUpperCase()}${s.slice(1)} stream`, color: STREAM_COLORS[s], n: tot,
      desc: `${n} layer${n > 1 ? 's' : ''}, ${fmt(tot)} parameters; ${STREAM_TEXT[s]}` });
  }
  const instant = C * hd + hd + hd * 4 + 4;
  if (m.gru) {
    // prehead norm + 6 dummy 1x1 parameters kept by the code + weight head + (w, S, d) linears for N curves + Instant head
    out.push({ id: 'heads', label: 'Output heads', color: 'var(--s7)',
      n: (m.pava || 0) + 2 * C + 6 + (C * C + C + 2 * C + C * hd + hd) + 3 * (m.gru * hd + m.gru) + instant,
      desc: `${m.gru} learned power-law curves (weight, stability, decay each), no correction head, 4 grades${m.pava ? ', PAVA’s 3 thresholds' : ''}` });
  } else {
    out.push({ id: 'heads', label: 'Output heads', color: 'var(--s7)',
      n: 2 * C + (C * hd + hd + hd * points + points) + (C * C + C + 2 * C + C * hd + hd + hd * curves + curves) + instant,
      desc: `${curves} basis curves, ${points} correction points, 4 grades` });
  }
  return out;
}

function describe(config: Config) {
  const comp = components(config);
  return { ...config, comp, total: comp.reduce((n, c) => n + c.n, 0), layers: config.streams.reduce((n, s) => n + s[1], 0) };
}
export type Architecture = ReturnType<typeof describe>;
export const alex = describe(MODELS.alex), small = describe(MODELS.ours), older = describe(MODELS.iter36);
export const kib = (bytes: number) => (bytes / 1024).toLocaleString('en-US', { maximumFractionDigits: 2 }) + ' KiB';

export const groups = {
  interval: { label: 'Interval since this card’s last review', color: 'var(--s1)',
    desc: 'Log days and log seconds since the previous review of this card, plus where that gap lands on a 24-hour clock (sin, cos).' },
  age: { label: 'Card age', color: 'var(--s2)',
    desc: 'Total time since the card was first reviewed (sum of all its intervals), in days, seconds and 24-hour phase.' },
  answer: { label: 'The answer itself', color: 'var(--s3)', hidden: true,
    desc: 'Grade (Again, Hard, Good, Easy as one-hot), answer duration and the dataset\u2019s review state. Blanked on the query row, which must predict the grade.' },
  load: { label: 'Workload and timing', color: 'var(--s4)',
    desc: 'Days since the user’s previous review, a 7-day cycle, new cards and other reviews since this card was last seen, and how many new cards and reviews were already done today.' },
  flags: { label: 'Flags', color: 'var(--s5)',
    desc: 'Whether the note, deck or preset is missing in the dataset, and whether this row is a query (grade hidden).' },
  ids: { label: 'Random ID tags', color: 'var(--s6)',
    desc: 'A random code per card (12), note (12), deck (8) and preset (8), redrawn every batch with values in {−1.5, −0.5, 0.5, 1.5}. The model can tell “the same card” apart from “another card” without memorising any real ID.' },
  phase: { label: 'Day-cycle phase, this review', color: 'var(--s7)',
    desc: 'Sin and cos of this review’s day in cycles of 3, 7, 30, 100, 365, 3,650 and 36,500 days. Days count from the start of the history window and each cycle gets a random offset per batch, so these encode relative timing, not calendar dates.' },
  phase1: { label: 'Day-cycle phase, card’s first day', color: 'var(--s8)',
    desc: 'The same seven cycles, with the same offsets, evaluated on the day this card was first reviewed.' },
};
export const features: [string, keyof typeof groups, string][] = [
  ['scaled_elapsed_days', 'interval', 'log(1 + days since this card’s previous review), standardised'],
  ['scaled_elapsed_days_cumulative', 'age', 'log(1 + days since the card’s first review), standardised'],
  ['scaled_elapsed_seconds', 'interval', 'log(1 + seconds since this card’s previous review), standardised'],
  ['elapsed_seconds_sin', 'interval', 'gap modulo 24 h, sine'],
  ['elapsed_seconds_cos', 'interval', 'gap modulo 24 h, cosine'],
  ['scaled_elapsed_seconds_cumulative', 'age', 'log(1 + seconds since first review), standardised'],
  ['elapsed_seconds_cumulative_sin', 'age', 'card age modulo 24 h, sine'],
  ['elapsed_seconds_cumulative_cos', 'age', 'card age modulo 24 h, cosine'],
  ['scaled_duration', 'answer', 'log(10 + answer time in ms), standardised'],
  ['rating_1', 'answer', 'grade was Again'],
  ['rating_2', 'answer', 'grade was Hard'],
  ['rating_3', 'answer', 'grade was Good'],
  ['rating_4', 'answer', 'grade was Easy'],
  ['note_id_is_nan', 'flags', 'note unknown in the dataset'],
  ['deck_id_is_nan', 'flags', 'deck unknown in the dataset'],
  ['preset_id_is_nan', 'flags', 'preset unknown in the dataset'],
  ['day_offset_diff', 'load', 'log log of days since the user’s previous review of any card'],
  ['day_of_week', 'load', 'position in a 7-day cycle counted from the first day of this history window, scaled to [−1, 1] (not the calendar weekday)'],
  ['diff_new_cards', 'load', 'log of new cards introduced since this card was last seen'],
  ['diff_reviews', 'load', 'log of other reviews done since this card was last seen'],
  ['cum_new_cards_today', 'load', 'log of new cards already started today'],
  ['cum_reviews_today', 'load', 'log of reviews already done today'],
  ['scaled_state', 'answer', 'review-state code from the dataset (0 = learning start), shifted by −2'],
  ['is_query', 'flags', '1 on the query copy of a review'],
];
for (const [id, n] of [['card', 12], ['note', 12], ['deck', 8], ['preset', 8]] as const) {
  for (let i = 0; i < n; i++) features.push([`${id}_tag[${i}]`, 'ids', `random ${id} code, digit ${i + 1} of ${n}`]);
}
for (const p of [3, 7, 30, 100, 365, 3650, 36500]) {
  features.push([`day_sin(${p})`, 'phase', `today in a ${fmt(p)}-day cycle, sine`]);
  features.push([`day_cos(${p})`, 'phase', `today in a ${fmt(p)}-day cycle, cosine`]);
  features.push([`first_day_sin(${p})`, 'phase1', `card’s first day in a ${fmt(p)}-day cycle, sine`]);
  features.push([`first_day_cos(${p})`, 'phase1', `card’s first day in a ${fmt(p)}-day cycle, cosine`]);
}

export function squares(items: { n: number }[], total: number) {
  const size = items.reduce((acc, item) => acc + item.n, 0);
  const exact = items.map(item => item.n * total / size);
  const counts = exact.map(Math.floor);
  const remainder = total - counts.reduce((x, y) => x + y, 0);
  const order = exact.map((x, i) => ({ i, fraction: x - counts[i] })).sort((a, b) => b.fraction - a.fraction);
  for (const { i } of order.slice(0, remainder)) counts[i]++;
  return counts;
}

export const layerKeys = [
  ['rkvo', 'R, K, V, O matrices', 'var(--s1)'],
  ['ffn', 'Channel mixer', 'var(--s2)'],
  ['decay', 'Decay LoRA', 'var(--s3)'],
  ['arate', 'In-context rate LoRA', 'var(--s4)'],
  ['gate', 'Gate LoRA', 'var(--s5)'],
  ['vres', 'Value-residual LoRA', 'var(--s6)'],
  ['small', 'Norms, shift mixes, scales', 'var(--s7)'],
 ] as const;

const LO = Math.log10(0.1), HI = Math.log10(Math.exp(22.2));
export const pos = (sec: number) => 100 * (Math.log10(sec) - LO) / (HI - LO);
export const space = (n: number, base: number, maxE: number) => Array.from({ length: n }, (_, i) =>
  base + (Math.exp(18.5 * i / (n - 1)) - 1) * Math.exp(maxE - 18.5));
export const ticks = [[1, '1 s'], [60, '1 min'], [3600, '1 h'], [86400, '1 day'], [86400 * 30, '1 month'], [86400 * 365, '1 year'], [86400 * 3650, '10 years']] as const;
export const human = (s: number) => s < 60 ? s.toFixed(1) + ' s' : s < 3600 ? (s / 60).toFixed(1) + ' min' : s < 86400 ? (s / 3600).toFixed(1) + ' h'
  : s < 86400 * 365 ? (s / 86400).toFixed(1) + ' days' : (s / 86400 / 365).toFixed(1) + ' years';


const mixNote = '1, but kept in only 4 of the 13 layers (card 1, deck 1 and 4, note 1)';
const loraNote = '4 / 4 / 2 / 4 (value LoRA stripped in layer 1 of each stream)';
export const comparison = [
  ['Parameters', fmt(alex.total), fmt(small.total)],
  ['Hidden width (d_model)', alex.C, small.C],
  ['Heads (channels per head)', `${alex.H} (${alex.hd})`, `${small.H} (${small.hd})`],
  ['Layers: card / deck / note / preset / user', ...[alex, small].map((m) => m.streams.map((s) => s[1]).join(' / '))],
  ['Channel-mixer factor', alex.streams.map((s) => s[2]).join(' / '), mixNote],
  ['LoRA ranks: decay / in-context rate / value / gate', '16 / 16 / 8 / 16', loraNote],
  ['Input encoder', `92 → ${alex.F * alex.C} → ${alex.C}`, `92 → ${small.F * small.C} → ${small.C} (review state at index 22 zeroed)`],
  ['Curve head', `${alex.curves} fixed exp. curves + ${alex.points}-pt correction`, `${small.gru} learned power-law curves (weight, S, d per review), no correction head`],
  ['Head inner width', alex.headMult * alex.C, small.headMult * small.C],
  ['State per card (fp32)', ...[alex, small].map((m) => kib(streamBytes(m, 'card', m.streams[0][1])))],
  ['State per note (fp32)', ...[alex, small].map((m) => kib(streamBytes(m, 'note', m.streams[2][1])))],
  ['Training', 'trained on the review labels', 'distilled from Alex’s model (the fork), windows up to 32,768 reviews, final LR decay'],
  ['Scored here with', 'int8 weights and int8 state (the w8+s8 reference)', 'int8 weights and int8 state'],
  ['Dropout: card, note / deck, preset, user / per layer', '0.02 / 0.05 / 0.01', '0.01 / 0.025 / 0.005'],
];
