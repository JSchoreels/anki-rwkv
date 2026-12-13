import { useLayoutEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import { checkProjection, DAY, fitProjection, mill, plusMonths, sig2, type Sample } from './donationData';
import { fmt } from './resource';

export function useChartWidth(max: number) {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(max);
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.min(max, Math.max(260, entry.contentRect.width))));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, [max]);
  return { box, width };
}

const dayLabel = (t: number) => new Date(t).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
const err = (v: number) => (v >= 0 ? '+' : '') + (100 * v).toFixed(1) + '%';
const intervals = [['All', 0], ['7 days', -7], ['3 days', -3], ['24 h', -1], ['+3 months', 3], ['+6 months', 6], ['+12 months', 12]] as const;
const points = (samples: Sample[]) => samples.map(p => ({ ...p, time: Date.parse(p.t) }));
type Point = ReturnType<typeof points>[number];

export function HistoryChart({ history, dataset }: { history: Sample[]; dataset?: Sample[] }) {
  const { box, width } = useChartWidth(720);
  const [zoom, setZoom] = useState<number | [number, number]>(0);
  const [hover, setHover] = useState<number>();
  const [start, setStart] = useState<number>();
  const { all, mit, fit, check } = useMemo(() => ({
    all: points(history), mit: points((dataset ?? []).filter(p => p.donors >= 5 && p.donors % 5 === 0)),
    fit: fitProjection(history), check: checkProjection(history),
  }), [history, dataset]);
  const last = all.at(-1)!;
  const projection = typeof zoom === 'number' && zoom >= 0 && fit;
  const [from, to] = Array.isArray(zoom) ? zoom : [
    zoom < 0 ? Math.max(all[0].time, last.time + DAY * zoom) : all[0].time,
    projection ? (zoom ? plusMonths(last.time, zoom) : projection.end) : last.time,
  ];
  const visible = (series: Point[]) => series.filter((p,i) => p.time <= to && (!series[i+1] || series[i+1].time > from));
  const a = visible(all), b = visible(mit);
  const values = [...a, ...b].map(p => p.reviews);
  if (projection) values.push(projection.log.f(to), projection.lev.f(to), projection.cap);
  const high = Math.max(1, ...values), low = Math.min(...values);
  const pad = Math.max((high - low) * 0.1, high * 0.002);
  const min = projection ? 0 : Math.max(0, low - pad), max = high + pad;
  const left = 44, right = width - 18, top = 14, base = 193;
  const x = (t: number) => left + (t - from) / (to - from) * (right - left);
  const y = (v: number) => base - (v - min) / (max - min) * (base - top);
  const step = (series: Point[]) => series.map((p, i) => (i ? 'H' : 'M') + x(Math.max(p.time, from))
    + (i ? 'V' : ' ') + y(p.reviews)).join('') + (series.length ? 'H' + x(Math.min(to, last.time)) : '');
  const curve = (f: (t: number) => number) => Array.from({ length: 101 }, (_, i) => {
    const t = last.time + i / 100 * (to - last.time);
    return (i ? 'L' : 'M') + x(t) + ' ' + y(f(t));
  }).join('');
  const timeAt = (event: PointerEvent<SVGSVGElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const pos = (event.clientX - bounds.left) / bounds.width * width;
    return from + Math.max(0, Math.min(1, (pos - left) / (right - left))) * (to - from);
  };
  function reset(next: typeof zoom) {
    setStart(undefined); setHover(undefined); setZoom(next);
  }
  const time = hover ?? last.time;
  const current = all.findLast(p => p.time <= time) ?? all[0];
  const rounded = mit.findLast(p => p.time <= time);
  const ticks = width < 500 ? 3 : 5;
  return <>
        <div className="panel-head"><h2>Progress over time (unique reviews &middot; donors)</h2></div>
    <p className="muted">Plotted by upload time: each review counts from the first file that brought it. The one-off shares of LMSherlock and Expertium are counted from the first day, so the slope shows the ongoing rate of new submissions. Each point adds at least 5 donors (15-minute steps, merged until 5 new donors arrived), so no single donation can be read from the chart.</p>
    <p className="muted">The orange line is the MIT training dataset of the milestones above: only uploads whose donor ticked the public dataset box, each review counted from the upload that carries that yes. To keep each donor&rsquo;s choice private it is coarsened like those milestones: donors rounded down to a multiple of 5, reviews rounded to 2 significant figures, nothing below 5 donors, and a new point only when the rounded donor count moves by a step of 5. The projections are for all donations only.</p>
    <div className="hist-bar"><span id="hist-zoom" className="legend">
      {intervals.map(([label, amount]) => <button key={label} disabled={amount > 0 && !fit}
        className={'chip' + (zoom === amount ? ' on' : '')} aria-pressed={zoom === amount} onClick={() => reset(amount)}>{label}</button>)}
    </span><span className="muted hist-hint">Drag across the chart to zoom · double-click to reset</span></div>
    <div id="history" ref={box}>
      <svg id="hist-svg" role="img" aria-label="Cumulative donations and public dataset totals" viewBox={`0 0 ${width} 225`}
        onDoubleClick={() => reset(0)} onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); setStart(timeAt(e)); }}
        onPointerMove={e => setHover(timeAt(e))} onPointerLeave={() => setHover(undefined)}
        onPointerCancel={() => reset(zoom)} onPointerUp={e => {
          const end = Math.min(last.time, timeAt(e));
          if (start != null && start <= last.time && Math.abs(start - end) >= Math.max(1800000, (to-from)*0.01))
            reset([Math.min(start, end), Math.max(start, end)]);
          else setStart(undefined);
        }}>
        {Array.from({ length: 5 }, (_, i) => {
          const v = min + i / 4 * (max - min);
          return <g key={i}><line x1={left} x2={right} y1={y(v)} y2={y(v)} stroke="var(--line)" />
            <text x={left-4} y={y(v)+4} textAnchor="end" fill="currentColor">{(v / 1e6).toFixed(high-min < 1e7 ? 1 : 0)}M</text></g>;
        })}
        {Array.from({ length: ticks }, (_, i) => {
          const t = from + (to - from) * i / (ticks - 1);
          return <text key={i} x={x(t)} y={215} fill="currentColor" textAnchor={i === ticks - 1 ? 'end' : 'middle'}>
            {to-from <= DAY ? new Date(t).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' }) : dayLabel(t)}</text>;
        })}
        <g fill="none" strokeWidth="2.5">
          <path stroke="var(--c-total)" d={step(a)} />
          <path stroke="var(--c-data)" d={step(b)} />
          {projection && <>
            <path stroke="var(--c-total)" strokeDasharray="2 4" d={curve(projection.log.f)} />
            <path stroke="var(--muted)" strokeDasharray="7 5" d={curve(projection.lev.f)} />
            <line x1={left} x2={right} y1={y(projection.cap)} y2={y(projection.cap)} strokeWidth="1" stroke="currentColor" strokeDasharray="2 4"/>
          </>}
        </g>
        {hover != null && <line x1={x(hover)} x2={x(hover)} y1={top} y2={base} stroke="currentColor" />}
        {start != null && hover != null && <rect x={x(Math.min(start,hover))} y={top} width={Math.abs(x(start)-x(hover))} height={base-top} fill="var(--accent)" opacity=".15" />}
      </svg>
    </div>
    <p className="muted" id="hist-read" aria-live="polite">
      {time <= last.time && <>{hover == null ? 'Latest' : new Date(time).toLocaleString('en-US')} · {mill(current.reviews)} reviews · {fmt(current.donors)} donors
        {mit.length > 0 && (rounded ? ` · MIT dataset ~${sig2(rounded.reviews)} reviews · ${fmt(rounded.donors)}+ donors` : ' · MIT dataset under 5 donors')}</>}
      {projection && time >= last.time && <> · By {new Date(hover ?? to).toLocaleDateString('en-US', { dateStyle: 'medium' })} · log {mill(projection.log.f(hover ?? to))} · levelling off {mill(projection.lev.f(hover ?? to))} · plateau ~{mill(projection.cap)}</>}
    </p>
        <p className="src-legend hist-legend"><span className="li"><svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="var(--c-total)" strokeWidth="2.5"/></svg>Unique reviews, all donations</span><span className="li"><svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="var(--c-data)" strokeWidth="2.5"/></svg>MIT training dataset (rounded)</span><span className="li"><svg width="26" height="10" aria-hidden="true"><line x1="2" x2="25" y1="5" y2="5" stroke="var(--c-total)" strokeWidth="2" strokeDasharray="2 4" strokeLinecap="round"/></svg>Log projection</span><span className="li"><svg width="26" height="10" aria-hidden="true"><line x1="1" x2="25" y1="5" y2="5" stroke="var(--muted)" strokeWidth="2" strokeDasharray="7 5"/></svg>Levelling-off projection</span></p>
    <p className="muted">Projection (All view, until the levelling-off curve is within 1% of its plateau, at least 14 days ahead): both curves are fitted to every point since the FSRS Helper update on 30 Nov, which made donating much faster, and are refitted whenever new data arrives. The log curve keeps growing, more slowly each day; the levelling-off curve assumes the wave of new donors fades towards a ceiling (the plateau, dotted guide line). Both start from the latest point. The +3, +6 and +12 months buttons extend both curves further: that far ahead they are extrapolations, not forecasts, and the truth likely lies between them.</p>
    {check && <p id="hist-check" className="muted">Fitted up to two days ago, the log curve missed the latest total by {err(check.log)} and the levelling-off curve by {err(check.lev)}.</p>}
  </>;
}
