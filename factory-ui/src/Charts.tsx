import { Fragment } from 'react';
import { Name } from './ui';
import type { EpochChart, Head, Snapshot } from './types';

function LineChart({ chart, head }: { chart: EpochChart; head: Head }) {
  const values = chart.points.map(point => point[head === 'curve' ? 1 : 2]);
  const all = [...values, ...(chart.marks ?? []).map(mark => mark[head])];
  if (chart.ref) all.push(chart.ref[head]);
  const pad = (Math.max(...all) - Math.min(...all)) * 0.08 || 0.001;
  const min = Math.min(...all) - pad, max = Math.max(...all) + pad;
  const n = Math.max(chart.epochs ?? 0, ...chart.points.map(p => p[0]));
  const x = (epoch: number) => 46 + 264 * (epoch - 1) / Math.max(1, n - 1);
  const y = (v: number) => 10 + 150 * (max - v) / (max - min);
  const ticks = Array.from({ length: 5 }, (_, i) => min + (max - min) * i / 4);
  return <div style={{ flex: '1 1 280px', minWidth: 0 }}>
    <div className="s"><b>{head}</b> (last {values.at(-1)?.toFixed(5)})</div>
    <svg viewBox="0 0 320 190" width="100%" role="img" aria-label={head + ' LogLoss per epoch'}>
      <g fill="var(--muted)" fontSize={10}>
        {ticks.map(v => <Fragment key={v}>
          <line x1="46" y1={y(v)} x2="310" y2={y(v)} stroke="var(--grid)" />
          <text x="40" y={y(v) + 4} textAnchor="end">{v.toFixed(5)}</text>
        </Fragment>)}
        {Array.from({ length: n }, (_, i) => i + 1).filter(e => n <= 12 || e === 1 || e % 4 === 0)
          .map(e => <text key={e} x={x(e)} y="174" textAnchor="middle">{e}</text>)}
        <text x="178" y="188" textAnchor="middle">epoch</text>
      </g>
      {chart.ref && <line x1="46" y1={y(chart.ref[head])} x2="310" y2={y(chart.ref[head])} stroke="var(--muted)" strokeDasharray="5 4">
        <title>{chart.ref.label + ' · ' + chart.ref[head].toFixed(5)}</title></line>}
      <polyline fill="none" stroke="var(--accent)" strokeWidth={2}
        points={chart.points.map(([e], i) => x(e) + ',' + y(values[i])).join(' ')} />
      {chart.points.map(([e], i) => <circle key={e} cx={x(e)} cy={y(values[i])} r="3" fill="var(--accent)">
        <title>{'Epoch ' + e + ' · ' + values[i].toFixed(5)}</title></circle>)}
      {chart.marks?.map(m => <rect key={m.label} x={x(m.epoch) - 4} y={y(m[head]) - 4} width="8" height="8" fill="var(--c-extend)">
        <title>{m.label + ' · ' + m[head].toFixed(5)}</title></rect>)}
    </svg>
  </div>;
}

export function Charts({ data, archive }: { data: Snapshot; archive: boolean }) {
  const active = new Set(data.now.map(row => row.id?.split(',')[0]));
  return data.charts.filter(c => active.has(c.id) !== archive).map(c => <div key={c.title}>
    <h3><Name title={c.title} id={c.id} /></h3>
    <div className="s"><span style={{color: 'var(--accent)'}}>━━</span> per epoch
      {c.ref && ' · ╌╌ ' + c.ref.label}
      {c.marks?.map(m => <span key={m.label}> · <span style={{color: 'var(--c-extend)'}}>■</span> {m.label}</span>)}
    </div>
    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16 }}>
      <LineChart chart={c} head="curve" /><LineChart chart={c} head="instant" />
    </div>
    {c.note && <div className="s">{c.note}</div>}
  </div>);
}
