import { Fragment, useState } from 'react';
import { Sections } from './Sections';
import { fmt, Load, readFactory } from './resource';
import { Comparison } from './Benchmarks';
import { Tooltip } from './Tooltip';
import {
  alex, small, older, features, groups, kib, layerParams, hasMixer, layerKeys, comparison,
  streamBytes, squares, sum, STREAM_COLORS, STREAM_TEXT, ticks, pos, space, human,
  type Architecture, type Stream,
} from './architecture';

const pair = [alex, small];
const keyOf = (m: Architecture) => m === alex ? 'alex' : 'exp';
const percent = (n: number, total: number) => (100 * n / total).toFixed(1) + '%';

function Summary() {
  const stats = [
    ['params', 'Parameters', `${(alex.total / 1e6).toFixed(2)}M vs ${Math.round(small.total / 1000)}k`,
      `${fmt(alex.total)} vs ${fmt(small.total)} · ${(alex.total / small.total).toFixed(1)}× smaller`],
    ['width', 'Channels × heads', pair.map(m => m.C + ' × ' + m.H).join(' vs '), '32 vs 16 channels per head'],
    ['layers', 'RWKV layers', pair.map(m => m.layers).join(' vs '), pair.map(m => m.streams.map(s => s[1]).join(' / ')).join(' vs ')],
    ['mem', 'Memory per card', pair.map(m => kib(streamBytes(m, 'card', m.streams[0][1]))).join(' vs '), 'Card state at full precision'],
  ];
  return <section className="cards compact" aria-label="Alex and Small">{stats.map(([id, title, value, note]) =>
    <div key={id} className={'card' + (id === 'params' ? ' big' : '')}>
      <div className="k">{title}</div><div className="v" id={'h-' + id}>{value}</div><div className="s" id={'h-' + id + '-sub'}>{note}</div>
    </div>)}</section>;
}

function Scores() {
  return <>
    <h2>How the models compare</h2>
    <p className="hint">The diagrams compare Alex’s reference network with the distilled Small preset (w64).
      The factory has since tested more variants. See <a href="factory.html#leaders">current leaders</a> for integrated models and their accuracy.</p>
    <Load read={readFactory} label="benchmark results">{data =>
      <div id="results-tables">
        {data.headline.map(({ k, compare }) => !compare?.length || compare.some(row => row.leak) ? null :
          <details key={k}><summary>{k} · historical results</summary>
            <p className="hint">Lower LogLoss is better. Deltas use the reference in this table. A dash means no score for that head.</p>
            <Comparison rows={compare} excluded={false} />
          </details>)}
        <p><a href="factory-archive.html#headline">Benchmark methods and excluded results →</a></p>
      </div>}
    </Load>
  </>;
}

function Inputs() {
  const [picked, setPicked] = useState(22);
  const [highlight, setHighlight] = useState<string>();
  const [name, group, desc] = features[picked];
  return <>
    <h2>The {features.length} inputs per review</h2>
    <p className="hint">Select an input to see what it represents. Stripes mark values hidden while predicting a grade. Small always sets the review state (input 23, zero-based index 22) to zero.</p>
    <div className="fstrip" id="fstrip">{features.map(([label, key], i) => <button key={label} type="button"
      style={{ '--fc': groups[key].color }} aria-label={label} aria-pressed={i === picked}
      className={'fcell' + (key === 'answer' ? ' hidden-q' : '') + ((highlight ? highlight === key : i === picked) ? ' hl' : '')}
      onFocus={() => setPicked(i)} onClick={() => setPicked(i)} onPointerEnter={() => setPicked(i)} />)}</div>
    <p className="explain-box" aria-live="polite"><b>Input {picked + 1} · {name}</b> · {desc} · {groups[group].label}</p>
    <div id="fgroups" className="fgroups">{Object.entries(groups).map(([id, g]) =>
      <div key={id} className={'fgroup' + (group === id ? ' active' : '')} style={{ '--fc': g.color }}
        onPointerEnter={() => setHighlight(id)} onPointerLeave={() => setHighlight(undefined)}>
        <b>{g.label}<span>{features.filter(f => f[1] === id).length} inputs</span></b><p>{g.desc}</p>
      </div>)}</div>
  </>;
}

function Pipeline({ m }: { m: Architecture }) {
  const hd = m.headMult * m.C;
  const heads = [
    ['Curve mix', `${m.C} → ${m.C} → ${hd} → ${m.curves} ${m.gru ? 'learned curves' : 'basis weights'}`],
    m.gru ? ['No correction head', 'Uses the predicted weights, stabilities and decays'] : ['Curve correction', `${m.C} → ${hd} → ${m.points} time points`],
    ['Instant', `${m.C} → ${hd} → 4 grades`],
  ];
  return <div className="flow">
    <div className="sbar-label">{m.full}<span>{fmt(m.total)} parameters</span></div>
    <div className="stage"><div className="t">92 inputs</div><div className="sub">A second copy hides the answer.</div></div>
    <div className="arrow" />
    <div className="stage stream" style={{ '--fc': m.comp[0].color }}>
      <div className="t">Input encoder<span>{fmt(m.comp[0].n)}</span></div><div className="sub">{m.comp[0].desc}</div>
    </div>
    {m.streams.map(([s, n, f], index) => {
      const part = m.comp[index + 1];
      const width = Math.floor(f * m.C);
      return <Fragment key={s}><div className="arrow" />
        <div className="stage stream" style={{ '--fc': part.color }}>
          <div className="t">{part.label}<span>{n} × layer · {fmt(part.n)}</span></div>
          <div className="sub">{STREAM_TEXT[s]}</div>
          <div className="layers">{Array.from({ length: n }, (_, i) => <Fragment key={i}>
            <div className="layer" style={{ width: percent(m.C, 256) }}
              data-tip={`${s} layer ${i+1} · ${m.H} heads × ${m.hd} · ${fmt(sum(layerParams(m, s, i, f)))} parameters`}>
              {Array.from({ length: m.H }, (_, head) => <i key={head} />)}
            </div>
            {hasMixer(m, s, i) && <div className="layer cm" style={{ width: percent(width, 256) }} data-tip={'Channel mixer · width ' + width} />}
          </Fragment>)}</div>
        </div></Fragment>;
    })}
    <div className="arrow" /><div className="heads3">{heads.map(([title, note]) =>
      <div key={title} className="stage stream" style={{ '--fc': 'var(--s7)' }}>
        <div className="t">{title}</div><div className="sub">{note}</div>
      </div>)}</div>
  </div>;
}

type Part = { id: string; label: string; n: number; color: string };
function Grid({ id, parts, count, active }: { id: string; parts: Part[]; count: number; active?: string }) {
  const cells = squares(parts, count);
  const total = parts.reduce((s, part) => s + part.n, 0);
  return <div className={'waffle' + (count === 100 ? ' layer-grid' : '')} id={id}>
    {parts.map(({ id, n, color, label }, i) => Array.from({ length: cells[i] }, (_, j) =>
      <i key={id + j} style={{ '--fc': color }} className={active && id !== active ? 'dim' : ''}
        data-tip={`${label} · ${fmt(n)} parameters · ${percent(n, total)}`} />))}
  </div>;
}

function Parameters() {
  const [selected, setSelected] = useState<string>();
  const [hover, setHover] = useState<string>();
  return <Tooltip>
    <h2>Where the parameters go</h2><p className="hint">Each square represents about 4,000 parameters. Select a component to highlight it across both models.</p>
    <div className="keys" id="pkeys">{alex.comp.map(c =>
      <button key={c.id} aria-pressed={selected === c.id} onPointerEnter={() => setHover(c.id)}
        onPointerLeave={() => setHover(undefined)} onFocus={() => setHover(c.id)} onBlur={() => setHover(undefined)}
        onClick={() => { setSelected(c.id === selected ? undefined : c.id); setHover(undefined); }}>
        <i style={{ background: c.color }} /> {c.label}</button>)}</div>
    <div className="compare-pair">{pair.map(m => <div key={m.name}>
      <div className="sbar-label">{m.name}<span>{fmt(m.total)} ≈ {Math.round(m.total / 4000)} squares</span></div>
      <Grid id={'w-' + keyOf(m)} parts={m.comp} count={Math.round(m.total / 4000)} active={hover ?? selected} />
    </div>)}</div>
    <h3>Share of each model’s budget</h3>
    <div id="shares">{pair.map(m => <Fragment key={m.name}>
      <div className="sbar-label">{m.full}<span>100% = {fmt(m.total)}</span></div>
      <div className="sbar">{m.comp.map(c => <i key={c.id} style={{ flex: c.n, '--fc': c.color }}
        data-tip={c.label + ' · ' + percent(c.n, m.total) + ' · ' + fmt(c.n)} />)}</div>
    </Fragment>)}</div>
    <div className="table-wrap"><table className="plain" id="ptable">
      <thead><tr>{['Component', 'Alex', 'Share', 'Small', 'Share', 'Ratio'].map((h,i) => <th key={i} className={i ? 'r' : ''}>{h}</th>)}</tr></thead>
      <tbody>{alex.comp.map((c, i) => <tr key={c.id}><td>{c.label}</td>
        {pair.map(m => <Fragment key={m.name}><td className="r">{fmt(m.comp[i].n)}</td><td className="r">{percent(m.comp[i].n, m.total)}</td></Fragment>)}
        <td className="r">{(c.n / small.comp[i].n).toFixed(1)}×</td></tr>)}</tbody>
    </table></div>
  </Tooltip>;
}

function Layer() {
  const [stream, setStream] = useState<Stream>('deck');
  return <Tooltip>
    <div className="panel-head row"><h2>Inside one RWKV layer</h2>
      <div className="seg" id="layer-stream" role="group" aria-label="Pick a stream">{alex.streams.map(([s]) =>
        <button key={s} data-s={s} aria-pressed={s === stream} onClick={() => setStream(s)}>{s}</button>)}</div></div>
    <p className="hint">Each grid shows the first layer of this stream. One square represents 1% of its parameters. Small keeps a channel mixer in four of its 13 layers.</p>
    <div className="keys" id="lkeys">{layerKeys.map(([id,label,color]) => <span key={id}><i style={{ background: color }} />{label}</span>)}</div>
    <div className="compare-pair">{pair.map(m => {
      const f = m.streams.find(([s]) => s === stream)![2];
      const p = layerParams(m, stream, 0, f);
      return <div key={m.name}>
        <div className="sbar-label">{m.name}<span id={'l-' + keyOf(m) + '-n'}>{fmt(sum(p))} parameters · width {m.C} · {hasMixer(m, stream, 0) ? 'feed-forward ' + Math.floor(m.C * f) : 'no channel mixer'}</span></div>
        <Grid id={'l-' + keyOf(m)} parts={layerKeys.map(([id, label, color]) => ({ id, label, color, n: p[id] }))} count={100} />
      </div>;
    })}</div>
    <ul className="hint">
      <li>The four matrices control what to read, where to write, what to write and the output projection.</li>
      <li>Decay controls forgetting. The in-context rate controls how strongly a new review overwrites memory.</li>
      <li>The gate scales the output. The value residual keeps a path to the first layer’s input.</li>
      <li>The channel mixer is a squared-ReLU feed-forward network.</li>
    </ul>
  </Tooltip>;
}

function Memory() {
  return <Tooltip><h2>What has to be remembered</h2>
    <p className="hint">Each grid represents one head’s state matrix in one layer. Totals include token-shift vectors at full precision. Eight-bit state uses a quarter of that space.</p>
    <div className="compare-pair">{pair.map(m => <div key={m.name} id={'mem-' + keyOf(m)}>
      <h3>{m.name} · {m.hd} × {m.hd} per head</h3>
      {m.streams.map(([s,n]) => {
        const bytes = streamBytes(m, s, n);
        return <div className="mem" key={s}>
          <div className="nm">per {s}<small>{n} × {m.H} heads</small></div>
          <div className="mats">{Array.from({ length: n }, (_, i) => <Fragment key={i}>
            {i > 0 && <span className="sep" />}{Array.from({ length: m.H }, (_, h) =>
              <span className="mat" key={h} style={{ '--fc': STREAM_COLORS[s] }}
                data-tip={`${s} · layer ${i+1} · head ${h+1} · ${kib(4*m.hd*m.hd)}`} />)}
          </Fragment>)}</div>
          <div className="kib">{kib(bytes)}<small>{fmt(bytes/4)} numbers</small></div>
        </div>;
      })}
    </div>)}</div>
    <h3>Hidden vector between layers</h3>
    {pair.map(m => <Fragment key={m.name}><div className="sbar-label">{m.name} · {m.C} channels in {m.H} heads</div>
      <div className="vec" id={'vec-' + keyOf(m)}>{Array.from({ length: m.C }, (_, i) =>
        <i key={i} style={{ '--fc': `var(--s${Math.floor(i / m.hd) + 1})` }} />)}</div>
    </Fragment>)}
  </Tooltip>;
}

function Rug({ id, values, correction, axis }: { id: string; values: number[]; correction?: boolean; axis: boolean }) {
  return <div className="rug" id={id}>{values.map((v, i) => <i key={i}
    style={{ left: pos(v) + '%', height: '100%', '--fc': correction ? 'var(--s2)' : 'var(--s1)' }}
    data-tip={(correction ? 'Correction ' : 'Stability ') + (i + 1) + ' · ' + human(v)} />)}
    {axis && ticks.map(([s,label], i) => <span key={s} className={'tick' + (i%2 ? '' : ' minor')} style={{ left: pos(s) + '%' }}>{label}</span>)}
  </div>;
}

function Heads() {
  return <Tooltip><h2>The output heads</h2>
    <p className="hint">Instant predicts the four grades. Curve predicts recall as a function of elapsed time. The first strip shows stability, the time to reach 90% recall. A second strip marks correction points where used.</p>
    {[alex, small, older].map(m => {
      const id = 'rug-' + (m === older ? 'iter36' : keyOf(m));
      const values = m.gru ? Array.from({ length: m.gru }, (_, i) => 3600 * (365*24) ** (i / (m.curves-1))) : space(m.curves, 0.1, 22);
      return <Fragment key={m.name}>
        <div className="sbar-label">{m.full}<span>{m.curves} {m.gru ? 'learned curves' : 'basis curves'} · {m.points} correction points · width {m.headMult*m.C}</span></div>
        <Rug id={id + '-s'} values={values} axis={!m.points} />
        {m.points > 0 && <Rug id={id + '-p'} values={space(m.points, 0.5, 21)} correction axis />}
      </Fragment>;
    })}
    <p className="explain-box">Small predicts weight, stability and decay per review. Its ticks show the initial values from one hour to one year.
      The older 32-channel snapshot (iter36) has {fmt(older.total)} parameters including a {fmt(older.headMult*older.C*(older.C+1+older.points)+older.points)}-parameter correction head.</p>
  </Tooltip>;
}

export function ModelExplorer() {
  return <div className="architecture"><Sections before={<Summary />} panels={[
    { id: 'results', label: 'Comparison', content: <Scores /> },
    { id: 'inputs', label: 'Inputs', content: <Inputs /> },
    { id: 'pipeline', label: 'Streams', content: <Tooltip>
      <h2>From review to prediction</h2>
      <p className="hint">Read downwards. Each stream groups reviews by a different ID. Bar width shows hidden channels, segments show heads and narrow bars below them show channel mixers.</p>
      <div id="pipe" className="pipe">{pair.map(m => <Pipeline key={m.name} m={m} />)}</div>
    </Tooltip> },
    { id: 'parameters', label: 'Parameters', content: <Parameters /> },
    { id: 'layer', label: 'Layer', content: <Layer /> },
    { id: 'memory', label: 'Memory', content: <Memory /> },
    { id: 'heads', label: 'Output heads', content: <Heads /> },
    { id: 'side', label: 'Side by side', content: <>
      <h2>Side by side</h2><div className="table-wrap"><table className="plain" id="ctable">
        <thead><tr><th>Property</th><th className="r">Alex</th><th className="r">Small</th></tr></thead>
        <tbody>{comparison.map(([title,...values]) => <tr key={title}><td>{title}</td>{values.map((v,i) => <td key={i} className="r">{v}</td>)}</tr>)}</tbody>
      </table></div>
      <p className="muted">Counts follow the <a href="https://github.com/JSchoreels/anki-rwkv/blob/main/factory-ui/src/architecture.ts">architecture configurations</a> for Alex’s original reference (3effecc) and the distilled Small preset (w64).</p>
    </> },
  ]} /></div>;
}
