import { Fragment } from 'react';
import { Name, Tag } from './ui';
import type { Family, GenerationRow, Head, Interval, Size, Variant } from './types';

const heads = ['curve', 'instant'] as const;
const label = { curve: 'Curve', instant: 'Instant' };

function signed(n: number, precision: number) {
  return (n > 0 ? '+' : n < 0 ? '−' : '') + Math.abs(n).toFixed(precision);
}

function Delta({ value, reference, size = false }: { value: number; reference: number; size?: boolean }) {
  const change = (value / reference - 1) * 100;
  const color = size ? (change < 0 ? 'good' : change > 0 ? 'bad' : 'flat')
    : change <= 0.25 ? 'good' : change <= 0.5 ? 'mid' : 'bad';
  return <span className={'d ' + color}>{signed(change, Math.abs(change) >= 10 ? 1 : 2)}%</span>;
}

function Scores({ row, head, big, small }: { row: Variant; head: Head; big: Variant; small?: Variant }) {
  const value = row[head], base = big[head];
  if (value == null) return <span className="id">{row.variant === 'Instant-Only' ? 'not trained' : 'not scored yet'}</span>;
  return <><b>{value.toFixed(5)}</b>
    <div>{row === big ? <span className="d ref">reference</span>
      : base != null && <Delta value={value} reference={base} />}</div>
    {row.size === 'Tiny' && small?.[head] != null && <div className="vs">
      <Delta value={value} reference={small[head]} /> <span className="id">vs Small</span>
    </div>}
  </>;
}

function IntervalChange({ change, users }: { change?: Interval; users?: string }) {
  if (!change) return <>–</>;
  const [delta, lo, hi] = change;
  const color = hi < 0 && delta <= -0.05 ? 'good' : lo > 0 ? 'bad' : 'flat';
  return <>
    <span className={'d ' + color}>{signed(delta, 3)}%</span>
    <div className="vs"><span className="id">[{signed(lo, 3)}, {signed(hi, 3)}]</span></div>
    {users && <div className="vs"><span className="id">{users} users</span></div>}
  </>;
}

function Candidate({ row }: { row: GenerationRow }) {
  return row.cur ? <><Name title={row.cur.name} id={row.cur.id} />
    {row.cur.go && <> <Tag value="fam-done" label={'go ' + row.cur.go} /></>}</> : <span className="id">{row.why}</span>;
}

function GenerationScores({ row, head, mobile = false }: { row: GenerationRow; head: Head; mobile?: boolean }) {
  const untrained = head === 'curve' && row.variant === 'Instant-Only';
  const prev = untrained ? <span className="id">not trained</span> : <b>{row.prev[head]?.toFixed(5) ?? '–'}</b>;
  const next = !untrained && (row.cur ? <b>{row.cur[head]?.toFixed(5) ?? '–'}</b> : <span className="id">unchanged</span>);
  const delta = !untrained && row.cur && <IntervalChange
    change={head === 'curve' ? row.d_curve : row.d_instant} users={head === 'curve' ? row.bw_curve : row.bw_instant} />;
  if (mobile) return untrained ? null : <div><b>{label[head]}</b> {prev} → {next} {delta}</div>;
  return <><td className="num sep">{prev}</td><td className="num">{next}</td><td className="num">{delta}</td></>;
}

function Generations({ gen }: { gen: NonNullable<Family['gen']> }) {
  return <div id="gen-wrap">
    <h3 id="gen-title">{gen.title}</h3>
    <p className="hint" id="gen-eval">Previous = {gen.prev}. Current = {gen.cur}. {gen.eval}.</p>
    <div className="table-wrap free tablewrap-sm">
      <table className="sm-table fam" id="family-gen">
        <thead><tr>
          <th rowSpan={2}>Size</th><th rowSpan={2}>Variant</th><th rowSpan={2}>Previous (11-13 release)</th><th rowSpan={2}>Current candidate</th>
          <th className="grp sep" colSpan={3}>Curve LogLoss</th><th className="grp sep" colSpan={3}>Instant LogLoss</th><th className="grp sep" colSpan={2}>Answer-time head</th>
        </tr><tr>
          {heads.map(head => <Fragment key={head}><th className="sep">previous</th><th>current</th><th>change</th></Fragment>)}
          <th className="sep">previous</th><th>current</th>
        </tr></thead>
        <tbody>{gen.rows.map((r, i) => <tr key={i} className={gen.rows[i-1]?.size !== r.size ? 'grp' : undefined}>
          <td className="size">{r.size}</td><td className="v"><b>{r.variant}</b></td>
          <td><Name title={r.prev.name} id={r.prev.id} /></td><td><Candidate row={r} /></td>
          {heads.map(head => <GenerationScores row={r} head={head} key={head} />)}
          <td className="sep">{r.time_prev}</td><td>{r.time_cur}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <div className="cardlist" id="gen-cards">{gen.rows.map((r, i) => <article className="card" key={i}>
      <div className="k"><b>{r.size} {r.variant}</b></div>
      <div className="fld"><b>Previous</b><Name title={r.prev.name} id={r.prev.id} /></div>
      <div className="fld"><b>Current</b><Candidate row={r} /></div>
      {heads.map(head => <GenerationScores row={r} head={head} key={head} mobile />)}
      <div className="fld"><b>Answer time</b>{r.time_prev} → {r.time_cur}</div>
    </article>)}</div>
    <p className="hint" id="gen-note">{gen.note}.</p>
  </div>;
}

export function FamilyHistory({ family }: { family: Family }) {
  const find = (size: Size, variant = 'Two-head') => family.rows.find(r => r.size === size && r.variant === variant);
  const big = find('Big');
  if (!big) return <p>Historical reference unavailable.</p>;
  const sizes = [...new Set(family.rows.map(r => r.size))];
  const uses = new Map(family.rows.map(r => [r.variant, r.use]));
  const status: Record<string, string> = { done: 'ready', running: 'training', queued: 'queued' };
  function footprint(size: Size, field: 'mem_b' | 'params') {
    const value = find(size)?.[field], small = find('Small')?.[field];
    if (value == null || !big) return <>–</>;
    return <>{value.toLocaleString('en-US')}{field === 'mem_b' && ' B'}
      <div>{size === 'Big' ? <span className="d ref">reference</span>
        : <Delta value={value} reference={big[field]} size />}</div>
      {size === 'Tiny' && small != null && <div className="vs">
        <Delta value={value} reference={small} size /> <span className="id">vs Small</span></div>}
    </>;
  }
  return <>
    <p className="hint">This archive records the November release candidates. The current Anki defaults may differ.</p>
    <p className="hint" id="family-eval">{family.eval}. Each percentage compares with Big two-head ({big.id}). Tiny also shows changes from Small.
      Lower LogLoss is better. <span className="d good">≤ +0.25%</span>, <span className="d mid">+0.25 to +0.50%</span>, <span className="d bad">above +0.50%</span>. Negative parameter and memory changes are savings.</p>
    <div className="table-wrap free tablewrap-sm"><table className="sm-table fam" id="family">
      <thead><tr>{['Size','Parameters','Memory per card + note','Variant','Model','Curve','Instant','Status','ETA'].map(h => <th key={h}>{h}</th>)}</tr></thead>
      <tbody>{sizes.map(size => {
        const rows = family.rows.filter(row => row.size === size);
        return rows.map((r, i) => <tr key={size + r.variant} className={i === 0 ? 'grp' : undefined}>
          {i === 0 && <><td className="size" rowSpan={rows.length}>{size}</td>
            <td className="num" rowSpan={rows.length}>{footprint(size, 'params')}</td>
            <td className="num" rowSpan={rows.length}>{footprint(size, 'mem_b')}</td></>}
          <td className="v"><b>{r.variant}</b></td><td><b>{r.id}</b></td>
          {heads.map(head => <td key={head} className="num"><Scores row={r} big={big} small={find('Small', r.variant)} head={head} /></td>)}
          <td className="m"><Tag value={'fam-' + r.state} label={status[r.state] ?? r.state} /></td>
          <td className="e">{r.eta ?? '–'}</td>
        </tr>);
      })}</tbody>
    </table></div>
    <div className="cardlist" id="family-cards">{sizes.map(size => <article className="card" key={size}>
      <div className="k"><b>{size}</b></div>
      <div className="fld"><b>Parameters</b>{footprint(size, 'params')}</div>
      <div className="fld"><b>Memory per card + note</b>{footprint(size, 'mem_b')}</div>
      {family.rows.filter(r => r.size === size).map(r => <div className="fld" key={r.variant}>
        <b>{r.variant} ({r.id})</b> <Tag value={'fam-' + r.state} label={status[r.state] ?? r.state} /> {r.eta}
        {heads.filter(h => r[h] != null).map(head => <div key={head}>
          {label[head]} <Scores row={r} big={big} small={find('Small', r.variant)} head={head} /></div>)}
      </div>)}
    </article>)}</div>
    <p className="hint" id="family-note">{[...uses].map(([variant, use]) =>
      <Fragment key={variant}><b>{variant}</b> {use}. </Fragment>)}Curve and Instant are show-time LogLoss. {family.note}</p>
    {family.gen && <Generations gen={family.gen} />}
  </>;
}
