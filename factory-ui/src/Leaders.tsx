import { useState } from 'react';
import { rankModels } from './data';
import { Availability, checkpointStatus, ForkHistory, ForkStatus, forkStatus } from './ForkStatus';
import type { Comparison, Head, Leaders, Pair, Size } from './types';

const heads = ['instant', 'curve'] as const;
const label = { curve: 'Curve', instant: 'Instant' };
const selected = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });

function change({ change, ci }: Comparison) {
  const pct = (n: number) => (n > 0 ? '+' : '') + n.toFixed(3).replace('-', '−') + '%';
  return `${pct(change)} (${ci.map(pct).join(' to ')})`;
}

export function CurrentLeaders({ data }: { data?: Leaders }) {
  if (!data) return <p id="leader-note">Family scores are unavailable in this snapshot.</p>;
  const { rows, smallVsBig: gap, tinyWeights, ranking, fork } = data;
  const best = (head: Head) => rows.reduce((a, b) => a[head].optional < b[head].optional ? a : b).size;
  const close = gap.ci[0] <= 0 && gap.ci[1] >= 0 && best('instant') !== 'Tiny';
  const base = 'https://github.com/JSchoreels/anki/blob/' + fork;
  const family = rows.map(pair => ({ pair, status: forkStatus(pair, tinyWeights[1]) }));
  function model(pair: Pair, head: Head) {
    const id = pair.optional[head === 'curve' ? 0 : 1];
    const trial = id.toUpperCase().match(/^SM\d+/)?.[0];
    const match = ranking?.find(r => r.id === trial && r.size === pair.size && (r.curve === null) === (head === 'instant'));
    return `${match?.name || label[head]} (${id})`;
  }
  return <>
    <div className="panel-head row">
      <h2><span className="ordinal">1.</span> Current leaders</h2>
      <p className="hint" id="leader-pool">{data.users} of {data.pool} users · {data.reviews.toLocaleString('en-US')} reviews · lower LogLoss is better</p>
    </div>
    <p id="leader-note">{best('curve')} has the lowest Curve loss. {close
      ? 'Big and Small are too close to call on Instant.' : best('instant') + ' has the lowest Instant loss.'}</p>
    <div className="leader-list" id="leader-list">{family.map(({ pair, status }) =>
      <article className="leader" key={pair.size}>
        <h3>{pair.size} <span>{pair.format}</span></h3>
        <dl>
          <div><dt>Curve</dt><dd>{pair.curve.optional.toFixed(6)}<span>{model(pair, 'curve')}</span></dd></div>
          <div><dt>Instant{pair.size === 'Tiny' && ' blend'}</dt><dd>{pair.instant.optional.toFixed(6)}<span>{model(pair, 'instant')}</span></dd></div>
        </dl>
        <ForkStatus status={status} />
      </article>
    )}</div>
    <details>
      <summary>Model selection, scoring and 95% confidence intervals</summary>
      <div id="leader-method">
        <p>Default means the pair Anki loads for that size in two-model mode. Tiny <a href={base + '/rslib/src/rwkv/runtime.rs'}>blends both predictions</a> with {Math.round(tinyWeights[1] * 100)}% weight on Instant-Only.</p>
        {family.map(({ pair, status }) => <ForkHistory key={pair.size} size={pair.size} status={status} />)}
        <p>The <a href="https://github.com/JSchoreels/anki-rwkv/blob/main/scripts/factory_leaders.py">benchmark</a> uses the same users and show-time inputs. Big uses reference int8 state and the corrected app curve. Small uses F6 and Tiny uses T24.</p>
        <p>Changes from the <a href={base + '/qt/aqt/rwkv_model.py'}>earlier Anki defaults</a>, with 95% intervals from 2,000 paired user bootstrap samples</p>
        <ul>{rows.map(pair => <li key={pair.size}><b>{pair.size}</b> ({pair.default.join(' + ')}) · Curve {change(pair.curve)} · Instant {change(pair.instant)}</li>)}
          <li><b>Small vs Big</b> · Instant {change(gap)}</li>
        </ul>
      </div>
    </details>
  </>;
}

function Gap({ value }: { value: number | null }) {
  if (value === null) return <>—</>;
  const rounded = Number(value.toFixed(3));
  const sign = rounded > 0 ? '+' : rounded < 0 ? '−' : '';
  return <span className={rounded < 0 ? 'gain' : rounded > 0 ? 'cost' : 'equal'}>
    {sign}{Math.abs(rounded).toFixed(3)} pp
  </span>;
}

export function Leaderboard({ data }: { data: Leaders }) {
  const [metric, setMetric] = useState<Head>('instant');
  const [size, setSize] = useState<Size | ''>('');
  const [pendingOnly, setPendingOnly] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const { rows, baseline } = rankModels(data.ranking, metric, size);
  const ranked = rows.map((row, i) => ({ ...row, rank: i + 1, status: checkpointStatus(row) }));
  const pending = ranked.filter(row => row.status?.state === 'pending');
  const visible = pendingOnly ? pending : expanded ? ranked : ranked.slice(0, 5);
  return <>
    <div className="panel-head row">
      <h2>Recent leaderboard</h2>
      <div className="rank-controls">
        <div className="filters" role="group" aria-label="Rank models by LogLoss">
          {heads.map(head => <button key={head} className="chip" data-head={head}
            aria-pressed={metric === head} onClick={() => { setMetric(head); setExpanded(false); }}>
            {label[head]}
          </button>)}
        </div>
        <select id="rank-size" className="btn" aria-label="Filter leaderboard by model size" value={size}
          onChange={event => { setSize(event.target.value as Size | ''); setExpanded(false); }}>
          <option value="">All sizes</option><option>Big</option><option>Small</option><option>Tiny</option>
        </select>
        <button id="rank-pending" className="chip" aria-pressed={pendingOnly} aria-controls="ranking"
          onClick={() => setPendingOnly(!pendingOnly)}>Not yet integrated ({pending.length})</button>
      </div>
    </div>
    <p className="hint" id="rank-scope">{label[metric]} · {data.users} matched users · 8-bit weights and state · individual models without blending. Lower is better.</p>
    <table id="ranking" aria-label="Recent models by LogLoss" aria-describedby="rank-scope rank-key">
      <thead><tr>{['Rank', 'Model', 'Selected', 'Anki fork', 'LogLoss', 'vs size best', 'vs Big two-head'].map(h =>
        <th scope="col" key={h}>{h}</th>)}</tr></thead>
      <tbody>{visible.map(row => <tr key={`${row.id}-${row.size}-${row.curve == null}`} className={row.rank === 1 ? 'rank-one' : undefined}>
        <td className="rank">{row.rank}</td>
        <th scope="row">{row.size} {row.curve === null ? 'Instant-Only' : 'two-head'} <small>{row.name} ({row.id})</small></th>
        <td className="selected"><time dateTime={row.date}>{selected.format(new Date(row.date))}</time></td>
        <td className="rank-fork"><Availability status={row.status} /></td>
        <td className="loss" data-label="LogLoss">{row.loss.toFixed(6)}</td>
        <td data-label="vs size best"><Gap value={row.vsSize} /></td>
        <td data-label="vs Big two-head"><Gap value={row.vsBig} /></td>
      </tr>)}</tbody>
    </table>
    {!visible.length && <p>No models match these filters.</p>}
    <p className="hint" id="rank-key">{baseline
      ? `Big two-head (${baseline.id}) sets 100% at ${baseline.loss.toFixed(6)} LogLoss. Both gaps use percentage points (pp) on this scale. Negative means lower loss. Size best compares within Big, Small or Tiny.`
      : 'The Big two-head reference is unavailable for this metric. Gaps are unavailable.'}</p>
    <div className="panel-head row">
      <span className="hint" id="rank-count" aria-live="polite">{visible.length} of {rows.length} models · {pendingOnly ? 'original ranks preserved' : 'ranked by point estimate'}</span>
      {!pendingOnly && rows.length > 5 && <button id="rank-more" className="btn" aria-expanded={expanded}
        aria-controls="ranking" onClick={() => setExpanded(!expanded)}>
        {expanded ? 'Show top 5' : 'Show all ' + rows.length}
      </button>}
    </div>
  </>;
}
