import './comparison.css';
import type { Benchmark, Head, Headline, Snapshot } from './types';
import { Charts } from './Charts';
import { Tag } from './ui';

const formats: Record<string, string> = {
  'w8+s8': '8-bit weights and 8-bit card/note state (w8+s8). The app runs the big model with full-precision weights and 8-bit state. 8-bit weights change its LogLoss by ≤ 0.01%',
  fp32: 'none, full precision (fp32)',
};

function Difference({ row, reference, head }: { row: Benchmark; reference?: Benchmark; head: Head }) {
  const value = row[head], base = reference?.[head];
  const delta = row[head === 'curve' ? 'curve_pct' : 'instant_pct']
    ?? (value != null && base ? (value / base - 1) * 100 : null);
  if (row.ref || delta == null) return <td className="n">–</td>;
  return <td className={'n ' + (delta <= 0.25 ? 'good' : delta <= 0.5 ? 'mid' : 'far')}>
    {delta > 0 ? '+' : ''}{delta.toFixed(2)}%
  </td>;
}

export function Comparison({ rows, excluded }: { rows: Benchmark[]; excluded: boolean }) {
  const ordered = [...rows.filter(r => r.ref), ...rows.filter(r => !r.ref)];
  const reference = rows.find(row => row.ref);
  const dated = rows.some(row => row.date);
  const quant = [...new Set(rows.map(r => r.quant || ''))];
  const num = (n: number | null) => n == null ? '–' : n.toFixed(n < 0.4 ? 5 : 4);
  return <div className="cmp">
    <table><thead><tr>
      <th>Variant</th><th className="n">Curve</th><th className="n">Instant</th>
      {!excluded && <><th className="n">Δ curve</th><th className="n">Δ instant</th></>}
      {quant.length > 1 && <th className="n">Quant.</th>}
      <th className="n">Eval</th>{dated && <th className="n">Date</th>}
    </tr></thead>
    <tbody>{ordered.map((r, i) => <tr key={i} className={r.leak ? 'leak' : r.ref ? 'ref' : i === (reference ? 1 : 0) ? 'top' : ''}>
      <td>{excluded ? r.variant.replace(/^Best: /, '') : r.variant}
        {r.leak && <> <Tag value="leak" label="leak inputs" /></>}
        {r.ships && <> {r.ships_href
          ? <a className={'tag ship' + (r.ships_pending ? ' pending' : '')} href={r.ships_href}>{r.ships}</a>
          : <Tag value="ship" label={r.ships} />}</>}
        {r.note && <div className="vnote">{r.note}</div>}
      </td>
      <td className="n">{num(r.curve)}</td><td className="n">{num(r.instant)}</td>
      {!excluded && <><Difference row={r} reference={reference} head="curve" />
        <Difference row={r} reference={reference} head="instant" /></>}
      {quant.length > 1 && <td className="n">{r.quant || '–'}</td>}
      <td className="n ev">{r.eval}</td>{dated && <td className="n ev">{r.date}</td>}
    </tr>)}</tbody></table>
    {quant.length === 1 && quant[0] && <div className="foot">All rows use {formats[quant[0]] || quant[0]}.</div>}
  </div>;
}

function Cards({ id, entries, excluded = false }: { id: string; entries: Headline[]; excluded?: boolean }) {
  return <div className="cards hl" id={id}>{entries.map((h, i) =>
    <div key={i} className={'card' + (h.big ? ' big' : '') + (h.compare ? ' wide' : '')}>
      <div className="k">{h.k} <Tag value={h.track} /></div>
      {!excluded && <div className="v">{h.v}</div>}
      {h.compare ? <Comparison rows={h.compare} excluded={excluded} /> : <div className="s">{h.s}</div>}
      {h.link && <div className="s"><a href={h.link.href}>{h.link.text}</a></div>}
    </div>)}</div>;
}

export function Benchmarks({ data }: { data: Snapshot }) {
  const matched = data.headline.filter(h => h.compare && !h.compare.some(r => r.leak));
  const excluded = data.headline.filter(h => h.compare?.some(r => r.leak));
  return <>
    <h3>Matched comparison · 716 users</h3>
    <p className="hint">Compare models within this table. They used the same 28,053,335 reviews, show-time inputs and 8-bit weights and state. The earlier benchmark scored individual models. Current leaders uses the corrected Big curve and the Tiny blend. Availability labels refer to the original evaluation.</p>
    <p className="hint"><a href="https://github.com/JSchoreels/anki-rwkv/blob/3965efb27d5af447debdbcc0074dbef0d2ae1312/artifacts/small-model/best-rescore/best-table.md">Matched benchmark report</a> · <a href="https://github.com/JSchoreels/anki-rwkv/tree/f62a13a33b4b74ec85502f138db84e6753426961/artifacts/small-model/sm188">Big Instant-Only evaluation (SM188)</a></p>
    <Cards id="headline-cards" entries={matched} />
    <h3>Earlier training measurements</h3>
    <p className="hint">These describe specific training runs. The epoch chart uses a separate 458-user set.</p>
    <Cards id="training-cards" entries={data.headline.filter(h => !h.compare)} />
    <div id="past-charts"><Charts data={data} archive /></div>
    {excluded.length > 0 && <div id="excluded-benchmarks">
      <h3>Excluded from model rankings · input leakage</h3>
      <p className="hint">These older tests used deleted-card information unavailable at prediction time. Keep these scores for the historical record only. They cannot establish which model predicts better.</p>
      <Cards id="excluded-cards" entries={excluded} excluded />
    </div>}
  </>;
}
