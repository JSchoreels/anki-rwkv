import type { Head, MitBlock, MitModel, MitScore } from './types';

const HEAD = { curve: 'RWKV-Curve', instant: 'RWKV-Instant' };
const GROUP = { test: 'Campaign donors', public: 'Public dataset users' };
const loss = (n?: number | null) => n == null ? '–' : n.toFixed(4);
const signed = (n: number, digits = 3) => (n > 0 ? '+' : n < 0 ? '−' : '') + Math.abs(n).toFixed(digits) + '%';
const epochs = (n: number) => n + (n === 1 ? ' epoch' : ' epochs');

function duration(hours: number) {
  const minutes = Math.round(hours * 60), days = Math.floor(minutes / 1440), h = Math.floor(minutes % 1440 / 60);
  return !minutes ? '–' : days ? `${days} d ${h} h` : h ? `${h} h ${minutes % 60} min` : `${minutes} min`;
}

function Change({ row }: { row: MitScore }) {
  if (row.change == null) return <>–</>;
  // Green or red only when the 95% interval leaves zero out.
  const sure = row.ci && row.ci[0] * row.ci[1] > 0;
  return <span className={sure ? row.change < 0 ? 'gain' : 'cost' : undefined}
    title={row.ci ? `95% interval ${signed(row.ci[0])} to ${signed(row.ci[1])}` : undefined}>{signed(row.change)}</span>;
}

function Status({ m }: { m: MitModel }) {
  if (m.state === 'done') return <span className="tag done">Done</span>;
  if (!m.live) return <span className="tag">{m.epochs ? 'Between two steps' : 'Not started'}</span>;
  return <div className="mit-live">
    <b>{m.live.label} · {m.live.pct.toFixed(0)}%</b>
    <div className="bar" role="progressbar" aria-label={`MIT ${m.size}, ${m.live.label}`} aria-valuemin={0} aria-valuemax={100}
      aria-valuenow={Math.round(m.live.pct)}><i style={{ width: m.live.pct + '%' }} /></div>
    <span className="hint">{m.live.rev_s.toLocaleString('en-US')} reviews/s · ends about {m.live.eta}</span>
  </div>;
}

function Scores({ rows, id, first }: { rows: MitScore[]; id: string; first: string }) {
  return <div className="table-wrap free"><table className="mini" id={id}>
    <thead><tr>{[first, 'Tested on', 'MIT', 'Anki', 'Change'].map((h, i) => <th scope="col" className={i > 1 ? 'n' : undefined} key={h}>{h}</th>)}</tr></thead>
    <tbody>{rows.map((r, i) => {
      const same = rows[i - 1]?.size === r.size && rows[i - 1]?.head === r.head;
      return <tr key={[r.size, r.head, r.group].join()} className={same ? undefined : 'mit-first'}>
        <th scope="row">{same ? <span className="sr-only">{r.size}, {HEAD[r.head]}</span> : <><b>{r.size}</b>, {HEAD[r.head]}</>}</th>
        <td>{r.users} {r.group ? GROUP[r.group].toLowerCase() : 'donors'}</td>
        <td className="n">{loss(r.mit)}</td><td className="n">{loss(r.anki)}</td><td className="n"><Change row={r} /></td>
      </tr>;
    })}</tbody>
  </table></div>;
}

export function MitModels({ data }: { data: MitBlock }) {
  const training = data.models.find(m => m.state !== 'done');
  const cell = (v?: [number, number]) => (['curve', 'instant'] as Head[]).map((h, i) => <td className="n" key={h}>{loss(v?.[i])}</td>);
  return <>
    <div className="panel-head row">
      <h2>MIT models, next to their Anki versions</h2>
      <p className="hint">LogLoss · lower is better</p>
    </div>
    <p>MIT models are trained only on reviews donated to the <a href="donations.html">data campaign</a>. Anki models are the ones in the app today, trained on the public dataset.</p>
    <h3>Training</h3>
    <div className="table-wrap free"><table className="mini" id="mit-training">
      <thead><tr>{['Model', 'Status', 'Full epochs', 'Cooldown', 'Separate RWKV-Instant model', 'Start', 'End or ETA', 'Training time'].map(h => <th scope="col" key={h}>{h}</th>)}</tr></thead>
      <tbody>{data.models.map(m => <tr key={m.size} className="mit-first">
        <th scope="row"><b>MIT {m.size}</b> <span className="id">({m.id})</span></th>
        <td><Status m={m} /></td>
        <td>{m.state === 'done' ? m.epochs : `${m.epochs} of ${m.planned}`}{m.note && <span className="hint">, {m.note}</span>}</td>
        <td>{m.cooldown ? `${epochs(m.cooldown)}, from epoch ${m.cooldown_from}` : 'Not started'}</td>
        <td>{m.instant[0] ? `${epochs(m.instant[0])} + ${m.instant[1]} of cooldown` : 'Not started'}</td>
        <td className="mit-when">{m.start ?? '–'}</td>
        <td className="mit-when">{m.end ?? (m.eta ? <>about {m.eta}<span className="hint">epoch {m.planned}</span></> : '–')}</td>
        <td className="mit-when">{duration(m.hours)}{m.state === 'training' && <span className="hint">so far</span>}</td>
      </tr>)}</tbody>
    </table></div>
    <p className="hint">Brussels time. Training time counts the GPU hours spent on training only: no pauses, scoring, or work lost to a crash. The ETA covers the planned full epochs, not the cooldown.</p>
    <h3>Accuracy of the finished models</h3>
    <p className="hint">Minus means the MIT model is better. Colour marks a difference that is clear of chance. No model was trained on these users.</p>
    <Scores rows={data.accuracy} id="mit-accuracy" first="Model" />
    {training && <>
      <h3>MIT {training.size}, still training</h3>
      {data.interim.length > 0 ? <>
        <p className="hint">After epoch {data.interim[0].epoch}, on the 300 donors used to follow the training. It has had no cooldown yet. That step lowered LogLoss by about 1% for MIT Tiny and MIT Small, so expect MIT Big to look worse than it will end up.</p>
        <Scores rows={data.interim} id="mit-interim" first="Model" />
      </> : <p>Its first scores arrive when epoch 1 ends.</p>}
    </>}
    <details open={!!training && data.interim.length > 0}>
      <summary>Every epoch, side by side</summary>
      <p className="hint">On the same 300 donors, before the cooldown. Each epoch reads all the training reviews once.</p>
      <div className="table-wrap free"><table className="mini" id="mit-epochs">
        <thead>
          <tr><th scope="col" rowSpan={2}>Epoch</th>{data.models.map(m => <th scope="colgroup" colSpan={2} className="n" key={m.size}>MIT {m.size}</th>)}</tr>
          <tr>{data.models.flatMap(m => (['Curve', 'Instant']).map(h => <th scope="col" className="n" key={m.size + h}>{h}</th>))}</tr>
        </thead>
        <tbody>{data.epochs.map(e => <tr key={e.epoch}><th scope="row">{e.epoch}</th>{data.models.map(m => cell(e[m.size]))}</tr>)}</tbody>
      </table></div>
    </details>
  </>;
}
