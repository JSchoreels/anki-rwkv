import { useState } from 'react';
import { fmt, Load, readText } from './resource';
import { Sections } from './Sections';

type Scores = Partial<Record<'LogLoss' | 'RMSE(bins)' | 'AUC', { weighted: number }>>;
const metrics = ['LogLoss', 'RMSE(bins)', 'AUC'] as const;
interface Evaluation {
  users_done: number; users_total?: number; finished_utc: string | null;
  instant?: Scores; log_loss?: number; rmse_bins?: number;
  final_test?: { users: number; ahead?: Scores; instant?: Scores };
  auc?: number; set?: string; users?: number;
}
interface Epoch { epoch: number; users_done: number; finished_utc: string | null; evaluation: Evaluation | null }
export interface Training {
  model: string; mock: boolean; status: string; epochs: Epoch[]; training_users: number;
  evaluation_users: number; slice_percent: number; epochs_planned: number; started_utc: string; updated_utc: string;
  estimates: {epoch_seconds: number; evaluation_seconds: number; quick_evaluation_seconds?: number};
  evaluate_after_epochs: number[]; training_reviews_per_epoch: number; reviews_per_second?: number;
  metric_note?: string; checkpoints?: string;
}
const pct = (a: number,b: number) => b ? (100 * a/b).toFixed(1)+'%' : '–';
const time = (iso: string) => new Date(iso).toLocaleString(undefined, { dateStyle:'medium', timeStyle:'short' });
const dur = (seconds: number) => Math.floor(Math.round(seconds/60)/60)+' h '+Math.round(seconds/60)%60+' min';

function demoState(base: Training, kind: string) {
  const d = structuredClone(base);
  const n = d.training_users, E = d.epochs_planned;
  const start = Date.parse(d.started_utc), perEpoch = d.estimates.epoch_seconds, evalS = d.estimates.evaluation_seconds;
  const at = (e: number, frac: number) => new Date(start + (e - 1 + frac) * perEpoch * 1000).toISOString();
  d.epochs = [];
  if (kind === 'progress') {
    d.status = 'training';
    for (let e = 1; e <= E; e++) d.epochs.push({ epoch: e, users_done: e < 3 ? n : e === 3 ? 3150 : 0, finished_utc: e < 3 ? at(e, 1) : null, evaluation: null });
    d.updated_utc = at(3, 3150 / n);
  } else {
    d.status = kind === 'done' ? 'finished' : 'evaluating';
    for (let e = 1; e <= E; e++) d.epochs.push({ epoch: e, users_done: n, finished_utc: at(e, 1), evaluation: null });
    const last = d.epochs[E - 1];
    last.evaluation = kind === 'done'
      ? { users_done: d.evaluation_users, finished_utc: new Date(Date.parse(at(E, 1)) + evalS * 1000).toISOString(), log_loss: 0.3342, rmse_bins: 0.0418, auc: 0.7316 }
      : { users_done: 1240, finished_utc: null };
    d.updated_utc = kind === 'done' ? last.evaluation.finished_utc! : new Date(Date.parse(at(E, 1)) + evalS * 620).toISOString();
  }
  return d;
}

function Slices({ count, total, done, label, evaluation = false }: {
  count: number; total: number; done: number; label: string; evaluation?: boolean;
}) {
  const size = total/count;
  return <div className={'cells ' + (evaluation ? 'eval' : 'train')} style={{gridTemplateColumns: `repeat(${count}, 1fr)`}}>
    {Array.from({ length: count }, (_,i) => {
      const covered = Math.max(0, Math.min(size,done - i * size));
      const state = covered >= size ? (evaluation ? 'evaluated' : 'trained') : covered ? 'active' : '';
      return <div key={i} className={'cell ' + state} style={{'--fill': pct(covered,size)}}
        title={`${label} · users ${fmt(i*size+1)}–${fmt((i+1)*size)} · ${fmt(covered)} done`} />;
    })}
  </div>;
}

export function Run({ base }: { base: Training }) {
  const [preview, setPreview] = useState('progress');
  const d = base.mock ? demoState(base, preview) : base;
  const n = d.training_users, E = d.epochs_planned, slice = d.slice_percent || 5;
  const trainSlices = Math.round(80/slice), evalSlices = Math.round(20/slice);
  const done = d.epochs.reduce((s, e) => s + Math.min(e.users_done || 0, n), 0);
  const total = n * E;
  const current = d.epochs.find(e => (e.users_done || 0) < n) || d.epochs[E - 1];
  const ev = d.epochs.map(e => e.evaluation).filter(x => x != null);
  const lastEval = ev[ev.length - 1];
  const test = lastEval?.final_test;

  const status = ({ training: 'Training', evaluating: 'Evaluating', finished: 'Finished', failed: 'Stopped', waiting: 'Not started' } as Record<string,string>)[d.status] || d.status;
  const detail = d.status === 'training' ? `epoch ${current.epoch} of ${E}`
      : d.status === 'evaluating' ? `held-out users ${fmt(lastEval && lastEval.users_done)} of ${fmt((lastEval && lastEval.users_total) || d.evaluation_users)}`
      : d.status === 'finished' ? `${E} epochs, ${ev.length} evaluation${ev.length === 1 ? '' : 's'}` : '';
  // ETA: remaining user-epochs at the measured epoch time, plus the planned evaluation passes still to run.
  let remaining = (total - done) / n * d.estimates.epoch_seconds;
  const evalLeft = (d.evaluate_after_epochs || []).filter(e => { const r = d.epochs[e - 1]; return !(r && r.evaluation && r.evaluation.finished_utc); });
  const evalCost = (e: number) => e === E ? d.estimates.evaluation_seconds : (d.estimates.quick_evaluation_seconds || d.estimates.evaluation_seconds);
  remaining += evalLeft.reduce((s, e) => s + evalCost(e), 0);
  const evalRow = d.epochs.find(r => r.evaluation && !r.evaluation.finished_utc);
  if (d.status === 'evaluating' && evalRow?.evaluation) remaining -= (evalRow.evaluation.users_done / (evalRow.evaluation.users_total || d.evaluation_users)) * evalCost(evalRow.epoch);
  const finished = d.status === 'finished';
  const det = [
    ['Model / configuration', d.model],
    ['Users', `${fmt(n)} training, ${fmt(d.evaluation_users)} held-out (disjoint)`],
    ['Training reviews per epoch', fmt(d.training_reviews_per_epoch)],
    ['Epochs planned', `${E} (evaluation after epoch ${(d.evaluate_after_epochs || []).join(', ')})`],
    ['Estimated epoch time', dur(d.estimates.epoch_seconds)],
    ['Estimated evaluation time', dur(d.estimates.evaluation_seconds)],
    ['Started', time(d.started_utc)],
    ['Checkpoints', d.checkpoints || '–'],
  ];

  const cards = [
    ['status','Status',status,detail],
    ['progress','Training progress',pct(done,total),`${fmt(done)} of ${fmt(total)} user-epochs`],
    ['rps','Throughput',fmt(d.reviews_per_second),'reviews/s, training'],
    ['eta',finished ? 'Completed' : 'Estimated finish',finished ? 'Done' : d.status === 'failed' ? 'Stopped' :
      time(new Date(Date.parse(d.updated_utc)+remaining*1000).toISOString()),finished ? time(d.updated_utc) : dur(remaining)+' left'],
  ];
  return <Sections before={<>
    {base.mock && <div id="mock-bar" className="mock-bar"><strong>Sample data</strong>
      <label>Preview <select id="demo" value={preview} onChange={e=>setPreview(e.target.value)}>
        <option value="progress">Epoch 3 in progress</option><option value="evaluating">Evaluating</option><option value="done">Finished</option>
      </select></label></div>}
    <section className="cards" aria-label="Run status">{cards.map(([id,label,value,note]) =>
      <div key={id} className="card"><div className="k">{label}</div><div className="v" id={'c-'+id}>{value}</div><div className="s" id={'c-'+id+'-sub'}>{note}</div></div>)}</section>
  </>} panels={[
    { id: 'epochs', label: 'Epochs', content: <>
          <div className="panel-head row">
      <h2>Epochs</h2>
      <div className="legend" aria-label="Legend">
        <span className="key"><i className="sw trained"></i>Trained</span>
        <span className="key"><i className="sw active"></i>Training now</span>
        <span className="key"><i className="sw todo"></i>Not yet</span>
        <span className="key"><i className="sw evaluated"></i>Evaluated (held-out 20%)</span>
      </div>
    </div>
    <div className="grid-head" aria-hidden="true">
      <span></span><span className="gh-train">Training users (80%)</span><span className="gh-eval">Held-out (20%)</span><span className="gh-metrics">Held-out metrics</span>
    </div>

      <div className="rows" id="rows" role="list">{d.epochs.map(e => {
        const x = e.evaluation, users = x?.users_total || d.evaluation_users;
        const values = x?.instant ? metrics.map(k=>x.instant?.[k]?.weighted) : [x?.log_loss,x?.rmse_bins,x?.auc];
        return <div className="row" role="listitem" key={e.epoch}>
          <div className="lbl">Epoch {e.epoch}<small>{e.users_done>=n ? 'trained' : pct(e.users_done,n)}</small></div>
          <Slices count={trainSlices} total={n} done={e.users_done} label={'Epoch '+e.epoch} />
          <Slices count={evalSlices} total={users} done={x?.finished_utc ? users : x?.users_done ?? 0} label={x?.set ?? 'Held out'} evaluation />
          {x?.finished_utc ? <div className="metrics">{['LogLoss','RMSE (bins)','AUC'].map((key,i)=>
            <div className="m" key={key}><b>{values[i]?.toFixed(4) ?? '–'}</b><span>{key}</span></div>)}
            <div className="m set"><span>{x.set}{x.users ? ', '+fmt(x.users)+' users' : ''}</span></div></div>
            : <div className="metrics none">{x ? 'Evaluating '+pct(x.users_done,users) : d.evaluate_after_epochs?.includes(e.epoch) ? 'Evaluation planned' : 'Not evaluated'}</div>}
        </div>;
      })}</div>
      <p className="hint" id="rows-hint">{trainSlices} training slices of {fmt(n/trainSlices)} users per epoch. {lastEval?.instant ?
        'Instant metrics are review-weighted. Early epochs use quick validation and the last uses full validation.' : d.metric_note}</p>
      {test && <><h3>Final test · {fmt(test.users)} separate users</h3>
        <div className="table-wrap"><table id="final-test">
          <thead><tr><th>Head</th>{metrics.map(m => <th key={m}>{m}</th>)}</tr></thead>
          <tbody>{(['ahead', 'instant'] as const).map(head => test[head] && <tr key={head}>
            <th scope="row">{head === 'ahead' ? 'Curve' : 'Instant'}</th>
            {metrics.map(m => <td key={m}>{test[head]?.[m]?.weighted.toFixed(4) ?? '–'}</td>)}
          </tr>)}</tbody>
        </table></div></>}
    </> },
    { id: 'run-details', label: 'Run details', content: <>
      <h2>Run details</h2>
          <p className="hint">This run has no end-of-run cool-down. A 0.25-epoch <code>one_minus_sin</code> decay of the learning rate at the end of full runs (accuracy experiment A08) was settled afterwards and is now the default (merged to main as <code>73f0d53</code>); it gave a small, consistent LogLoss gain on 1,000 screen users.</p>

      <div className="table-wrap"><table id="details"><tbody>{det.map(([k,v])=><tr key={k}><td>{k}</td><td>{v}</td></tr>)}</tbody></table></div>
      <p className="hint" id="updated">Updated {time(d.updated_utc)} · <a href="data/train-8k.json">Training snapshot</a></p>
    </> }
  ]} />;
}

export async function readRun(signal: AbortSignal): Promise<Training> {
  const d = JSON.parse(await readText('train-8k.json', signal));
  if (!Array.isArray(d?.epochs) || !d.estimates || !d.training_users) throw new Error('Invalid run');
  return d;
}
export const active = (d: Training) => !d.mock && ['training','waiting','evaluating'].includes(d.status);
export function TrainingRun() {
  return <Load read={readRun} label="training snapshot" refresh={active}>{base=><Run base={base} />}</Load>;
}
