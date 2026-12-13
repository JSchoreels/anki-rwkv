import { useState } from 'react';
import { Sections } from './Sections';
import type { Head } from './types';

// |R small - R big| percentiles in % of retrievability, the 8k model (SM55) vs the big model, 722 benchmark users, 30.1M reviews
const DATA = {
  curve:   { p50: 0.96, p90: 4.85, p95: 7.06, p99: 13.76 },
  instant: { p50: 0.74, p90: 4.30, p95: 6.17, p99: 11.00 },
};
const BANDS = ["--b1", "--b2", "--b3", "--b4", "--b5"];
const COUNTS = [50, 40, 5, 4, 1];
const f = (x: number) => x.toFixed(1);

function legendRows(d: typeof DATA.instant) {
  return [
    [50, `Retrievability difference less than ${f(d.p50)} pp`, "almost the same guess"],
    [40, `Retrievability difference ${f(d.p50)} pp to ${f(d.p90)} pp`, "small difference"],
    [5,  `Retrievability difference ${f(d.p90)} pp to ${f(d.p95)} pp`, "noticeable"],
    [4,  `Retrievability difference ${f(d.p95)} pp to ${f(d.p99)} pp`, "clear disagreement"],
    [1,  `Retrievability difference more than ${f(d.p99)} pp`, "the rare big differences"],
  ] as const;
}

export function ModelGap() {
  const [head, setHead] = useState<Head>('instant');
  const d = DATA[head];
  const position = (v: number) => (v - 60) * 2.5 + '%';
  return <Sections panels={[
    { id: 'p-dots', label: '100 reviews', content: <>
      <h2 id="h-dots">How often do the predictions differ?</h2>
      <div className="tabs" role="group" aria-label="Prediction type">
        {(['instant','curve'] as const).map(h=><button key={h} id={'t-'+h} aria-pressed={head===h} data-head={h}
          onClick={()=>setHead(h)}>{h === 'instant' ? 'Instant' : 'Curve'} prediction</button>)}
      </div>
      <div className="split">
        <div className="dots" id="dots" aria-hidden="true">
          {COUNTS.map((n,b)=>Array.from({ length:n },(_,i)=><i key={i} style={{ background: 'var('+BANDS[b]+')' }} />))}
        </div>
        <ul className="legend" id="legend" aria-live="polite">
          {legendRows(d).map(([n,what,word],b)=><li key={n}><i className="sw" style={{ background: 'var('+BANDS[b]+')' }}/>
            <div><b>{n} review{n===1?'':'s'}</b> · {what}<br/><span>{word}</span></div></li>)}
        </ul>
      </div>
      <p className="note">Each dot represents one review in a hundred. Predictions of 85% and 86% differ by one percentage point (pp).</p>
    </> },
    { id: 'p-ruler', label: '85% example', content: <>
      <h2 id="h-ruler">If Big predicts 85%, where might Small land?</h2>
      <div id="ruler" className="rows">
        {[d.p50,d.p90,d.p95,d.p99].map((gap,i)=><div className="rrow" key={i}>
          <div className="rlab"><b>{[50,90,95,99][i]} of 100</b><span>{f(85-gap)}–{f(85+gap)}%</span></div>
          <div className="track"><i className="bar" style={{ left:position(85-gap),right:'calc(100% - '+position(85+gap)+')',background:'var('+BANDS[i]+')' }} />
            <i className="mid" style={{left:position(85)}}/></div></div>)}
        <div className="rrow"><div/><div className="axis">{[60,70,80,90,100].map(v=><span key={v} style={{left:position(v)}}>{v}%</span>)}</div></div>
      </div>
      <p className="note" id="ruler-note">Half the {head} predictions were within {f(d.p50)} pp of each other.
        Applying that gap to 85% gives {f(85-d.p50)}% to {f(85+d.p50)}%. The bars illustrate the overall distribution across all reviews.</p>
    </> },
    { id:'p-terms',label:'Glossary',content:<>
          <h2 id="h-terms">What the words mean</h2>
    <dl className="terms">
      <div><dt>Retrievability</dt><dd>The chance you remember a card when it comes up, from 0% to 100%. Each model predicts it. Anki uses it to decide when to show the card again.</dd></div>
      <div><dt>Big model</dt><dd>The larger model in this comparison. It is used as the reference here.</dd></div>
      <div><dt>Small model</dt><dd>A compact version trained to copy the big one, so it runs faster and uses less space.</dd></div>
      <div><dt>Curve vs instant</dt><dd>The models make two kinds of prediction. The gaps are similar for both; use the buttons to switch.</dd></div>
      <div><dt>Big&rsquo;s curve in the app</dt><dd>The big model&rsquo;s curve here is the one we score: its 128 fixed curves plus a learned correction. Until 9 December 2026 the Anki app left the correction out, so the curve it scheduled with was 0.22% worse (LogLoss, 732 test users) and 0.16% worse on a second group of 765 users. Since then the app uses the correction and keeps the curve from rising after one day: it is within 0.01% of the scored curve (0.04% on the second group), inside the noise. The gap was reported by mcgrizzz in <a href="https://github.com/JSchoreels/anki-rwkv/issues/5">issue #5</a>; thank you. Small and tiny models have no such correction, so their app curve is the one shown.</dd></div>
    </dl>

    </> },
    { id:'p-notes',label:'Study notes',content:<div className="notes">
          <h2 id="h-notes">Good to know</h2>
    <p><strong>On average neither model leans one way.</strong> The small model's guess is only 0.1% higher than the big model's on average.</p>
    <p>A gap shows the two models disagree; it doesn't say which one is right. A separate check found the big model is usually closer to what really happened when they disagree.</p>
    <p>Based on 30.1 million reviews from 722 Anki users that neither model was trained on. Small model: the 8k model (SM55). Measured 23 October 2026.</p>

    </div> }
  ]} />;
}
