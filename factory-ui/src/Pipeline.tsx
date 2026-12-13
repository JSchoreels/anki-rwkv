import { useState } from 'react';

// Illustrative durations scaled from the training-speed campaign (iteration 0090).
const X0 = 96, X1 = 664, T = 1428, LH = 24, GAP = 10, Y0 = 34;
const lanes = ['Worker 1', 'Worker 2', 'Worker 3', 'Worker 4', 'Worker 5', 'Main', 'GPU'];
const C = { prep: '#1D9E75', main: '#7F77DD', gpu: '#D85A30', read: '#888780' };
const sx = (t: number) => X0 + (X1 - X0) * t / T;
const PREP = 650, DISPATCH = 188, GPU = 145, LAG = 45, READ = 12, UPDATE = 238, REVIEWS = 45800;

export function blocks(mode: 'pipe' | 'seq') {
  const b: { lane:number; s:number; e:number; c:keyof typeof C; lab?:string }[] = [];
  if (mode === 'pipe') {
    for (let w = 0; w < 5; w++) for (let k = -1; k < 3; k++) {
      const s = (k * 5 + w) * UPDATE - 500;
      b.push({ lane: w, s: Math.max(0, s), e: Math.min(T, s + PREP), c: 'prep', lab: 'batch' });
    }
    for (let u = 0; u < 6; u++) {
      b.push({ lane: 5, s: u * UPDATE, e: u * UPDATE + DISPATCH, c: 'main', lab: 'u' + (u + 1) });
      b.push({ lane: 5, s: u * UPDATE + DISPATCH, e: u * UPDATE + DISPATCH + READ, c: 'read' });
      b.push({ lane: 6, s: u * UPDATE + LAG, e: u * UPDATE + LAG + GPU, c: 'gpu', lab: 'u' + (u + 1) });
    }
    return { b, ups: 1000 / UPDATE, gpu: GPU / UPDATE };
  }
  const step = PREP + LAG + GPU + READ;
  for (let t = 0, u = 0; t < T; u++) {
    b.push({ lane: 0, s: t, e: Math.min(T, t + PREP), c: 'prep', lab: 'batch' });
    t += PREP; if (t >= T) break;
    b.push({ lane: 5, s: t, e: Math.min(T, t + DISPATCH), c: 'main', lab: 'u' + (u + 1) });
    b.push({ lane: 6, s: t + LAG, e: Math.min(T, t + LAG + GPU), c: 'gpu', lab: 'u' + (u + 1) });
    t += LAG + GPU;
    b.push({ lane: 5, s: t, e: Math.min(T, t + READ), c: 'read' });
    t += READ;
  }
  return { b, ups: 1000 / step, gpu: GPU / step };
}

export function Pipeline() {
  const [mode,set] = useState<'pipe' | 'seq'>('pipe');
  const { b, ups, gpu } = blocks(mode);
  return <>
    <div className="panel-head">
      <h2>How one update flows through CPU and GPU</h2>
      <p className="hint">The machine: AMD Ryzen 7 9850X3D (8 physical cores) and an RTX 5080. Five preparation workers each own a physical core; the main process uses the other three. Numbers below come from the accepted configuration of iteration 0090.</p>
    </div>
    <svg className="pl-svg" viewBox="0 0 680 380" role="img" aria-labelledby="pl-map-title pl-map-desc">
      <title id="pl-map-title">CPU and GPU layout of one training update</title>
      <desc id="pl-map-desc">Review histories go from disk to five preparation workers, into a queue of ready batches, then to the main process, which copies each batch to the GPU and launches forward, backward and the AdamW update. Loss values come back two updates later.</desc>
      <defs><marker id="pl-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="#888780" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/></marker></defs>
      <rect className="pl-frame" x="170" y="20" width="300" height="320" rx="16"/>
      <text className="pl-t" x="190" y="48">CPU · 8 physical cores</text>
      <rect className="pl-frame" x="490" y="20" width="150" height="320" rx="16"/>
      <text className="pl-t" x="565" y="48" textAnchor="middle">GPU · RTX 5080</text>
      <g className="pl-q"><rect x="40" y="150" width="110" height="56" rx="8"/>
        <text className="pl-t" x="95" y="170" textAnchor="middle" dominantBaseline="central">Disk</text>
        <text className="pl-s" x="95" y="188" textAnchor="middle" dominantBaseline="central">Revlog parquet</text></g>
      <g className="pl-w">
        <rect x="190" y="70" width="120" height="36" rx="6"/><text className="pl-t" x="250" y="88" textAnchor="middle" dominantBaseline="central">Worker 1</text>
        <rect x="190" y="114" width="120" height="36" rx="6"/><text className="pl-t" x="250" y="132" textAnchor="middle" dominantBaseline="central">Worker 2</text>
        <rect x="190" y="158" width="120" height="36" rx="6"/><text className="pl-t" x="250" y="176" textAnchor="middle" dominantBaseline="central">Worker 3</text>
        <rect x="190" y="202" width="120" height="36" rx="6"/><text className="pl-t" x="250" y="220" textAnchor="middle" dominantBaseline="central">Worker 4</text>
        <rect x="190" y="246" width="120" height="36" rx="6"/><text className="pl-t" x="250" y="264" textAnchor="middle" dominantBaseline="central">Worker 5</text></g>
      <g className="pl-q"><rect x="330" y="70" width="124" height="56" rx="8"/>
        <text className="pl-t" x="392" y="90" textAnchor="middle" dominantBaseline="central">Batch queue</text>
        <text className="pl-s" x="392" y="108" textAnchor="middle" dominantBaseline="central">Up to 10 ready</text></g>
      <g className="pl-m"><rect x="330" y="226" width="124" height="56" rx="8"/>
        <text className="pl-t" x="392" y="246" textAnchor="middle" dominantBaseline="central">Main process</text>
        <text className="pl-s" x="392" y="264" textAnchor="middle" dominantBaseline="central">3 cores, 1 thread</text></g>
      <g className="pl-g">
        <rect x="502" y="70" width="126" height="44" rx="6"/><text className="pl-t" x="565" y="92" textAnchor="middle" dominantBaseline="central">Copy in</text>
        <rect x="502" y="132" width="126" height="44" rx="6"/><text className="pl-t" x="565" y="154" textAnchor="middle" dominantBaseline="central">Forward + loss</text>
        <rect x="502" y="194" width="126" height="44" rx="6"/><text className="pl-t" x="565" y="216" textAnchor="middle" dominantBaseline="central">Backward</text>
        <rect x="502" y="256" width="126" height="44" rx="6"/><text className="pl-t" x="565" y="278" textAnchor="middle" dominantBaseline="central">Clip + AdamW</text></g>
      <line className="pl-arr" x1="150" y1="178" x2="186" y2="178" markerEnd="url(#pl-arrow)"/>
      <line className="pl-arr" x1="310" y1="98" x2="326" y2="98" markerEnd="url(#pl-arrow)"/>
      <line className="pl-arr" x1="392" y1="126" x2="392" y2="222" markerEnd="url(#pl-arrow)"/>
      <path className="pl-arr" d="M454 242 L478 242 L478 92 L498 92" markerEnd="url(#pl-arrow)"/>
      <line className="pl-arr" x1="565" y1="114" x2="565" y2="128" markerEnd="url(#pl-arrow)"/>
      <line className="pl-arr" x1="565" y1="176" x2="565" y2="190" markerEnd="url(#pl-arrow)"/>
      <line className="pl-arr" x1="565" y1="238" x2="565" y2="252" markerEnd="url(#pl-arrow)"/>
      <path className="pl-read" d="M502 290 L470 290 L470 276 L458 276" markerEnd="url(#pl-arrow)"/>
      <text className="pl-s" x="190" y="314">Teal: one worker per core</text>
      <text className="pl-s" x="330" y="314">Dashed: loss read back</text>
      <text className="pl-s" x="40" y="368">The main process never waits for the GPU: it reads the loss of update n−2 while it launches update n.</text>
    </svg>

    <div className="pl-roles">
      <div className="pl-role w">
        <h3>Preparation workers</h3>
        <ol>
          <li>Read a user&rsquo;s review history from parquet.</li>
          <li>Cut it into contexts of 128 reviews.</li>
          <li>Encode card, deck, note, preset and user IDs and the time features.</li>
          <li>Pack 512 contexts (up to 65,536 reviews) into one batch, crossing user boundaries so batches stay full (F29).</li>
          <li>Write the batch into one shared-memory buffer (F20/B01).</li>
        </ol>
      </div>
      <div className="pl-role m">
        <h3>Main process</h3>
        <ol>
          <li>Take the next ready batch, pin it, and start one asynchronous copy to the GPU (F20).</li>
          <li>Launch the forward pass, loss and backward pass through native C++ dispatch instead of Python autograd (F65).</li>
          <li>Launch grouped gradient copies from BF16 to the FP32 master weights, clipping and AdamW (F23).</li>
          <li>Read the loss and gradient norm of update n−2, not n, so it never stalls (F33/F33b).</li>
        </ol>
      </div>
      <div className="pl-role g">
        <h3>GPU</h3>
        <ol>
          <li>Expand the encoded features in device memory (F14).</li>
          <li>Run the RWKV recurrence forward and backward with exact NVRTC kernels (F31, F90). The WKV backward is the largest kernel, about 76 ms per large update.</li>
          <li>Apply the weight update; the FP32 master weights then refresh the BF16 copy used for the next update.</li>
        </ol>
      </div>
    </div>

    <h3>Why everything overlaps</h3>
    <p className="hint">Switch between the overlapped pipeline used today and a naive loop that does one step at a time.</p>
    <div className="pl-controls">
      <button className="btn" id="pl-pipe" type="button" aria-pressed={mode==="pipe"} onClick={()=>set("pipe")}>Overlapped (today)</button>
      <button className="btn" id="pl-seq" type="button" aria-pressed={mode==="seq"} onClick={()=>set("seq")}>Naive sequential</button>
    </div>
    <div className="pl-metrics">
      <div><div className="k">Updates per second</div><div className="v" id="pl-ups">{ups.toFixed(1)}</div></div>
      <div><div className="k">GPU busy</div><div className="v" id="pl-gpu">{Math.round(gpu*100)}%</div></div>
      <div><div className="k">Reviews per second</div><div className="v" id="pl-rps">{Math.round(ups*REVIEWS/1000)}k</div></div>
    </div>

    <svg id="pl-tl" className="pl-svg" viewBox="0 0 680 290" role="img" aria-label="CPU and GPU timeline">
      {Array.from({ length: 8 },(_,i)=><g key={i} transform={'translate('+sx(i*200)+' 0)'}>
        <line y1={Y0-6} y2={Y0+7*(LH+GAP)-GAP} stroke="var(--line)"/>
        <text y={Y0-12} textAnchor="middle" className="pl-s">{i*200} ms</text>
      </g>)}
      {lanes.map((name,i)=><text key={name} x="8" y={Y0+i*(LH+GAP)+LH/2} dominantBaseline="central"
        className={i>4?'pl-t':'pl-s'}>{name}</text>)}
      {b.filter(r=>r.e>r.s).map((r,i)=><g key={i} transform={'translate('+sx(r.s)+' '+(Y0+r.lane*(LH+GAP))+')'}>
        <rect width={sx(r.e)-sx(r.s)} height={LH} rx="3" fill={C[r.c]}/>
        {r.lab && sx(r.e)-sx(r.s)>30 && <text x={(sx(r.e)-sx(r.s))/2} y={LH/2} dominantBaseline="central"
          textAnchor="middle" fill="white" fontSize="11">{r.lab}</text>}
      </g>)}
    </svg>
    <p className="hint" id="pl-note">{mode==='pipe'
      ? 'Five workers prepare batches in parallel. The main thread can launch one update while the GPU finishes the previous one.'
      : 'The GPU waits for the CPU between batches. Each operation takes the same amount of time as in the overlapped example.'}</p>
  </>;
}
