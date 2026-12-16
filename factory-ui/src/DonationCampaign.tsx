import { Fragment, useState, type ReactNode } from 'react';
import { Sections, type Panel } from './Sections';
import { fmt, Load } from './resource';
import { HistoryChart, useChartWidth } from './HistoryChart';
import { day, mill, pace, pct, readCampaign, sig2, type Bin, type Goal, type Stats } from './donationData';

const span = (t: number) => !isFinite(t) ? 'n/a' : t <= 0 ? 'reached' : t < 60 ? `~${Math.ceil(t)} days`
  : t < 730 ? `~${(t / 30.4).toFixed(1)} months` : `~${(t / 365).toFixed(1)} years`;

function Milestone({ goal: g, show = true, children, description }: {
  goal: Goal; show?: boolean; children: ReactNode; description: ReactNode;
}) {
  return <div className="goal">
    <div className="l1"><span className="t">{g.name}{g.provisional && ' (user count may change)'}</span>
      {show && <span className="p">{pct(g.users_pct)} users · {pct(g.reviews_pct)} reviews</span>}</div>
    <p className="sub">{g.unlocks} · {description}</p>
    {show && <>
      {(['users', 'reviews'] as const).map(key => {
        const value = Math.max(0, Math.min(100, g[`${key}_pct`]));
        return <div className="bar2" key={key}><span className="bl">{key === 'users' ? 'Users' : 'Reviews'}</span>
          <div className={'meter ' + key} role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={value}
            aria-label={g.name + ', ' + key}><i style={{ width: value + '%' }}/></div></div>;
      })}
      {g.progress_pct >= 100 ? <p className="sub">Reached.</p> : children}
    </>}
  </div>;
}

export function DatasetGoals({ dataset }: { dataset: NonNullable<Stats['dataset_goals']> }) {
  const valid = dataset.status === 'ok' && dataset.donors != null;
  const donors = valid ? Math.floor(dataset.donors! / 5) * 5 : 0;
  const reviews = donors >= 5 && dataset.reviews != null ? sig2(dataset.reviews) : undefined;
  return <>
        <div className="panel-head"><h2>Milestones: MIT training dataset</h2></div>
    <p>Only donations that may go into a public dataset count here: uploads whose donor ticked the public dataset box when uploading (each upload carries its own answer). Uploads without that yes, the research shares, the Fushi feed and withdrawn uploads are left out. A donor counts with the reviews of their public uploads only, with duplicates removed as above.</p>
    <p id="dgoals-status">{valid ? <>
      <b>{donors ? `At least ${fmt(donors)} donors` : 'Fewer than 5 donors'}</b>
      {reviews && <>, about <b>{reviews}</b> reviews</>} so far <span className="muted">(consents as of {day(dataset.consents_as_of)})</span>.
    </> : <>Consent figures not updated yet. Progress appears once the consent records have been read.</>}</p>
    <div id="dgoals">{dataset.goals.map(g => <Milestone key={g.id} goal={g}
      description={<>{fmt(g.users_target)} users · {mill(g.reviews_target)} reviews</>}
      show={!!reviews && g.users_pct != null && g.reviews_pct != null}>
      <p className="sub">Users {fmt(donors)}+ / {fmt(g.users_target)} · reviews ~{reviews} / {mill(g.reviews_target)}</p>
    </Milestone>)}</div>
        <p className="muted">Targets: 1,000 users for a first public release, more than our 732-user evaluation set; 5,000 users, the size of the srs-benchmark training set; 10,000 users, the size of the anki-revlogs-10k dataset. Each target&rsquo;s reviews are its users &times; the 10k dataset&rsquo;s mean of 72,774 reviews per user, as above, and the lower bar decides.</p>
    <p className="muted">To keep each donor&rsquo;s choice private, donors are rounded down to a multiple of 5, reviews are rounded to 2 significant figures and shown from 5 donors on, and both numbers change only when the donor count moves by a step of 5.</p>
  </>;
}

const sources = ['campaign', 'LMSherlock', 'Expertium', 'Fushi'];
function Sources({ data }: { data: Stats['donations'] }) {
  return <>
        <div className="panel-head"><h2>By source</h2></div>
    <div className="buckets" id="sources">
      {(['Users', 'Reviews'] as const).map(label => {
        const counts = label === 'Users' ? data.donors_by_source : data.reviews_by_source;
        const values = sources.map(s => counts?.[s] ?? 0);
        const total = values.reduce((a,b) => a+b, 0) || 1;
        return <Fragment key={label}>
          <span className="lab">{label}</span><span className="n">{values.map(n => n >= 1e5 ? (n/1e6).toFixed(1)+'M' : fmt(n)).join(' + ')}</span>
          <span className="track stack">{values.map((n,i) => <i key={i} className={'s'+i} style={{ width: n/total*100+'%' }} title={sources[i] + ' · ' + fmt(n)} />)}</span>
        </Fragment>;
      })}
    </div>
        <p className="src-legend"><span className="li"><span className="sw"></span>Donation campaign</span><span className="li"><span className="sw s1"></span>LMSherlock</span><span className="li"><span className="sw s2"></span>Expertium</span><span className="li"><span className="sw s3"></span>Fushi</span></p>
    <p>Many collections were shared by <a href="https://www.reddit.com/user/LMSherlock/" target="_blank" rel="noopener">LMSherlock</a>, author of FSRS, and from <a href="https://github.com/Expertium" target="_blank" rel="noopener">Expertium</a>&rsquo;s button-usage survey, and opt-in donations from users of <a href="https://fushi.moe" target="_blank" rel="noopener">Fushi</a>. Thank you!</p>
  </>;
}

const binText = (b: Bin) => b.hi == null ? fmt(b.lo) + ' or more' : b.hi-1 === b.lo ? fmt(b.lo) : fmt(b.lo)+' to '+fmt(b.hi-1);
function Sizes({ data }: { data: Stats['donations'] }) {
  const { box, width } = useChartWidth(760);
  const [active, setActive] = useState<Bin>();
  const { bins, bins_per_decade: per, median_reviews: median } = data.donors_by_reviews_hist!;
  const total = bins.reduce((s,b) => s+b.donors, 0) || 1;
  const share = (n: number) => (n/total*100).toFixed(1)+'%';
  const draw = bins.map(b => {
    const l = Math.log10(b.lo), r = b.hi == null ? l+1/per : Math.log10(b.hi);
    return { b, l, r, density: b.donors / Math.max(1, Math.round((r-l)*per)) };
  });
  const end = draw.at(-1)!.r, peak = Math.max(...draw.map(d => d.density));
  const x = (n: number) => 38 + (n-draw[0].l)/(end-draw[0].l)*(width-54);
  const read = (b: Bin) => `${binText(b)} reviews · ${fmt(b.donors)} donors (${share(b.donors)})`;
  return <>
        <div className="panel-head"><h2>Donors by size (reviews)</h2></div>
    <p className="muted sz-sub">Donors per half-decade of reviews (log scale: 1&ndash;3, 3&ndash;10, 10&ndash;32, &hellip;). Hover or tab to a column for its numbers.</p>
    <div id="sizes" className="sz-wrap" ref={box}>
      <svg viewBox={`0 0 ${width} 234`} aria-label="Donors per half-decade of reviews">
        {[0, 0.25, 0.5, 0.75, 1].map(f => <g key={f}>
          <line x1={38} x2={width-16} y1={200-f*180} y2={200-f*180} stroke="var(--line)"/>
          <text x={34} y={204-f*180} fill="currentColor" textAnchor="end">{fmt(peak*f)}</text>
        </g>)}
        {Array.from({ length: Math.floor(end)+1 }, (_,i) => i % (width < 420 ? 2 : 1) === 0 &&
          <text key={i} x={x(i)} y={220} fill="currentColor" textAnchor="middle">{i >= 6 ? '1M' : i >= 3 ? 10**(i-3)+'k' : 10**i}</text>)}
        {draw.map(({ b, l, r, density }) => <rect key={l} x={x(l)+1} width={x(r)-x(l)-2} y={200-180*density/peak}
          height={180*density/peak} tabIndex={0} role="img" aria-label={read(b)}
          onPointerEnter={() => setActive(b)} onFocus={() => setActive(b)} onBlur={() => setActive(undefined)}
          onPointerLeave={() => setActive(undefined)} onKeyDown={e => {
            if (e.key === 'Escape') setActive(undefined);
            const next = e.key === 'ArrowRight' ? e.currentTarget.nextElementSibling : e.key === 'ArrowLeft' ? e.currentTarget.previousElementSibling : null;
            if (next instanceof SVGRectElement) { e.preventDefault(); next.focus(); }
          }} />)}
      </svg>
      <output>{active ? read(active) : fmt(total) + ' donors'}</output>
    </div>
    <p className="muted" id="sizes-cap">{median && <>Median donor about {fmt(median)} reviews. </>}
      {data.donors_10k_plus_reviews != null && <>{share(data.donors_10k_plus_reviews)} of donors have 10,000 or more reviews ({fmt(data.donors_10k_plus_reviews)} of {fmt(total)}). </>}
      Each bin holds at least five donors. Merged bins show their average height per half-decade. The last bin is open-ended.</p>
    <details className="sz-table"><summary>Table view</summary><table id="sizes-table"><thead><tr><th scope="col">Reviews per donor</th><th scope="col">Donors</th><th scope="col">Share</th></tr></thead>
      <tbody>{bins.map(b => <tr key={b.lo}><th scope="row">{binText(b)}</th><td>{fmt(b.donors)}</td><td>{share(b.donors)}</td></tr>)}</tbody>
    </table></details>
  </>;
}

function Card({ id, title, value, children }: { id?: string; title: string; value: string; children?: ReactNode }) {
  return <div className={'card' + (id === 'c-pct' ? ' big' : '')}><div className="k">{title}</div>
    <div className="v" id={id}>{value}</div>{children && <div className="s">{children}</div>}</div>;
}

type CampaignProps = { requestUrl?: string };

function Summary({ stats, history, requestUrl }: Awaited<ReturnType<typeof readCampaign>> & CampaignProps) {
  const { donations: a, dataset: ds, goals: g, dataset_goals: dataset } = stats;
  const rate = pace(stats, history[0]);
  const removed = Math.max(0, a.reviews_raw_sum - Math.min(a.reviews_after_review_dedup ?? a.reviews_unique, a.reviews_unique));
  const panels: Panel[] = [
    { id: 'sec-donate', label: 'Donate', content: <>
          <div className="panel-head"><h2>Donate your review history</h2></div>
    <p>The campaign collects review history only, never card text. Your review history can be used to train models we publish under the MIT License. How to donate, what is shared, the optional public dataset checkbox, withdrawing and the contact are on the donation page.</p>
    <p><a className="btn" href="donate.html">How to donate</a> {requestUrl && <a className="btn" href={requestUrl} target="_blank" rel="noopener">Upload to the Dropbox file request</a>}</p>
    <p className="muted"><b>Changed your mind?</b> DM <b>@SoundJona</b> on Discord to have something removed. More on the <a href="donate.html#contact">donation page</a>.</p>
    <p className="muted">Building an Anki client? See the <a href="donations-integration.html">client integration spec</a>.</p>
    </> },
    { id: 'sec-goals', label: 'MIT models', content: <>
          <div className="panel-head"><h2>Milestones: MIT models</h2></div>
    <p>Every donation counts here: all donated review histories may be used to train the models we publish under the MIT License.</p>
      <div id="goals">{g.goals.map(goal => {
        const eta = rate?.estimate(goal);
        return <Milestone key={goal.id} goal={goal} description={goal.train_users
          ? <>{fmt(goal.train_users)} train / {fmt(goal.test_users)} test · {goal.accuracy_estimate_pct == null ? 'accuracy estimate pending*' : `≈${goal.accuracy_estimate_pct}% of today’s accuracy*`}</>
          : <>{fmt(goal.test_users)} test users</>}>
          <p className="sub">Users {fmt(a.donors_with_reviews)} / {fmt(goal.users_target)} · reviews {mill(a.reviews_unique)} / {mill(goal.reviews_target)}</p>
          {eta && eta.total > 0 && <p className="sub eta" id={'eta-'+goal.id}>{isFinite(eta.total)
            ? `ETA ${span(eta.total)} (${eta.date}) at the current pace · users ${span(eta.users)}, reviews ${span(eta.logs)}` : 'No ETA yet at the current pace'}</p>}
        </Milestone>;
      })}</div>
          <p className="muted">A milestone is reached when both bars are full. *LogLoss relative to a model trained with today&rsquo;s recipe, measured by training the Tiny model from scratch without a teacher on matching numbers of users of the 10k dataset. The gap comes from the missing teacher, so it applies to the Small and Tiny models; the Big model never learned from a teacher, so it does not pay it.</p>
    </> },
  ];
  if (dataset?.goals) panels.push({ id: 'sec-dgoals', label: 'MIT dataset', content: <DatasetGoals dataset={dataset} /> });
  panels.push({ id: 'sec-history', label: 'History', content: history.length >= 2
    ? <HistoryChart history={history} dataset={stats.dataset_history} />
    : <><h2>Progress over time</h2><p>Donation history is currently unavailable.</p></> });
  if (a.reviews_by_source) panels.push({ id: 'sec-sources', label: 'By source', content: <Sources data={a}/> });
  const bins = a.donors_by_reviews_hist?.bins;
  if (bins?.length && bins.every(b => b.donors >= 5)) panels.push({ id: 'sec-sizes', label: 'By size', content: <Sizes data={a}/> });
  return <Sections panels={panels} before={<section className="cards" id="headline" aria-label="Headline numbers">
    <Card title="Donors" value={fmt(a.donors_with_reviews)} id="c-donors">avg {mill(g.current_average_reviews_per_donor)} reviews</Card>
    <Card title="Unique reviews" value={mill(a.reviews_unique)} id="c-reviews">{mill(a.reviews_raw_sum)} raw
      {a.reviews_after_review_dedup != null && <div>{mill(a.reviews_after_review_dedup)} after review-level dedup</div>}</Card>
    <Card title="Of the 10k dataset’s reviews" id="c-pct" value={pct(g.pct_of_dataset_reviews)}>of {mill(ds.reviews)}</Card>
    <Card title="Of its users" id="c-users" value={pct(g.pct_of_dataset_users)}>of {fmt(ds.users)}</Card>
    {rate?.next && <Card title="Next milestone" id="c-eta" value={span(rate.next.total)}>to {rate.next.goal.name} at {fmt(rate.donors)} donors/day</Card>}
    {rate && <Card title="Reviews received" id="c-rate" value={mill(rate.reviews)+'/day'}>Ongoing flow · {mill(rate.inclusive)}/day with the one-off LMSherlock &amp; Expertium shares</Card>}
  </section>} after={<>
    <section className="cards facts" id="facts" aria-label="Received">
      <Card title="Collections received" value={fmt(a.collections)}/>
      <Card title="Duplicate reviews removed" value={mill(removed)+' ('+pct(a.reviews_raw_sum ? 100*removed/a.reviews_raw_sum : 0)+')'}/>
      <Card title="Files merged" value={fmt(Math.max(0, a.collections-a.donors_estimated))}/>
      <Card title="Without review history" value={fmt(a.collections_without_review_history)}/>
      <Card title="Reviews from" value={a.first_review.slice(0,4)+'–'+a.last_review.slice(0,4)}/>
    </section>
    <p className="muted" id="updated">Donations counted through {new Date(stats.inventory_run || stats.generated).toLocaleString('en-US', { dateStyle: 'medium', timeStyle: 'short' })}. Totals update after at least five new donors.</p>
  </>} />;
}

export function DonationCampaign({ requestUrl }: CampaignProps) {
  return <Load read={readCampaign} label="donation totals">{data => <Summary {...data} requestUrl={requestUrl}/>}</Load>;
}
