import { $, tag, trk, none } from './ui.js';
import { startPage } from './page.js';
import { activeChart, epochChart } from './chart.js';
import { drawRecent } from './results.js';
import { drawPlan, drawBacklog } from './work.js';
import { drawLeaderboard } from './leaderboard.js';

const exitTag = (x) => (x === 0 ? '<span class="tag ok">ok</span>' : none(x) ? '<span class="tag">?</span>'
  : `<span class="tag fail">${x === 143 ? 'stopped' : 'failed'}, exit ${x}</span>`);
const tid = (r) => `${r.id ? `${r.id} ` : ''}<span class="id">${(r.ticket || '').slice(0, 6)}</span>`;

function drawLeaders(data) {
  if (!data) {
    $('leader-note').textContent = 'Family scores are unavailable in this snapshot.';
    return;
  }
  const pct = x => (x > 0 ? '+' : '') + x.toFixed(3).replace('-', '−') + '%';
  const interval = m => m.ci.map(pct).join(' to ');
  const {rows, smallVsBig: gap, tinyWeights: weights} = data;
  const curveBest = rows.reduce((a, b) => a.curve.optional < b.curve.optional ? a : b);
  const instantBest = rows.reduce((a, b) => a.instant.optional < b.instant.optional ? a : b);
  const close = gap.ci[0] <= 0 && gap.ci[1] >= 0 && instantBest.size !== 'Tiny';
  $('leader-pool').textContent = `${data.users} of ${data.pool} users · ${data.reviews.toLocaleString('en-US')} reviews · lower LogLoss is better`;
  $('leader-note').textContent = `${curveBest.size} has the lowest Curve loss. `
    + (close ? 'Big and Small are too close to call on Instant.' : `${instantBest.size} has the lowest Instant loss.`);
  function modelLabel(id, role, size) {
    const trial = id.toUpperCase().match(/^SM\d+/)?.[0];
    const model = data.ranking?.find(r => r.id === trial && r.size === size && (r.curve === null) === (role === 'Instant'));
    return `${model?.name || role} (${id})`;
  }
  $('leader-list').innerHTML = rows.map(r => `<article class="leader">
    <h3>${r.size} <span>${r.format}</span></h3>
    <dl>
      <div><dt>Curve</dt><dd>${r.curve.optional.toFixed(6)}<span>${modelLabel(r.optional[0], 'Curve', r.size)}</span></dd></div>
      <div><dt>Instant${r.size === 'Tiny' ? ' blend' : ''}</dt><dd>${r.instant.optional.toFixed(6)}<span>${modelLabel(r.optional[1], 'Instant', r.size)}</span></dd></div>
    </dl>
  </article>`).join('');
  const base = 'https://github.com/JSchoreels/anki/blob/' + data.fork;
  const delta = m => `${pct(m.change)} (${interval(m)})`;
  $('leader-method').innerHTML = `<p>These are the latest integrated pairs. The <a href="${base}/qt/aqt/rwkv_model.py">Anki fork</a> still loads the earlier pairs by default. Tiny <a href="${base}/rslib/src/rwkv/runtime.rs">blends both predictions</a> with ${Math.round(weights[1] * 100)}% weight on Instant-Only.</p>
    <p>The <a href="https://github.com/JSchoreels/anki-rwkv/blob/main/scripts/factory_leaders.py">benchmark</a> uses the same users and show-time inputs. Big uses reference int8 state and the corrected app curve. Small uses F6 and Tiny uses T24.</p>
    <p>Changes from each Anki default, with 95% intervals from 2,000 paired user bootstrap samples</p><ul>`
    + rows.map(r => `<li><b>${r.size}</b> (${r.default.join(' + ')}) · Curve ${delta(r.curve)} · Instant ${delta(r.instant)}</li>`).join('')
    + `<li><b>Small vs Big</b> · Instant ${delta(gap)}</li></ul>`;
}

function drawRoadmap(road) {
  if (!road) return;
  $('sec-roadmap').hidden = false;
  $('weekly').textContent = road.weekly;
  $('monthly').textContent = road.monthly;
  $('reviewed').textContent = 'Reviewed ' + road.reviewed + '. Priorities are reviewed weekly and milestones monthly. Targets guide the ranking. Each job counts once under its main goal.';
  const hours = (s) => (s / 3600).toFixed(1) + ' h';
  const show = (w) => {
    Array.from($('periods').children).forEach(b => b.setAttribute('aria-pressed', String(b.textContent === w.label)));
    const total = Object.values(w.seconds).reduce((a, b) => a + b, 0);
    $('allocation').textContent = w.start + ' to ' + w.end + '  ·  ' + hours(total) + ' of completed GPU jobs, including failed attempts. Bars show actual time shares. Markers show targets.'
      + (w.seconds.unassigned ? ' Unassigned work accounts for ' + hours(w.seconds.unassigned) + '.' : '');
    $('goals').replaceChildren();
    for (const goal of road.goals) {
      const time = w.seconds[goal.key];
      const pct = total ? time / total * 100 : 0;
      const card = document.createElement('article');
      card.innerHTML = '<h3></h3><div class="road-number"><strong></strong><span class="hint"></span></div>'
        + '<div class="road-line" aria-hidden="true"><span></span><i></i></div><p></p><p class="hint"></p>';
      card.querySelector('h3').textContent = goal.name;
      card.querySelector('strong').textContent = total ? pct.toFixed(1) + '%' : '—';
      card.querySelector('.road-number span').textContent = hours(time) + ' · target ' + goal.target + '%';
      card.querySelector('.road-line span').style.width = pct + '%';
      card.querySelector('i').style.left = goal.target + '%';
      card.querySelector('p').textContent = goal.milestone;
      card.querySelector('p.hint').textContent = goal.metric;
      $('goals').append(card);
    }
  };
  for (const w of road.windows) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'chip'; b.textContent = w.label;
    b.addEventListener('click', () => show(w));
    $('periods').append(b);
  }
  show(road.windows[0]);
}


function drawNow(D) {
  $('now-asof').textContent = `Queue snapshot · ${D.updated} Brussels time`;
  const cards = (D.now || []).map((r) => {
    const [model, ticket] = (r.id || '').split(', ticket ');
    const label = ticket ? 'ticket ' + ticket : r.id;
    const title = ticket && model && !r.what.includes('(' + model + ')') ? r.what + ' (' + model + ')' : r.what;
    const pct = none(r.progress) ? null : Math.round(r.progress * 100);
    const speed = r.rev_s ? ` &middot; ${r.rev_s.toLocaleString('en-US')} reviews/s` : '';
    return `<div class="card"><div class="k">${tag(r.kind)}${trk(r.track)} ${label ? ' &middot; ' + label : ''} &middot; started ${r.started}${r.eta ? ` &middot; job estimate ${r.eta}` : ''}</div>`
      + (pct === null ? '' : `<div class="bar"><i style="width:${pct}%"></i></div><div class="s">${pct}% done${speed}</div>`)
      + `<div class="fld what">${title}</div>`
      + `<div class="fld">${r.decides || (r.linked === false ? '<span class="id">This job has no matching plan entry yet.</span>' : '')}</div>`
      + (r.why ? `<div class="fld"><b>Why</b>${r.why}</div>` : '')
      + (r.job && r.job !== r.what ? `<div class="fld job">Queue job: ${r.job}</div>` : '') + '</div>';
  });
  if (!cards.length) cards.push('<div class="card"><div class="v">No job is running</div></div>');
  let extra = (D.charts || []).filter(c => activeChart(D, c)).map(epochChart).join('');
  const mini = (head, rows) => `<div class="table-wrap"><table class="mini"><thead><tr>${head.map((h) => `<th${h[1] ? ' class="n"' : ''}>${h[0]}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
  if ((D.waiting || []).length) extra += `<h3>Waiting in the queue (${D.waiting.length})</h3>` + mini([['ID'], ['Description'], ['Flags']],
    D.waiting.map((w) => `<tr><td class="w">${tid(w)}</td><td class="d">${w.what}</td><td class="w">${w.flags || ''}</td></tr>`));
  if ((D.recent || []).length) extra += `<details><summary>Recent jobs (${D.recent.length})</summary>` + mini([['ID'], ['Description'], ['Finished'], ['Status'], ['Duration', 1]],
    D.recent.map((w) => `<tr${w.exit && !w.outcome ? ' class="fail"' : ''}><td class="w">${tid(w)}</td><td class="d">${w.what}</td><td class="w">${w.date} ${w.ended}</td><td>${w.outcome ? w.outcome + ' (exit ' + w.exit + ')' : exitTag(w.exit)}</td><td class="w n">${w.ran || '&ndash;'}</td></tr>`)) + '</details>';
  $('now').innerHTML = cards.join('') + extra;
}

startPage({
  leaders: data => drawLeaders(data.leaders),
  leaderboard: data => drawLeaderboard(data.leaders),
  'sec-now': drawNow,
  'recent-results': data => drawRecent(data.results || []),
  'sec-roadmap': data => drawRoadmap(data.roadmap),
  'sec-plan': data => drawPlan(data, false),
  'sec-backlog': data => drawBacklog(data.backlog || [], false)
});

fetch('data/donations.json', { cache: 'no-store' }).then((r) => r.json()).then((d) => {
  $('don-stat').textContent = ` · ${d.donations.donors_with_reviews.toLocaleString('en-US')} donors · ${d.donations.reviews_unique.toLocaleString('en-US')} unique reviews`;
}).catch(() => {});
