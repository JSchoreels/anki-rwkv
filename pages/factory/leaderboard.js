import { $ } from './ui.js';
import { rankModels } from './data.js';

const selected = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });

function difference(value) {
  if (value === null) return '—';
  const rounded = Number(value.toFixed(3));
  const sign = rounded > 0 ? '+' : rounded < 0 ? '−' : '';
  return `<span class="${rounded < 0 ? 'gain' : rounded > 0 ? 'cost' : 'equal'}">${sign}${Math.abs(rounded).toFixed(3)} pp</span>`;
}

export function drawLeaderboard(data) {
  if (!data?.ranking?.length) return;
  $('leaderboard').hidden = false;
  const buttons = [...document.querySelectorAll('#leaderboard [data-head]')];
  const size = $('rank-size'), more = $('rank-more');
  let metric = 'instant', expanded = false;

  function update() {
    const { rows, baseline } = rankModels(data.ranking, metric, size.value);
    const visible = expanded ? rows : rows.slice(0, 5);
    const head = metric === 'curve' ? 'Curve' : 'Instant';
    $('rank-scope').textContent = `${head} · ${data.users} matched users · 8-bit weights and state · individual models without blending. Lower is better.`;
    $('rank-key').textContent = baseline
      ? `Big two-head (${baseline.id}) sets 100% at ${baseline[metric].toFixed(6)} LogLoss. Both gaps use percentage points (pp) on this scale. Negative means lower loss. Size best compares within Big, Small or Tiny.`
      : 'The Big two-head reference is unavailable for this metric. Gaps are unavailable.';
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.head === metric)));
    $('ranking').tBodies[0].innerHTML = visible.map((r, i) => `<tr>
      <td class="rank">${i + 1}</td>
      <th scope="row">${r.size} ${r.curve === null ? 'Instant-Only' : 'two-head'} <small>${r.name} (${r.id})</small></th>
      <td class="selected"><time datetime="${r.date}">${selected.format(new Date(r.date))}</time></td>
      <td class="loss" data-label="LogLoss">${r.loss.toFixed(6)}</td>
      <td data-label="vs size best">${difference(r.vsSize)}</td>
      <td data-label="vs Big two-head">${difference(r.vsBig)}</td>
    </tr>`).join('');
    $('rank-count').textContent = `${visible.length} of ${rows.length} models · ranked by point estimate`;
    more.hidden = rows.length <= 5;
    more.textContent = expanded ? 'Show top 5' : 'Show all ' + rows.length;
    more.setAttribute('aria-expanded', String(expanded));
  }
  buttons.forEach(b => b.addEventListener('click', () => { metric = b.dataset.head; expanded = false; update(); }));
  size.addEventListener('change', () => { expanded = false; update(); });
  more.addEventListener('click', () => { expanded = !expanded; update(); });
  update();
}
