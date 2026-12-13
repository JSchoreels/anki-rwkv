const KIND = { 'gpu-train': 'GPU training', 'gpu-score': 'GPU scoring', 'gpu-speed': 'GPU speed', 'gpu-check': 'GPU checks', gpu: 'GPU', cpu: 'CPU analysis', collection: 'own collection', break: 'break', next: 'next', eval: 'evaluation' };
export const tag = (k) => k ? `<span class="tag ${k}">${KIND[k] || k}</span>` : '';
export const trk = (t) => (t ? ` <span class="tag trk">${t}</span>` : '');
export const name = (n, id, t) => `${n}${id && !n.includes('(' + id + ')') ? ` <span class="id">(${id})</span>` : ''}${trk(t)}`;
export const $ = (id) => document.getElementById(id);
export const T = (id, head, rows) => {
  $(id).innerHTML = `<thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody>`;
};
export const chips = (elId, items, all, key, onPick, initial = 'all') => {
  const f = $(elId);
  ['all', ...items].forEach((k) => {
    const b = document.createElement('button');
    const count = k === 'all' ? all.length : all.filter((r) => r[key] === k).length;
    b.type = 'button'; b.className = 'chip'; b.textContent = `${KIND[k] || k} (${count})`;
    b.setAttribute('aria-pressed', String(k === initial));
    b.addEventListener('click', () => { f.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-pressed', 'false')); b.setAttribute('aria-pressed', 'true'); onPick(k); });
    f.appendChild(b);
  });
};
export const none = (v) => v === null || v === undefined;
export const ll = (v, p) => (none(v) && none(p)) ? '&ndash;'
  : `${none(v) ? '' : v.toFixed(v < 0.4 ? 5 : 4)}${none(p) ? '' : ` <span class="pct${p <= 1.0 ? ' good' : ''}">${p > 0 ? '+' : ''}${p.toFixed(2)}%</span>`}`;

export function pager(id, label, pageSize, draw) {
  const box = $(id);
  box.innerHTML = `<span aria-live="polite"></span>
    <div><button class="btn" type="button" aria-label="Previous page of ${label}">Previous</button>
    <select class="btn" aria-label="Page of ${label}"></select>
    <button class="btn" type="button" aria-label="Next page of ${label}">Next</button></div>`;
  const [prev, next] = box.querySelectorAll('button');
  const select = box.querySelector('select');
  const count = box.querySelector('span');
  let rows = [], page = 0;

  function show(index) {
    const pages = Math.ceil(rows.length / pageSize);
    page = Math.max(0, Math.min(index, pages - 1));
    const start = page * pageSize;
    const slice = rows.slice(start, start + pageSize);
    select.parentElement.hidden = pages < 2;
    select.value = String(page);
    prev.disabled = page === 0;
    next.disabled = page + 1 >= pages;
    count.textContent = rows.length
      ? `${start + 1}–${start + slice.length} of ${rows.length} ${label}`
      : `No matching ${label}.`;
    draw(slice);
  }
  prev.onclick = () => show(page - 1);
  next.onclick = () => show(page + 1);
  select.onchange = () => show(Number(select.value));
  return (list, keepPage = false) => {
    rows = list;
    const pages = Math.ceil(rows.length / pageSize);
    select.replaceChildren(...Array.from({ length: pages }, (_, i) =>
      new Option(`${i + 1} / ${pages}`, String(i))));
    show(keepPage ? page : 0);
  };
}
