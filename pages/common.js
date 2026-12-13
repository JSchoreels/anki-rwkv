// Shared theme for the interactive pages and the static guides.
(() => {
  'use strict';
  const root = document.documentElement;
  try { const t = localStorage.getItem('r01-theme'); if (t) root.dataset.theme = t; } catch (e) { /* ignore */ }

  const btn = document.getElementById('theme');
  if (btn) {
    btn.addEventListener('click', () => {
      const cur = root.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
      const next = cur === 'dark' ? 'light' : 'dark';
      root.dataset.theme = next;
      try { localStorage.setItem('r01-theme', next); } catch (e) { /* ignore */ }
    });
  }
})();
