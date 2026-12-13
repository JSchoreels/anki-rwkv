import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { after, test } from 'node:test';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createServer } from 'vite';

// Use Vite's TSX transform to exercise the actual components before deployment.
const vite = await createServer({
  configFile: false, publicDir: false, appType: 'custom',
  server: { middlewareMode: true, hmr: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});
after(() => vite.close());
const { isRecent, resultWindow, isOpenItem, isPastPlan, rankModels } = await vite.ssrLoadModule('/src/data.ts');
const { Dashboard } = await vite.ssrLoadModule('/src/Page.tsx');
const { overview } = await vite.ssrLoadModule('/src/OverviewPanels.tsx');
const { archive } = await vite.ssrLoadModule('/src/ArchivePanels.tsx');
const { Tag, Text } = await vite.ssrLoadModule('/src/ui.tsx');
const snapshot = JSON.parse(readFileSync('../pages/data/factory.json', 'utf8'));
const render = (page, data = snapshot) => renderToStaticMarkup(createElement(Dashboard, { page, data }));

const models = [
  { id: 'SM187', size: 'Big', instant: 0.25, curve: 0.32 },
  { id: 'Big Instant', size: 'Big', instant: 0.245, curve: null },
  { id: 'Tiny Instant', size: 'Tiny', instant: 0.248, curve: null },
  { id: 'Tiny both', size: 'Tiny', instant: 0.253, curve: 0.31 }
];

test('the category is the size and head, with one Big reference for both pp gaps', () => {
  const full = rankModels(models, 'instant').rows;
  assert.equal(full[0].vsSize, 0);
  assert.equal(full[0].vsBig.toFixed(3), '-2.000');
  const tiny = rankModels(models, 'instant', 'Tiny').rows;
  assert.deepEqual(tiny, full.filter(row => row.size === 'Tiny'));
  assert.equal(tiny[0].vsSize, 0);
  assert.equal(tiny[1].vsSize.toFixed(3), '2.000');
  assert.equal(tiny[1].vsBig.toFixed(3), '1.200');
  const curve = rankModels(models, 'curve').rows;
  assert.equal(curve.length, 2);
  assert.equal(curve[0].vsBig.toFixed(3), '-3.125');
  assert.equal(curve[1].vsBig, 0);
  assert.equal(rankModels(models.slice(1), 'instant').rows[0].vsBig, null);
});

test('48 hours uses elapsed time across clock changes, with a precise cutoff', () => {
  const ended_at = '2026-10-24T11:00:00+02:00';
  const cutoff = Date.parse('2026-10-26T10:00:00+01:00');
  assert.equal(resultWindow, 172800000);
  assert.equal(isRecent({ ended_at }, cutoff - 1), true);
  assert.equal(isRecent({ ended_at }, cutoff), false);
  assert.equal(isRecent({ ended_at }, Date.parse(ended_at) - 1), false);
  assert.equal(isRecent({ auto: true, first_seen: ended_at }, cutoff - 1), true);
  assert.equal(isRecent({ date: '10-24' }, cutoff - 1), false);
  assert.equal(isRecent({ ended_at: 'invalid' }, cutoff), false);
});

test('the overview keeps active plans and open work, including a missing job type', () => {
  assert.equal(renderToStaticMarkup(createElement(Tag)), '');
  for (const state of ['running', 'waiting', 'partial', 'planned']) assert.equal(isPastPlan({ state }), false);
  for (const state of ['done', 'hold', 'dropped']) assert.equal(isPastPlan({ state }), true);
  for (const status of ['next', 'idea']) assert.equal(isOpenItem({ status }), true);
  for (const status of ['done', 'parked', 'dropped']) assert.equal(isOpenItem({ status }), false);
});

test('both pages render the snapshot with every panel in the local menu exactly once', () => {
  const overviewHTML = render(overview);
  const archiveHTML = render(archive);
  const pages = new Map([['factory.html', overviewHTML], ['factory-archive.html', archiveHTML]]);
  for (const [file, html] of pages) {
    const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]);
    assert.equal(new Set(ids).size, ids.length, 'duplicate id on ' + file);
    const menu = html.match(/<nav class="secnav"[^>]*>(.*?)<\/nav>/s)[1];
    const links = [...menu.matchAll(/href="#([^"]+)"/g)].map(match => match[1]);
    const sections = [...html.matchAll(/<(?:section|details) id="([^"]+)" class="panel/g)].map(match => match[1]);
    assert.deepEqual(links, sections);
    assert.ok(links.length >= 4);
    for (const [, target, id] of html.matchAll(/href="(factory(?:-archive)?\.html)?#([^"]+)"/g)) {
      assert.ok(pages.get(target || file).includes('id="' + id + '"'), 'broken link to ' + id);
    }
    for (const target of pages.keys()) assert.ok(html.includes('href="' + target + '"'));
    assert.doesNotMatch(html, />undefined</);
  }
  assert.ok(overviewHTML.includes('id="recent-results"'));
  assert.ok(!overviewHTML.includes('id="headline"'));
  assert.ok(archiveHTML.includes('id="headline"'));
  assert.ok(archiveHTML.includes('id="excluded-cards"'));
});

test('missing optional panels disappear from navigation and data stays escaped', () => {
  const html = render(overview, { ...snapshot, roadmap: undefined, leaders: undefined });
  assert.ok(!html.includes('href="#sec-roadmap"'));
  assert.ok(!html.includes('href="#leaderboard"'));
  assert.ok(html.includes('href="#sec-now"'));
  const markup = renderToStaticMarkup(createElement(Text, { value: '<strong>Approved</strong> <b>literal</b>' }));
  assert.equal(markup, '<strong>Approved</strong> &lt;b&gt;literal&lt;/b&gt;');
});

test('the published shortlist has a baseline and a size winner for every ranked row', () => {
  for (const head of ['instant', 'curve']) {
    const { rows, baseline } = rankModels(snapshot.leaders.ranking, head);
    assert.ok(baseline && baseline.loss > 0);
    for (const row of rows) {
      assert.ok(Number.isFinite(row.vsBig) && row.vsSize >= 0);
      assert.ok(rows.some(other => other.size === row.size && other.vsSize === 0));
      assert.ok(Number.isFinite(Date.parse(row.date)));
    }
  }
});
