// Run from the repository root with node --test scripts/test_factory_page.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { isRecent, resultWindow, isOpenItem, isPastPlan, rankModels } from '../pages/factory/data.js';
import { tag } from '../pages/factory/ui.js';

const read = file => readFileSync(file, 'utf8');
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

test('the published shortlist has a baseline and a size winner for every ranked row', () => {
  const { leaders } = JSON.parse(read('pages/data/factory.json'));
  for (const head of ['instant', 'curve']) {
    const { rows, baseline } = rankModels(leaders.ranking, head);
    assert.ok(baseline && baseline[head] > 0);
    for (const row of rows) {
      assert.ok(Number.isFinite(row.vsBig) && row.vsSize >= 0);
      assert.ok(rows.some(other => other.size === row.size && other.vsSize === 0));
      assert.ok(Number.isFinite(Date.parse(row.date)));
    }
  }
});

test('the overview keeps active plans and open work, including a missing job type', () => {
  assert.equal(tag(undefined), '');
  for (const state of ['running', 'waiting', 'partial', 'planned']) assert.equal(isPastPlan({ state }), false);
  for (const state of ['done', 'hold', 'dropped']) assert.equal(isPastPlan({ state }), true);
  for (const status of ['next', 'idea']) assert.equal(isOpenItem({ status }), true);
  for (const status of ['done', 'parked', 'dropped']) assert.equal(isOpenItem({ status }), false);
});

test('each panel has a unique menu label, a renderer and working local links', () => {
  const pages = ['factory.html', 'factory-archive.html'];
  const checked = new Set();
  function checkModule(file) {
    if (checked.has(file)) return;
    checked.add(file);
    const src = read(file);
    for (const [, path] of src.matchAll(/from ['"](\.\/.+?)['"]/g)) {
      checkModule(resolve(dirname(file), path));
    }
  }
  for (const page of pages) {
    const html = read('pages/' + page);
    const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(match => match[1]);
    assert.equal(new Set(ids).size, ids.length, 'duplicate id on ' + page);
    const entry = html.match(/<script type="module" src="(.+?)"/)[1];
    checkModule(resolve('pages', entry));
    const app = read('pages/' + entry);
    const panels = [...html.matchAll(/<(?:section|details) class="panel[^"]*"[^>]*>/g)];
    assert.ok(panels.length > 0);
    const labels = new Set();
    for (const [panel] of panels) {
      const id = panel.match(/id="(.+?)"/)?.[1];
      const label = panel.match(/data-nav="(.+?)"/)?.[1];
      assert.ok(label && id && !labels.has(label), panel);
      labels.add(label);
      assert.ok(app.includes(id + ':') || app.includes("'" + id + "':"), 'missing renderer for ' + id);
    }
    for (const [, target, id] of html.matchAll(/href="(factory(?:-archive)?\.html)?#([^"]+)"/g)) {
      assert.ok(read('pages/' + (target || page)).includes('id="' + id + '"'), 'broken link to ' + id);
    }
    for (const target of pages) assert.ok(html.includes('href="' + target + '"'));
  }
});
