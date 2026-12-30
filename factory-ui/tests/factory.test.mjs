import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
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
const { isRecent, resultWindow, isOpenItem, isPastPlan, parseSnapshot, rankModels, resultSearchText } =
  await vite.ssrLoadModule('/src/data.ts');
const { Dashboard } = await vite.ssrLoadModule('/src/Page.tsx');
const { overview } = await vite.ssrLoadModule('/src/OverviewPanels.tsx');
const { layout, edgePath } = await vite.ssrLoadModule('/src/JobGraph.tsx');
const { timing, status, openJobs, origin } = await vite.ssrLoadModule('/src/jobView.ts');
const { historyEntries, historyGroups, historicalGraph } = await vite.ssrLoadModule('/src/historyEntries.ts');
const { buildGraph, projectGraph, defaultFilters } = await vite.ssrLoadModule('/src/graphModel.ts');
const { archive } = await vite.ssrLoadModule('/src/ArchivePanels.tsx');
const { Filters, Tag, Text } = await vite.ssrLoadModule('/src/ui.tsx');
const { checkpointStatus, ForkStatus, forkStatus } = await vite.ssrLoadModule('/src/ForkStatus.tsx');
const snapshot = parseSnapshot(readFileSync('../pages/data/factory.json', 'utf8'), entity => entity);
const render = (page, data = snapshot) => renderToStaticMarkup(createElement(Dashboard, { page, data }));

test('history retains each source record, distinguishes IDs and filters before grouping', () => {
  const rows = [
    {id:'SM20',name:'Earlier test',date:'10-15',takeaway:'Uncertain'},
    {id:'SM20',name:'Another round',ended_at:'2026-10-31T23:45:00Z'},
    {id:'SM205',name:'Small Instant',ended_at:'2026-12-03T08:30:01+01:00'},
    {name:'Untitled',date:'10-15'}, {name:'Untitled',date:'10-15'},
  ];
  const jobs = [{id:'SM20',what:'Compare scores',state:'done',ended_at:'2026-11-02T18:00+01:00'},
    {id:'PENDING',state:'hold'}];
  const entries = historyEntries(rows,jobs,[{id:'PENDING',state:'held'},{id:'SM20',state:'done',title:'Review'}]);
  const filter = {query:'',month:'',source:'all'};
  const all = historyGroups(entries,filter);
  assert.equal(entries.length,7);
  assert.equal(all.length,4);
  assert.equal(all[0][0],'SM205');
  assert.equal(all[1][1].length,4);
  assert.equal(historyGroups(entries,{...filter,query:'sm20'})[0][0],'SM20');
  const november = historyGroups(entries,{...filter,month:'2026-11',source:'results'});
  assert.equal(november.length,1);
  assert.equal(november[0][1].length,1);
  assert.equal(november[0][1][0].day,'2026-11-01');
  const earlier = historyGroups(entries,{...filter,query:'uncertain'})[0][1][0];
  assert.equal(earlier.day,'2026-10-15');
  assert.ok(Number.isNaN(earlier.stamp));
  assert.equal(historyGroups(entries,{...filter,source:'jobs'})[0][1].length,1);
});

test('anonymous records keep stable identities when new reports are inserted', () => {
  const first={name:'Anonymous first',date:'10-15',takeaway:'one'};
  const second={name:'Anonymous second',date:'10-16',takeaway:'two'};
  const filter={query:'',month:'',source:'all'};
  const keys=rows=>new Map(historyGroups(historyEntries(rows,[],[]),filter).map(([id,entries])=>[entries[0].title,id]));
  const before=keys([first,second]);
  const after=keys([{id:'NEW',name:'Newer report',date:'2026-12-17',ended_at:'2026-12-17T10:00:00Z'},second,first]);
  assert.equal(after.get('Anonymous first'),before.get('Anonymous first'));
  assert.equal(after.get('Anonymous second'),before.get('Anonymous second'));
  const duplicates=historyGroups(historyEntries([first,first],[],[]),filter).map(([id])=>id);
  assert.equal(new Set(duplicates).size,2);
});

test('long dependencies run through a row gutter instead of intermediate cards', () => {
  const short=edgePath({x:0,y:0},{x:1,y:0});
  const long=edgePath({x:0,y:0},{x:3,y:0});
  assert.match(short,/ C/);
  assert.match(long,/ V158 H/);
});

test('historical nodes retain the whole snapshot and only documented edges', () => {
  const all = historyEntries(snapshot.results,snapshot.plan,snapshot.graph?.milestones ?? []);
  const {nodes} = historicalGraph(all, snapshot.graph?.milestones ?? [], {query:'',month:'',source:'all'});
  const records = nodes.flatMap(n => n.rows);
  assert.equal(records.filter(r => r.result).length,snapshot.results.length);
  assert.equal(records.filter(r => r.plan).length,snapshot.plan.filter(p => p.state === 'done').length);
  assert.equal(records.filter(r => r.milestone).length,snapshot.graph?.milestones?.filter(m => m.state === 'done').length ?? 0);
  const index = new Map(nodes.map(n => [n.id,n]));
  assert.equal(index.size,nodes.length);
  for (const n of nodes) for (const id of n.needs) {
    assert.ok(n.sources[id]);
    assert.ok(index.get(id).level < n.level);
  }
  const grid = layout(nodes,true,true);
  assert.equal(new Set([...grid.pos.values()].map(({x,y})=>x+','+y)).size,nodes.length);
  assert.ok(index.get('SM205').needs.includes('SM185'));
  assert.ok(index.get('SM231').needs.includes('SM205'));
  assert.ok(index.get('SM232').needs.includes('SM231'));
  assert.ok(index.get('SM57').rows.filter(r=>r.result).length > 1);
});

test('similar IDs and references do not generate links or change historical outcomes', () => {
  const entries = historyEntries([
    {id:'X',name:'Repeat SM185',date:'2026-10-19'},
    {id:'X-2',name:'Repeat X',date:'2026-10-20'},
    {id:'SM205',name:'Small Instant',date:'2026-12-06'},
    {id:'SM185',name:'Sessions',date:'2026-11-30'},
  ],[],[]);
  const current = [{id:'X',title:'New work',state:'held',needs:[]}];
  const filter = {query:'',month:'',source:'all'};
  const all = historicalGraph(entries,current,filter);
  assert.deepEqual(all.nodes.find(n=>n.id==='X-2').needs,[]);
  const october = historicalGraph(entries,current,{...filter,month:'2026-10'});
  assert.equal(october.nodes.find(n=>n.id==='X').milestone,undefined);
  const december = historicalGraph(entries,current,{...filter,month:'2026-12'});
  assert.deepEqual(december.nodes[0].needs,[]);
  assert.equal(historicalGraph(entries,current,{...filter,query:'nothing-found'}).nodes.length,0);
});

test('one projection retains every result, genuine memberships and documented links', () => {
  const model = buildGraph(snapshot.graph,snapshot.results,snapshot.plan);
  assert.equal(model.assigned+model.unassigned,snapshot.results.length);
  assert.equal(model.tasks.flatMap(n=>n.rows).filter(r=>r.result).length,snapshot.results.length);
  assert.equal(new Set(model.tasks.map(n=>n.id)).size,model.tasks.length);
  const causal = model.milestones.find(n=>n.id==='SM232');
  assert.equal(causal.initiative,'scheduling');
  assert.ok(causal.members.includes('SM232-TRAIN'));
  assert.ok(causal.members.includes('SM232-SCORE'));
  assert.ok(causal.members.includes('SM232'));
  const pilot = model.milestones.find(n=>n.id==='SM229');
  assert.ok(pilot.members.includes('SM229-CLOCK'));
  assert.ok(!model.milestones.some(n=>n.id==='SM229-CLOCK'));
  assert.ok(model.tasks.find(n=>n.id==='SM205').needs.includes('SM185'));
  const guessed = model.tasks.find(n=>n.id==='SM229-CLOCK');
  assert.ok(!guessed.needs.includes('SM229')); // no edge solely from membership or ID
  for (const n of [...model.milestones,...model.tasks]) for (const id of n.needs) assert.ok(n.sources[id]);
});

test('time, granularity and other filters work independently and keep unknown history reachable', () => {
  const now=Date.parse('2026-12-17T12:00:00Z');
  const task=(id,state,needs=[])=>({id,title:id,action:'Action',state,needs,level:0,effective:1,priority:1,lane:'CPU',ticket:null,reason:''});
  const graph={version:1,ready:[],alerts:[],paused:false,nodes:[task('TRAIN','running'),task('SCORE','done',['TRAIN'])],
    milestones:[{...task('SM232','running'),title:'Causal Small',goal:'Scheduling',sizes:['Small'],members:['TRAIN','SCORE']}]};
  const results=[{id:'SM232',name:'Causal Small',track:'accuracy',date:'12-16',ended_at:'2026-12-16T12:00:00Z'},
    {id:'OLDER',name:'Old review',track:'speed',date:'10-15'},
    {id:'RECENT',name:'Recent Tiny review',track:'speed',date:'12-16',ended_at:'2026-12-16T12:00:00Z'}];
  const model=buildGraph(graph,results,[]);
  const view=(patch,focus='',branch='')=>projectGraph(model,{...defaultFilters,...patch},now,focus,branch);
  assert.ok(view({}).some(n=>n.id==='SM232'));
  assert.ok(view({}).some(n=>n.id==='__unassigned' && n.members.includes('RECENT')));
  assert.ok(!view({}) .find(n=>n.id==='__unassigned').members.includes('OLDER'));
  assert.deepEqual(view({period:'open'}).map(n=>n.id),['SM232']);
  assert.ok(view({period:'all',view:'tasks'}).some(n=>n.id==='OLDER'));
  assert.ok(!view({period:'7d',view:'tasks'}).some(n=>n.id==='OLDER'));
  assert.ok(view({period:'all',query:'OLDER'}).find(n=>n.id==='__unassigned'));
  assert.ok(view({period:'all',view:'tasks',query:'Causal Small'},'SM232').some(n=>n.id==='TRAIN'));
  assert.ok(!view({period:'all',goal:'Training speed'}).some(n=>n.id==='SM232'));
  assert.ok(view({period:'all',size:'Small'}).some(n=>n.id==='SM232'));
  assert.ok(!view({period:'all',status:'done'}).some(n=>n.id==='SM232'));
  assert.deepEqual(view({period:'open',view:'tasks'},'','SCORE').map(n=>n.id),['TRAIN','SCORE']);
  assert.deepEqual(view({period:'all',view:'tasks',status:'running'}).map(n=>n.id),['TRAIN']);
});

test('model names and IDs find open milestones as well as their tasks', () => {
  const task = {id:'VERIFY', title:'Check the loader', state:'ready', needs:[], level:0, priority:1};
  const model = buildGraph({nodes:[task], milestones:[{...task, id:'PAIR', title:'Queue stability',
    members:['VERIFY'], models:['Previous Small (SM113)'], sizes:['Small']}]},[],[]);
  for (const [view,id] of [['milestones','PAIR'],['tasks','VERIFY']]) {
    for (const query of ['SM113','previous small']) {
      assert.deepEqual(projectGraph(model,{...defaultFilters,query,view},Date.now()).map(n=>n.id),[id]);
    }
  }
});

test('time windows respect exact timestamps and date-only Brussels records across midnight', () => {
  const now = Date.parse('2026-12-17T23:15:00Z');
  const results = [
    {id:'START',ended_at:'2026-12-16T23:15:00Z'}, {id:'OLD',ended_at:'2026-12-16T23:14:59Z'},
    {id:'FUTURE',ended_at:'2026-12-17T23:15:01Z'}, {id:'TODAY',date:'2026-12-18'},
    {id:'EARLIER',date:'2026-12-16'}, {id:'UNKNOWN'},
  ].map(r=>({...r,name:r.id,track:'speed'}));
  const model = buildGraph({nodes:[]},results,[]);
  const ids = period => projectGraph(model,{...defaultFilters,period,view:'tasks'},now).map(n=>n.id).sort();
  assert.deepEqual(ids('24h'),['START','TODAY']);
  assert.equal(ids('all').length,results.length);
});

test('only external requirements count as blocked, and only real tickets count as queued', () => {
  const task=(id,state,extra={})=>({id,title:id,action:'Action',state,needs:[],level:0,effective:1,priority:1,lane:'CPU',ticket:null,reason:'',...extra});
  const graph={version:1,ready:[],alerts:[],paused:false,nodes:[
    task('READY','ready'),task('RUN','running'),task('QUEUED','queued',{ticket:'123456'}),
    task('BLOCK','held',{owner:'Data provider',resume_when:'Data available'}),
    task('HOLD','held',{user_action:'Approve'}),task('DEPENDENCY','waiting',{wait_for:'dependencies',blocked_by:['BLOCK']}),
    task('PAUSE','waiting',{wait_for:'pause'}),task('QUIET','waiting',{wait_for:'window'}),
    task('NO-TICKET','queued'),task('FAILED','failed'),task('STALE','stale'),
  ]};
  const model=buildGraph(graph,[],[]);
  const ids=status=>projectGraph(model,{...defaultFilters,view:'tasks',status},Date.now()).map(n=>n.id);
  assert.deepEqual(ids('ready'),['READY']);
  assert.deepEqual(ids('running'),['RUN']);
  assert.deepEqual(ids('queued'),['QUEUED']);
  assert.deepEqual(ids('blocked'),['BLOCK']);
  assert.deepEqual(ids('held'),['HOLD']);
  assert.deepEqual(ids('waiting'),['DEPENDENCY','PAUSE','QUIET','NO-TICKET']);
  assert.deepEqual(ids('failed'),['FAILED']);
  assert.deepEqual(ids('stale'),['STALE']);
});

test('job statuses distinguish decisions, external gates, dependencies, and tickets', () => {
  assert.equal(status({state:'held'}), 'Waiting');
  assert.equal(status({state:'held',owner:'Data provider',resume_when:'Data available'}), 'Blocked');
  assert.equal(status({state:'held',user_action:'Approve a new round'}), 'On hold');
  assert.equal(status({state:'waiting',blocked_by:['UPSTREAM']}), 'Waiting');
  assert.equal(status({state:'waiting',wait_for:'dependencies'}), 'Waiting');
  assert.equal(status({state:'waiting',wait_for:'lane',lane:'CPU'}), 'Waiting for CPU');
  assert.equal(status({state:'queued',ticket:'123456'}), 'Queued');
  const nodes = [{id:'AA',needs:[],state:'done',level:0},{id:'BB',needs:['AA'],level:1},
    {id:'CC',needs:['AA','BB'],level:2}];
  assert.deepEqual(openJobs(nodes).map(n => [n.id,n.level,n.needs]), [['BB',0,[]],['CC',1,['BB']]]);
  assert.deepEqual(nodes[2].needs,['AA','BB']);
  const trial = {id:'AA',ref:'SM232',needs:[]};
  assert.match(origin(nodes[1],[trial],[]), /Downstream of Experiment \(SM232\)/);
});

test('job times use Brussels time, real receipt clocks and only known ETAs', () => {
  const job = {state:'done',started_at:'2026-12-17T14:16:21Z',ended_at:'2026-12-17T15:22:02Z'};
  assert.match(timing(job).compact,/15:16–16:22/);
  assert.match(timing(job).detail,/Started .*15:16:21.*Ended .*16:22:02/);
  assert.match(timing({state:'claimed',assigned_at:'2026-06-10T10:01:00Z'}).detail,/Assigned .*12:01:00/);
  assert.match(timing({state:'held',members:['AA','BB'],assigned_at:'2026-06-10T10:01:00Z'}).detail,/First step assigned .*12:01:00/);
  assert.match(timing({state:'done'}).detail,/unavailable/);
  const eta = {state:'waiting',eta_at:'2026-12-17T12:06:00Z'};
  assert.match(timing(eta,0).compact,/ETA .*13:06/);
  assert.equal(timing(eta,Date.parse('2026-12-18T00:00:00Z')).compact,'');
  assert.equal(timing({state:'held',minutes:60}).compact,'');
});

test('reserve distinguishes assigned CPU work, available GPU time and approval gates', () => {
  const node = {id:'TASK',title:'Replay order',needs:[],level:0,state:'claimed',priority:2,effective:2,lane:'CPU'};
  const nodes=[node,{...node,id:'GATE',state:'held',user_action:'Approve a timed study'}];
  const reserve={gpu_minutes:1475,target_minutes:1440,gpu_jobs:['FUTURE'],shortfall_minutes:0,
    cpu_milestones:3,cpu_target:3,watchdog:'active',needs_refill:true};
  const graph={version:1,nodes,ready:[],alerts:[],reserve};
  const page=()=>render(overview,{...snapshot,graph,now:[],waiting:[],results:[],plan:[]});
  const html=page();
  assert.match(html,/GPU reserve · 24h 35m of 24h minimum/);
  assert.match(html,/Watchdog · active/);
  assert.match(html,/CPU assigned · Replay order/);
  assert.match(html,/Refill due/);
  assert.match(html,/Approve a timed study/);
  assert.doesNotMatch(html,/No running queue ticket/);
  Object.assign(reserve,{gpu_minutes:0,shortfall_minutes:1440,watchdog:'overdue',gpu_jobs:[]});
  assert.match(page(),/24h short/);
  assert.match(page(),/Watchdog · overdue/);
});

test('milestones keep tasks out of the overview and retain a way to inspect them', () => {
  const node = {id:'TASK',title:'Brief check',needs:[],level:0,state:'held',priority:2,effective:2,lane:'CPU'};
  const milestone = {...node, id:'SM230-STATE',title:'Small fallback',models:['Prior Small (SM113)','Current Small (SM205)'],
    focus:'TASK',members:['TASK'],completed:0,goal:'Scheduling',sizes:['Small']};
  const done = {...milestone,id:'PAST',state:'done',title:'Closed milestone'};
  const graph = {version:1,nodes:[node],milestones:[done,milestone],ready:[],alerts:[]};
  const html = render(overview,{...snapshot,graph,results:[],plan:[]});
  assert.equal((html.match(/class="job-node/g) ?? []).length,1);
  assert.match(html,/data-goal="Scheduling"><span>Scheduling<\/span><span>Small<\/span>/);
  assert.match(html,/Small fallback \(SM230-STATE\)/);
  assert.match(html,/View tasks/);
  assert.match(html,/SM113 \+ SM205/);
  assert.match(html,/1 task/);
  assert.doesNotMatch(html,/Brief check/);
  const dataset = {...milestone,goal:'Data quality',sizes:[],models:[]};
  assert.match(render(overview,{...snapshot,graph:{...graph,milestones:[dataset]},results:[],plan:[]}),/Data quality<\/span><span>Dataset/);
});

test('inspector shows only actionable decisions and links to the cause of a wait', () => {
  const task=(id,state,extra={})=>({id,title:'Task '+id,action:'Inspect',state,needs:[],level:0,
    effective:1,priority:1,lane:'CPU',ticket:null,reason:'',...extra});
  const graph={version:1,ready:[],alerts:[],paused:false,nodes:[
    task('OLD','done',{ended_at:'2026-01-01T10:00:00Z'}),
    task('WAIT','held',{needs:['OLD'],level:1,user_action:'Approve a specific comparison'}),
  ]};
  const html=render(overview,{...snapshot,graph,results:[],plan:[]});
  assert.match(html,/Needs your input · Approve a specific comparison/);
  assert.match(html,/Requires.*Task OLD/);
  assert.doesNotMatch(html,/data-job-id="OLD"/);
  graph.nodes[1].blocked_by=['OLD'];
  const pending=render(overview,{...snapshot,graph,results:[],plan:[]});
  assert.match(pending,/Waiting on.*Task OLD/);
  assert.doesNotMatch(pending,/Approve a specific comparison/);
  graph.nodes=[task('EXT','held',{owner:'Data provider',resume_when:'Data available'})];
  const external=render(overview,{...snapshot,graph,results:[],plan:[]});
  assert.match(external,/External owner · Data provider/);
  assert.match(external,/To resume · Data available/);
});

test('the milestone inspector names the generated prerequisite and its dependent', () => {
  const step={id:'PREP',title:'Build runner',lane:'CPU',prepares:'TEST',needs:[],level:0,
    effective:1,priority:1,state:'ready',reason:'',action:'Compare outputs'};
  const dependent={...step,id:'TEST',title:'Test',prepares:undefined,needs:['PREP'],level:1,state:'waiting'};
  const graph={version:1,ready:['PREP'],alerts:[],paused:false,nodes:[step,dependent]};
  const milestone={...step,id:'TRIAL',prepares:undefined,title:'Qualification',members:['PREP','TEST'],
    focus:'PREP',goal:'Training speed',sizes:['Tiny']};
  const inspect=graph=>render(overview,{...snapshot,graph,results:[],plan:[]});
  assert.match(inspect({...graph,milestones:[milestone]}),/Factory prerequisite .*Build runner \(PREP\)/);
  assert.match(inspect(graph),/Factory prerequisite for .*Test \(TEST\)/);
});

test('job graph renders a diamond with a ready task and the complete dependency menu', () => {
  const task = (id, level, needs, state) => ({
    id, level, needs, state, title: 'Test ' + id, action: 'Inspect <proof>',
    lane: 'CPU', priority: 2, effective: 1, minutes: 5, ticket: null, reason: '',
  });
  const nodes = [{...task('ROOT',0,[],'done'),ended_at:new Date().toISOString()}, task('LEFT',1,['ROOT'],'ready'),
    task('RIGHT',1,['ROOT'],'held'), task('END',2,['LEFT','RIGHT'],'waiting')];
  const graph = {version:1, nodes, ready:['LEFT'], alerts:['unclaimed:LEFT'], paused:false};
  const html = render(overview, {...snapshot,graph,results:[],plan:[]});
  assert.match(html, /href="#jobs"/);
  assert.match(html, /aria-haspopup="dialog"[^>]*title="Expand job graph"/);
  assert.equal((html.match(/class="job-node/g) ?? []).length, 4);
  assert.equal((html.match(/class="job-edge/g) ?? []).length, 4);
  assert.match(html, /Available, awaiting pickup/);
  assert.match(html, /Inspect &lt;proof&gt;/);
  assert.equal(layout(nodes).height, 2);
  assert.equal(layout(nodes).width, 3);
  assert.doesNotMatch(render(overview,{...snapshot,graph:undefined}), /href="#jobs"/);
  assert.match(render(overview,{...snapshot,graph:{...graph,nodes:[]}}), /Dependency data is unavailable/);
});

test('session and rapid-rating results link to the published charts on both pages', () => {
  const charts = readFileSync('../docs/data-quality/index.html', 'utf8');
  for (const [id, anchor] of [['DQ10', 'sessions'], ['DQ09-CPU', 'review-flags']]) {
    const row = snapshot.results.find(r => r.id === id);
    const href = 'docs/data-quality/#' + anchor;
    assert.equal(row.link.href, href);
    assert.ok(charts.includes('id="' + anchor + '"'));
    assert.ok(resultSearchText(row).includes(row.link.text.toLowerCase()));
    for (const [page, age] of [[overview, 1000], [archive, resultWindow + 1000]]) {
      const results = [{ ...row, ended_at: new Date(Date.now() - age).toISOString() }];
      assert.ok(render(page, { ...snapshot, results }).includes('href="' + href + '"'));
    }
  }
});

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
  assert.equal(isRecent({ ended_at: '2026-10-25' }, cutoff), false);
  assert.equal(isRecent({ ended_at: '2026-10-25T10:00' }, cutoff), false);
  assert.equal(isRecent({ ended_at: '2026-10-25T10:00Z' }, cutoff), true);
  assert.equal(isRecent({ ended_at: 'invalid' }, cutoff), false);
});

test('rejects malformed shared data before React tries to display it', () => {
  const parse = data => parseSnapshot(JSON.stringify(data), entity => entity);
  for (const updated of [{ bad: true }, null, 'yesterday', '']) {
    assert.throws(() => parse({ updated, results: [] }), /Invalid factory snapshot/);
  }
  assert.throws(() => parse({ updated: snapshot.updated, results: {} }), /Invalid factory snapshot/);
});

test('fixed plans, manual tasks and linked queue entries keep names, times and IDs', () => {
  const html = render(overview, { ...snapshot,
    plan: [{ what: 'Fixed experiment', when: 'After scoring' }],
    now: [{ manual: true, what: 'Manual analysis', started: '09:00' }],
    waiting: [{ what: 'Fresh training', ticket: '001001-test', id: 'TEST1' }],
    recent: [{ what: 'Scoring (TEST2)', ticket: '001000-test', id: 'TEST2', exit: 0 }],
  });
  assert.match(html, /After scoring.*planned.*Fixed experiment/s);
  assert.match(html, /Manual analysis/);
  assert.match(html, /001001.*Fresh training.*\(TEST1\)/s);
  assert.equal(html.match(/\(TEST2\)/g)?.length, 1);
});

test('search finds readable evidence, excluding markup and JSON keys', () => {
  const row = {
    id: 'S1', name: 'Sample', kind: 'gpu', date: '01-01', takeaway: '<strong>Improved</strong> recall',
    detail: { verdict: 'Pass', notes: ['Same budget'], table: { head: ['Gain'], rows: [['2.1%']] } },
  };
  const text = resultSearchText(row);
  for (const term of ['s1', 'sample', 'improved recall', 'pass', 'same budget', 'gain', '2.1%']) {
    assert.ok(text.includes(term), term);
  }
  assert.doesNotMatch(text, /strong|verdict|notes|table|head|rows/);
  assert.match(render(archive, { ...snapshot, results: [row] }), /<strong>Improved<\/strong> recall/);
  const filters = renderToStaticMarkup(createElement(Filters, { items: ['gpu'], selected: 'gpu-train' }));
  assert.match(filters, /aria-pressed="true">GPU training \(0\)/);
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

const fromData = name => JSON.parse(readFileSync('../pages/data/' + name + '.json', 'utf8'));
const staticPage = (component, props) => renderToStaticMarkup(createElement(component, props));

test('each leader has verified fork status outside the scoring details', () => {
  const { leaders } = snapshot;
  const html = render(overview);
  const cards = [...html.matchAll(/<article class="leader">(.*?)<\/article>/gs)];
  assert.equal(cards.length, leaders.rows.length);
  for (const [i, pair] of leaders.rows.entries()) {
    const status = forkStatus(pair, leaders.tinyWeights[1]);
    assert.ok(status, 'Verify the Anki fork release for ' + pair.size + ' in ForkStatus.tsx');
    assert.ok(cards[i][1].includes(staticPage(ForkStatus, { status })));
  }
  assert.doesNotMatch(html, /still loads the earlier pairs|Changes from each Anki default/);
  assert.match(html, /earlier Anki defaults/);
});

test('build 126 separates bundled leaders from the active rollback', () => {
  const html = render(overview);
  assert.doesNotMatch(html, /releases\/tag\/[^"]*build\.125|Default<\/span> since/);
  for (const active of ['Legacy Big + SM99', 'SM118 + SM113', 'SM130th + SM130io']) assert.ok(html.includes(active));
  for (const pair of snapshot.leaders.rows) {
    const status = forkStatus(pair, snapshot.leaders.tinyWeights[1]);
    assert.equal(status.state, 'reverted');
    assert.match(staticPage(ForkStatus, { status }), /Bundled .*Reverted in .*build\.126/);
  }
  const statuses = snapshot.leaders.ranking.map(checkpointStatus);
  assert.equal(statuses.filter(s => s.state === 'reverted').length, 6);
  assert.equal(statuses.filter(s => s.state === 'pending').length, 6);
  assert.equal(statuses.filter(s => s.state === 'released' && !s.defaultSince).length, 5);
});

test('release labels require both exact model IDs and the Tiny blend', () => {
  for (const pair of snapshot.leaders.rows) {
    for (const i of [0, 1]) {
      const changed = pair.optional.with(i, pair.optional[i] + '-new');
      assert.equal(forkStatus({ ...pair, optional: changed }, snapshot.leaders.tinyWeights[1]), undefined);
    }
    if (pair.size === 'Tiny') assert.equal(forkStatus(pair, snapshot.leaders.tinyWeights[1] + .01), undefined);
  }
  const show = status => staticPage(ForkStatus, { status });
  assert.match(show(undefined), /Version unverified/);
  assert.match(show({ state: 'pending' }), /Not yet integrated/);
  assert.match(show({ state: 'main', commit: 'abc123' }), /anki\/commit\/abc123.*Unreleased/);
  const included = show({ state: 'released', included: 124 });
  assert.match(included, /Included in .*anki\/releases\/tag\/26\.11b1%2Bfsrs7\.build\.124/);
  assert.doesNotMatch(included, /Default/);
  const activated = show({ state: 'released', included: 124, defaultSince: 126 });
  assert.match(activated, /Default.*since .*anki\/releases\/tag\/26\.11b1%2Bfsrs7\.build\.126/);
});

test('individual release evidence covers every leaderboard row by trial, size and trained heads', () => {
  const keys = new Set();
  for (const row of snapshot.leaders.ranking) {
    const key = [row.id, row.size, row.curve === null ? 'instant' : 'both'].join('/');
    assert.ok(!keys.has(key), 'ambiguous checkpoint ' + key);
    keys.add(key);
    assert.ok(checkpointStatus(row), 'Verify the Anki fork status of ' + key + ' in ForkStatus.tsx');
  }
  const small = { id: 'SM197', size: 'Small', curve: null };
  assert.equal(checkpointStatus(small).included, 124);
  assert.equal(checkpointStatus({ ...small, size: 'Tiny', curve: .3 }).included, 124);
  assert.equal(checkpointStatus({ ...small, size: 'Tiny' }), undefined);
  assert.equal(checkpointStatus({ ...small, curve: .3 }), undefined);
  assert.equal(checkpointStatus({ ...small, id: 'SM197b' }), undefined);
  // The Small two-head shipped one build before the pair on the leader card.
  const twoHead = checkpointStatus({ id: 'SM195', size: 'Small', curve: .3 });
  assert.equal(twoHead.included, 124);
  assert.equal(twoHead.state, 'reverted');
  assert.equal(twoHead.revertedIn, 126);
});

test('every interactive URL has one source and one site menu entry', () => {
  const menu = JSON.parse(readFileSync('../pages/nav.json', 'utf8')).pages;
  for (const file of readdirSync('.').filter(name => name.endsWith('.html'))) {
    assert.equal(existsSync('../pages/' + file), false, 'static copy shadows ' + file);
    const url = file === 'index.html' ? './' : file;
    assert.equal(menu.filter(link => link.href === url).length, 1, 'check site navigation for ' + url);
  }
});

test('architecture and homepage describe the same 92-input preset and read-only queries', async () => {
  const { alex, small, features, streamBytes } = await vite.ssrLoadModule('/src/architecture.ts');
  const { Home } = await vite.ssrLoadModule('/src/Home.tsx');
  const { ModelExplorer } = await vite.ssrLoadModule('/src/ModelExplorer.tsx');
  const { memoryAt, SEQ } = await vite.ssrLoadModule('/src/examples.ts');
  assert.equal(features.length, 92);
  assert.equal(features[22][0], 'scaled_state');
  assert.equal(alex.total, 2762884);
  assert.equal(small.total, 331511);
  assert.equal(streamBytes(small, 'card', 2), 8.75 * 1024);
  assert.match(staticPage(Home), /331,511/);
  const html = staticPage(ModelExplorer);
  assert.match(html, /331,511/);
  assert.equal((html.match(/class="fcell/g) ?? []).length, 92);
  SEQ.forEach(([, value], i) => {
    if (!value) assert.deepEqual(memoryAt(i+1, 'delta', 0.9, 0.8), memoryAt(i, 'delta', 0.9, 0.8));
  });
});

test('training and speed pages render published metrics and completed runs stop refreshing', async () => {
  const { Run, active } = await vite.ssrLoadModule('/src/TrainingRun.tsx');
  const { SpeedReport } = await vite.ssrLoadModule('/src/SpeedCampaign.tsx');
  const base = fromData('train-8k');
  const html = staticPage(Run, { base });
  assert.equal(active({ status: 'finished' }), false);
  assert.equal(active({ status: 'training', mock: true }), false);
  assert.equal(active({ status: 'evaluating' }), true);
  assert.doesNotMatch(html, /NaN|undefined|Invalid Date/);
  const final = base.epochs.at(-1)?.evaluation?.final_test;
  if (final?.instant) assert.ok(html.includes(final.instant.LogLoss.weighted.toFixed(4)));
  const data = fromData('r01');
  const speed = staticPage(SpeedReport, { data });
  // Several experiment descriptions discuss NaN checks. Only inspect the plotted values.
  assert.doesNotMatch(speed, /(?:d|cx|cy|x|y|transform|width|height)="[^"]*(?:NaN|undefined|Infinity)/);
  const h = data.headline;
  assert.ok(speed.includes((h.accepted_reviews_per_second/h.baseline_reviews_per_second).toFixed(2) + '×'));
  assert.ok(speed.includes('id="ch-b"'));
});

test('donation projections start at the last measured value and the slower milestone decides', async () => {
  const { pace, fitProjection, checkProjection } = await vite.ssrLoadModule('/src/donationData.ts');
  const history = fromData('donations-history');
  const fit = fitProjection(history);
  const last = history.at(-1);
  assert.equal(fitProjection(history.slice(0, 3)), null);
  assert.equal(checkProjection([]), null);
  for (const curve of [fit.log, fit.lev]) {
    assert.ok(Math.abs(curve.f(Date.parse(last.t)) - last.reviews) < 0.001);
    assert.ok(curve.f(fit.end) >= last.reviews);
  }
  const rate = pace({ inventory_run:'2026-12-03', donations: { donors_with_reviews: 200, reviews_unique: 11000 },
    goals: { goals: [{ users_target: 250, reviews_target: 12500 }] } },
    { t:'2026-12-01', donors: 100, reviews: 10000 });
  assert.equal(rate.next.users, 1);
  assert.equal(rate.next.logs, 3);
  assert.equal(rate.next.total, 3);
});

test('missing consent or fewer than five public donors never show review counts or progress bars', async () => {
  const { DatasetGoals } = await vite.ssrLoadModule('/src/DonationCampaign.tsx');
  for (const [status, donors] of [['stale', 15], ['ok', 4]]) {
    const dataset = { status, donors, reviews: 91000, consents_as_of: '2026-12-01', goals: [
      { id:'1', name:'Milestone', users_pct:10, reviews_pct:20, users_target:1000, reviews_target:1000000 },
    ] };
    const html = staticPage(DatasetGoals, { dataset });
    assert.doesNotMatch(html, /91k|91,000|progressbar/);
    assert.match(html, status === 'ok' ? /Fewer than 5 donors/ : /Consent figures not updated/);
  }
});

test('the MIT models block shows progress, both comparisons and stays out of the way without data', () => {
  const score = (size, head, group, change, ci) => ({ size, head, group, users: 700, mit: 0.3734, anki: 0.3739, change, ci });
  const mit = {
    models: [
      { size: 'Tiny', id: 'SM247', state: 'done', epochs: 15, planned: 15, note: '', cooldown: 2, cooldown_from: 15, instant: [4, 2],
        start: '26 Dec, 14:18', end: '28 Dec, 22:24', eta: null, hours: 32.5, live: null },
      { size: 'Big', id: 'SM249', state: 'training', epochs: 1, planned: 5, note: '', cooldown: 0, cooldown_from: null, instant: [0, 0],
        start: '30 Dec, 14:58', end: null, eta: '3 Jan, 13:00', hours: 3.25, live: { label: 'Epoch 2', pct: 41.6, rev_s: 23099, eta: '31 Dec, 11:00' } },
    ],
    accuracy: [score('Tiny', 'curve', 'test', -0.145, [-0.206, -0.087]), score('Tiny', 'curve', 'public', 0.846, [0.656, 1.096]),
      score('Tiny', 'instant', 'test', 0.01, [-0.02, 0.04])],
    interim: [{ size: 'Big', head: 'curve', epoch: 1, users: 300, mit: 0.36, anki: null, change: null, ci: null }],
    epochs: [{ epoch: 1, Tiny: [0.361, 0.3426], Big: [0.36, 0.34] }, { epoch: 2, Tiny: [0.36, 0.34] }],
  };
  const html = render(overview, { ...snapshot, mit });
  assert.match(html, /aria-valuenow="42"/);
  assert.match(html, /23,099 reviews\/s · ends about 31 Dec, 11:00/);
  assert.match(html, /class="gain"[^>]*>−0\.145%/);
  assert.match(html, /class="cost"[^>]*>\+0\.846%/);
  assert.match(html, /<span title="95% interval −0\.020% to \+0\.040%">\+0\.010%/); // unclear differences stay uncoloured
  assert.match(html, /28 Dec, 22:24<\/td><td class="mit-when">1 d 8 h<\/td>/);
  assert.match(html, /about 3 Jan, 13:00<span class="hint">epoch 5<\/span><\/td><td class="mit-when">3 h 15 min<span class="hint">so far/);
  assert.match(html, /After epoch 1, on the 300 donors/);
  assert.match(html, /<th scope="row">2<\/th><td class="n">0\.3600<\/td><td class="n">0\.3400<\/td><td class="n">–<\/td>/);
  assert.ok(!render(overview, { ...snapshot, mit: undefined }).includes('id="mit-models"'));
});
