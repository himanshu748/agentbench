import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const source = readFileSync('frontend/result-rows.js', 'utf8') + '\n' +
  readFileSync('frontend/app.html', 'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
const run = {
  suite_name:'Short answer', models:['auto'], suggested_prompt:'Answer with one word.',
  results:[{input:'What color is grass?', category:'custom', model:'auto', pass:false,
    status:'done', latency_ms:5, cost_usd:0}],
  summary:{recommended:'auto', reason:'Fixture', per_model:[
    {model:'auto', passed:0, total:1, total_cost_usd:0, avg_latency_ms:5}
  ]}
};

async function consolePage(storage) {
  const elements = {};
  const element = id => elements[id] ??= {style:{}, classList:{add(){}}, appendChild(){}};
  const responses = {
    '/api/meta':{judge_model:'judge', models:['auto'], categories:[]},
    '/api/suites':[{suite_id:'short', name:run.suite_name}],
    '/api/runs':run, '/api/fix-rerun':run
  };
  let events;
  const page = {
    document:{getElementById:element, createElement:()=>({})}, location:{origin:'http://localhost'},
    fetch:async path=>({ok:true, json:async()=>responses[path]}),
    EventSource:class {
      constructor(){events=this;}
      addEventListener(type, fn){this[type]=fn;}
      close(){this.closed=true;}
    },
    get localStorage(){return storage();},
    setInterval(){}, clearInterval(){}, setTimeout(){}, performance:{now:()=>0},
    alert:message=>assert.fail(message)
  };
  await vm.runInNewContext(source, page);
  vm.runInContext("selSuite='short'; selModels.add('auto')", page);
  await page.startRun();
  assert.equal(elements.runbtn.disabled, true);
  return {events, elements, page};
}

for (const scenario of ['normal', 'denied', 'invalid JSON', 'object', 'bad rows', 'quota', 'sync']) {
  const previous = {suite:'Older run', total:2, passed:1};
  const initial = {
    'invalid JSON':'[', object:'{}', 'bad rows':'[null,{"suite":7},{"suite":"bad","total":0,"passed":0}]',
    quota:JSON.stringify([previous])
  };
  const stored = new Map([['other', 'unchanged'], ['ab_hist', initial[scenario] ?? null]]);
  const storage = {
    getItem(key){return stored.get(key);},
    setItem(key, value){
      if (scenario==='quota' || scenario==='sync') throw new Error('QuotaExceededError');
      stored.set(key, value);
    }
  };
  const {events, elements, page} = await consolePage(()=>{
    if (scenario==='denied') throw new Error('SecurityError');
    return storage;
  });
  if (scenario==='sync') await events.onerror();
  else {
    events.start({data:'{"total":1}'});
    events.done({data:JSON.stringify(run)});
  }
  assert.ok(events.closed, scenario);
  assert.match(elements.report.innerHTML, /Ship <b>auto/, scenario);
  assert.equal(elements.runbtn.disabled, false, scenario);
  const rowCount = () => elements.hist.innerHTML.match(/class="hist-item"/g).length;
  const existing = scenario==='quota' ? 1 : 0;
  assert.equal(rowCount(), existing+1, scenario);
  if (scenario==='normal') assert.equal(JSON.parse(stored.get('ab_hist')).length, 1);

  await page.fixRerun();
  assert.match(elements.report.innerHTML, /Fix applied and re-benchmarked/, scenario);
  assert.match(elements.hist.innerHTML, /Short answer \(fixed\)/, scenario);
  assert.equal(rowCount(), existing+2, scenario);
  if (scenario==='normal') assert.equal(JSON.parse(stored.get('ab_hist')).length, 2);
  if (scenario==='quota') assert.match(elements.hist.innerHTML, /Older run/);
  assert.equal(stored.get('other'), 'unchanged');
}

// Percentage-point deltas: direction and size both come from pass rates,
// so different totals cannot contradict each other (9/10 vs 12/20 = +30pp).
{
  const {elements, page} = await consolePage(()=>({getItem:()=>null, setItem(){}}));
  const render = rows => {
    vm.runInContext(`historyRows=${JSON.stringify(rows)}; renderHist()`, page);
    return elements.hist.innerHTML;
  };
  const row = (passed, total, suite='Short answer') => ({suite, passed, total});
  assert.match(render([row(9,10), row(12,20)]), /▲ \+30pp|&#9650; \+30pp/);
  assert.match(render([row(12,20), row(9,10)]), /▼ -30pp|&#9660; -30pp/);
  assert.match(render([row(5,10), row(10,20)]), /= 0pp/);
  assert.doesNotMatch(render([row(0,0), row(1,2)]), /NaN|Infinity|pp/);
  assert.doesNotMatch(render([row(1,2), row(0,0)]), /NaN|Infinity|pp/);
  assert.doesNotMatch(render([row(9,10), row(1,10,'Other suite')]), /pp/);
}

// Exercise both live and completed cells with the same shuffled results.
{
  const {page, elements} = await consolePage(()=>({getItem:()=>null, setItem(){}}));
  const models = ['b','a'];
  const prompts = ['Same', 'Same', 'Same', 'One long shared prefix A', 'One long shared prefix B'];
  const results = prompts.flatMap((input, test_index) => models.map(model => ({
    input, test_index, model, category:test_index ? 'custom' : 'grounding',
    status:'done', pass:test_index !== 0, latency_ms:5, cost_usd:0,
    response:'reply-'+test_index+model, reason:'reason-'+test_index+model
  }))).reverse();
  const live = [];
  elements.livebody = {insertRow(index) {
    const row = {cells:[{}, {}, {}]};
    live.splice(index, 0, row);
    return row;
  }};
  page.dlg = {showModal(){}};
  page.renderLiveGrid(run, models);
  for (const result of results) page.fillLiveCell(result, models);
  assert.equal(live.length, 5);
  function detail(html, id) {
    vm.runInContext(html.match(/onclick="([^"]+)"/)[1], page);
    assert.ok(elements.dlgbody.innerHTML.includes('reply-'+id));
    assert.ok(elements.dlgbody.innerHTML.includes('reason-'+id));
  }
  for (const [i,row] of live.entries()) {
    assert.ok(row.innerHTML.includes('#'+(i+1)+' '));
    detail(row.cells[1].innerHTML, i+'b');
    detail(row.cells[2].innerHTML, i+'a');
  }
  const report = {...run, models, results, summary:{recommended:'b',reason:'fixture',
    per_model:models.map(model=>({model,passed:4,total:5,total_cost_usd:0,avg_latency_ms:5}))}};
  page.render(report);
  const rows = elements.report.innerHTML.match(/<tr><td>.*?<\/tr>/gs);
  assert.equal(rows.length, 5);
  assert.match(rows[0], /#1 grounding.*cell fail/s);
  assert.match(rows[1], /#2 custom.*cell pass/s);
  detail(rows[0], '0b');
  detail(rows[2], '2b');
  // Filtering cannot renumber the tests or change a cell's detail target.
  page.render({...report, models:['a','b'], results:results.filter(r=>r.test_index===3 || r.test_index===1)});
  const filtered = elements.report.innerHTML.match(/<tr><td>.*?<\/tr>/gs);
  assert.equal(filtered.length, 2);
  assert.match(filtered[0], /#2 custom/);
  assert.match(filtered[1], /#4 custom/);
  detail(filtered[1], '3a');
  page.render(report);
  assert.deepEqual(elements.report.innerHTML.match(/<tr><td>.*?<\/tr>/gs), rows);
}
