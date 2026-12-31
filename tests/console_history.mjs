import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const source = readFileSync('frontend/app.html', 'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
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
