import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {setImmediate as nextTurn} from 'node:timers/promises';
import vm from 'node:vm';

const html = readFileSync('frontend/app.html', 'utf8');
const source = readFileSync('frontend/result-rows.js', 'utf8') + '\n' + html.match(/<script>([\s\S]*?)<\/script>/)[1];
const origin = 'https://console.example';
const run = {
  run_id:'original-128', suite_name:'A & B', models:['auto'], results:[],
  summary:{recommended:'auto', reason:'Fixture', per_model:[
    {model:'auto', passed:2, total:3, total_cost_usd:0, avg_latency_ms:1}
  ]}
};

async function reportPage() {
  const elements = new Map();
  const toasts = [], prompts = [];
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      style:{}, appendChild(){}, focus(){}, select(){},
      classList:{add(name){
        if (id === 'toast' && name === 'show') toasts.push(element(id).textContent);
      }, remove(){}}
    });
    return elements.get(id);
  }
  const page = {
    document:{getElementById:element, createElement:()=>({})},
    location:{origin}, navigator:{}, setTimeout(){},
    prompt(message, value){prompts.push(value); return null;},
    localStorage:{getItem:()=>null},
    fetch:async path=>{
      const fixtures = {'/api/meta':{judge_model:'fixture', models:[], categories:[]}, '/api/suites':[]};
      assert.ok(Object.hasOwn(fixtures, path), path);
      return {ok:true, json:async()=>fixtures[path]};
    }, run
  };
  page.window = page;
  await vm.runInNewContext(source, page);
  vm.runInContext("lastRun=run; fixedRun={...run, run_id:'fixed-128'}; render(run)", page);
  const report = element('report').innerHTML;
  const fields = [...(html.split('<script>')[0] + report).matchAll(/<(?:textarea|input)\b[^>]*\bid="([^"]+)"[^>]*>/gi)]
    .map(([tag, id])=>{
      const field = element(id);
      field.hidden = /\shidden\b/i.test(tag);
      return field;
    });
  return {page, report, toasts, manualValues:()=>[
    ...prompts, ...fields.filter(field=>!field.hidden && field.style.display !== 'none').map(field=>field.value)
  ]};
}

const actions = [
  {name:'report link', control:/<button[^>]*onclick="([^"]+)"[^>]*>Share report link<\/button>/,
    expected:origin+'/r/original-128'},
  {name:'badge Markdown', control:/<code[^>]*onclick="([^"]+)"/,
    expected:`![AgentBench](${origin}/api/badge.svg?label=A%20%26%20B&passed=2&total=3)`}
];
for (const {name, control, expected} of actions) {
  for (const scenario of ['success', 'denied', 'absent']) {
    test(`${name} with ${scenario} clipboard`, async()=>{
      const {page, report, toasts, manualValues} = await reportPage();
      const handler = report.match(control)?.[1];
      assert.ok(handler, `Missing ${name} control`);
      const click = ()=>vm.runInContext(handler, page);
      const writes = [];
      const successToasts = ()=>toasts.filter(message=>/copied/i.test(message) && !/not|failed|unable/i.test(message));
      if (scenario === 'absent') {
        await click();
      } else {
        let resolve, reject;
        const pending = new Promise((ok, fail)=>{resolve=ok; reject=fail;});
        page.navigator.clipboard = {writeText(text){writes.push(text); return pending;}};
        const clicked = click();
        await nextTurn();
        assert.deepEqual(writes, [expected]);
        assert.deepEqual(successToasts(), [], 'Clipboard write is still pending');
        if (scenario === 'success') resolve();
        else reject(new Error('Permission denied'));
        await clicked;
      }
      await nextTurn();
      if (scenario !== 'success') {
        assert.deepEqual(successToasts(), []);
        assert.ok(manualValues().includes(expected), 'Show the exact value for manual copy');
        writes.length = 0;
        page.navigator.clipboard = {async writeText(text){writes.push(text);}};
        await click();
        await nextTurn();
        assert.deepEqual(writes, [expected], 'Retry copies the same report or badge');
      }
      assert.equal(successToasts().length, 1);
      assert.equal(vm.runInContext('lastRun.run_id', page), 'original-128');
    });
  }
}
