import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const run = {
  suite_name: 'Synthetic report',
  models: ['vendor/a|b', 'auto'],
  summary: {
    recommended: 'vendor/a|b',
    reason: 'Best local fixture',
    per_model: [
      {model:'vendor/a|b',passed:1,total:2,total_cost_usd:0.001,avg_latency_ms:12},
      {model:'auto',passed:0,total:1,total_cost_usd:0,avg_latency_ms:9}
    ]
  },
  results: [
    {input:'Comma, "quote"\nNew line',category:'custom',model:'vendor/a|b',
      status:'done',pass:true,reason:'Exact, "quoted"\nreason',latency_ms:12,
      cost_usd:0.001,response:'NOT_EXPORTED'},
    {input:'Comma, "quote"\nNew line',category:'custom',model:'auto',
      status:'error',pass:false,reason:'Unknown error from fixture',latency_ms:9,
      cost_usd:0,response:'NOT_EXPORTED'},
    {input:'Comma, "quote"\nNew line',category:'custom',model:'vendor/a|b',
      status:'done',pass:false,reason:'Second occurrence',latency_ms:12,
      cost_usd:0,response:'NOT_EXPORTED'}
  ],
  system_prompt:'NOT_EXPORTED'
};
const elementIDs = ['main', 'download-csv', 'copy-markdown', 'export-status', 'export-markdown'];
const elements = Object.fromEntries(elementIDs.map(id => [id, {
  hidden: true, textContent: '', value: '',
  addEventListener(type, fn) { this[type] = fn; },
  focus() { this.focused = true; },
  select() { this.selected = true; }
}]));
let blob, link, clipboard, revoked;
const document = {
  getElementById(id) { return elements[id]; },
  body: {appendChild() {}},
  createElement(tag) {
    assert.equal(tag, 'a');
    return link = {click() { this.clicked = true; }, remove() { this.removed = true; }};
  }
};
const navigator = {clipboard: {async writeText(text) { clipboard = text; }}};
const context = {
  document, navigator, location: {pathname:'/r/synthetic'}, Blob,
  fetch: async path => {
    assert.equal(path, '/api/shared/synthetic');
    return {ok:true,json:async()=>run};
  },
  URL: {
    createObjectURL(data) { blob=data; return 'blob:test'; },
    revokeObjectURL(url) { revoked=url; }
  },
  setTimeout(fn) { fn(); }
};
const html = readFileSync('frontend/report.html', 'utf8');
const source = readFileSync('frontend/result-rows.js', 'utf8') + '\n' + html.match(/<script>([\s\S]*?)<\/script>/)[1];
await vm.runInNewContext(source, context);
// Legacy reports have no test index. Keep repeated occurrences and missing cells.
assert.equal(elements.main.innerHTML.match(/class="catlabel"/g).length, 2);
assert.match(elements.main.innerHTML, /cell pass.*cell err.*cell fail.*Not recorded/s);
assert.match(elements.main.innerHTML, /Download CSV/);
assert.match(elements.main.innerHTML, /Copy Markdown/);
elements['download-csv'].click();
assert.equal(link.download, 'agentbench-synthetic.csv');
assert.ok(link.clicked && link.removed);
assert.equal(revoked, 'blob:test');
assert.equal(blob.type, 'text/csv;charset=utf-8');
const csv = await blob.text();
assert.equal(csv,
  '"model","category","input","status","pass","reason","latency_ms","cost_usd"\r\n' +
  '"vendor/a|b","custom","Comma, ""quote""\nNew line","done","true","Exact, ""quoted""\nreason","12","0.001"\r\n' +
  '"auto","custom","Comma, ""quote""\nNew line","error","false","Unknown error from fixture","9","0"\r\n' +
  '"vendor/a|b","custom","Comma, ""quote""\nNew line","done","false","Second occurrence","12","0"\r\n');
assert.ok(!csv.includes('NOT_EXPORTED'));
await elements['copy-markdown'].click();
assert.equal(elements['export-status'].textContent, 'Markdown copied.');
assert.ok(clipboard.includes('| vendor/a\\|b | 1/2 | 50% | 12 | 0.001 |'));
assert.ok(clipboard.includes('| auto | 0/1 | 0% | 9 | 0 |'));
assert.ok(!clipboard.includes('NOT_EXPORTED'));
navigator.clipboard.writeText = async () => { throw new Error('unavailable'); };
await elements['copy-markdown'].click();
const manual = elements['export-markdown'];
assert.equal(manual.hidden, false);
assert.equal(manual.value, clipboard);
assert.ok(manual.focused && manual.selected);

// A missing report must not offer controls that might export stale data.
const missing = {innerHTML:''};
await vm.runInNewContext(source, {
  ...context,
  document:{getElementById:()=>missing},
  fetch:async()=>({ok:false})
});
assert.match(missing.innerHTML, /Report not found/);
assert.doesNotMatch(missing.innerHTML, /Download CSV|Copy Markdown/);

// Leading formula-like characters and control whitespace must remain literal
// text in spreadsheets, while real numeric metadata stays unmodified.
const csvValue=value=>vm.runInContext('csvCell('+JSON.stringify(value)+')',context);
for(const text of ['=sample','+sample','-sample','@sample','\tplain','\rplain','\nplain','\vplain','\fplain','  \tplain','  +sample']){
  assert.equal(csvValue(text), '"'+"'"+text+'"');
}
assert.equal(csvValue(-12.25), '"-12.25"');
assert.equal(csvValue(0), '"0"');
assert.equal(csvValue(0.001), '"0.001"');
assert.equal(csvValue('normal text'), '"normal text"');
const textValue=value=>vm.runInContext('markdownText('+JSON.stringify(value)+')',context);
assert.equal(textValue('model|row\r\nnext<>&\\foo*'), 'model\\|row next&lt;&gt;&amp;\\\\foo\\*');
assert.equal(textValue('line\u2028separator'), 'line separator');

// Suite positions survive out-of-order delivery, even with identical text.
const indexed = {...run, results:run.results.map((r,i)=>({...r,
  test_index:i===2 ? 0 : 1, category:i===2 ? 'grounding' : 'custom'
}))};
const original = JSON.stringify(indexed);
await vm.runInNewContext(source, {
  ...context, fetch:async()=>({ok:true, json:async()=>indexed})
});
assert.match(elements.main.innerHTML, /#1 grounding.*cell fail.*Not recorded.*#2 custom.*cell pass.*cell err/s);
assert.equal(JSON.stringify(indexed), original);
elements['download-csv'].click();
assert.equal((await blob.text()).split('\r\n').length, 5);
assert.ok((await blob.text()).includes('Second occurrence'));
