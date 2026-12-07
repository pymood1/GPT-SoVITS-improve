const assert=require("node:assert/strict");
const fs=require("node:fs");
const vm=require("node:vm");
const page=fs.readFileSync(process.argv[2]||"tools/s1_blind_listen.html","utf8");
const m=/\/\/ BEGIN pair logic([\s\S]+?)\/\/ END pair logic/.exec(page);
assert(m);
const run=vm.runInNewContext(m[1]+"\n({preparePairs,rowExport})");
const file=name=>({name,size:1000});
const files=[file("ref01-text02-teacher.wav"),file("ref01-text02-round14.wav"),
  file("ref01-text04-round14.wav"),file("ref01-text04-teacher.wav"),file("notes.txt")];
const bits=[0,1];
const pairs=run.preparePairs(files,()=>bits.shift());
assert.equal(pairs.length,2);
assert.equal(pairs[0].sides[0].arm,"round14");
assert.equal(pairs[1].sides[0].arm,"teacher");
assert.equal(run.rowExport(pairs).pairs.length,0);
pairs[0].sides[0].marks.push(.83);
pairs[0].sides[1].none=true;
const out=JSON.parse(JSON.stringify(run.rowExport(pairs)));
assert.deepEqual(out,{schema:"gsv-listening-marks-v1",level:"unchanged",pairs:[
  {case:"0102",arms:[{arm:"round14",mark_seconds:[.83],explicit_no_artifact:false},
  {arm:"teacher",mark_seconds:[],explicit_no_artifact:true}]}]});
assert.throws(()=>run.preparePairs([files[0]],()=>0),/한쪽/);
assert.throws(()=>run.preparePairs([...files,files[0]],()=>0),/두 번/);
assert.throws(()=>run.preparePairs([{name:files[0].name,size:2200000}],()=>0),/크기/);
assert(page.includes("connect-src 'none'"));
console.log("matched ordering, blinding, record-only export and file safety passed");
