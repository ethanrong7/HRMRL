// Smoke-test the generated page with a minimal in-memory DOM, without network access.
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const page = fs.readFileSync(__dirname + '/matrix.html','utf8');
const elements = {};
const document = { getElementById(id) {
    assert(page.includes('id="' + id + '"'));
    return elements[id] ??= {value:'',dataset:{},add(o){ if (!this.value) this.value=o.value },focus(){}};
}};
const context = {document,Option:function(label,value){this.label=label;this.value=value},window:{scrollTo(){}}};
document.getElementById('measure').value='macro_pct';
vm.createContext(context);
const evaluate = source => vm.runInContext(source,context);
evaluate(page.split('<script>')[1].split('</script>')[0]);
assert.equal(elements.focus.value,'all');
assert.equal(elements.pair.value,'symmetric-vanilla');
const cells = evaluate("Object.keys(D).filter(cell)");
const count = () => (elements.GRID.innerHTML.match(/data-s=/g)||[]).length;
assert.equal(count(),45);
let tested=0;
for (const s of evaluate("Object.keys(D)")){
    elements.focus.value=s;
    for (const pair of evaluate("Object.keys(questions)")){
        elements.pair.value=pair;
        elements.pair.onchange();
        assert(!/NaN|undefined|Infinity/.test(elements.cards.innerHTML+elements.detail.innerHTML+elements.breakdown.innerHTML));
        assert.equal(elements.breakdown.innerHTML.match(/class="flow"/g).length,44);
        tested++;
    }
}
for (const measure of ['macro_pct','gain','rescues','harms','retained_pct','touched_success','mean_authority','rescued_suffix_ge50']){
    elements.measure.value=measure;
    elements.measure.onchange();
    assert.equal(count(),45);
    assert(!/NaN|undefined|Infinity/.test(elements.GRID.innerHTML));
}
for (const s of cells){
    elements.GRID.onclick({target:{dataset:{s}}});
    assert.equal(elements.focus.value,s);
}
elements.family.value='humanoidmaze';
elements.family.onchange();
assert.equal(count(),15);
elements.policy.value='CRL';
elements.policy.onchange();
assert.equal(count(),5);
elements.kind.value='Stitch';
elements.kind.onchange();
assert.equal(count(),2);
console.log(tested+' population and comparison combinations passed. Verified eight measures and 45 row links.');
