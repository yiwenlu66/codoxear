"""Ctrl/Cmd+Enter submits the New session dialog.

The shortcut lives on the dialog surface (``viewer.onkeydown``), not on one
field, so it fires from whichever control holds the caret. Two consequences are
pinned here, both of which a field-local binding would get wrong:

* an open cwd/model picker must leave a *modified* Enter alone — the row handlers
  accept only a bare Enter — so the gesture still starts the session and the
  browse-only restore supplies the committed value rather than the highlighted
  row, and
* a bare Enter in the name field must still do nothing (only Ctrl/Cmd+Enter
  submits).

The tests execute the real dialog controller against a stub document and call
the very handlers a bubbling browser keydown would reach: the field handler
first, then the dialog surface's. Bubbling itself (that an input's keydown
reaches an ancestor listener) is browser behavior, proven in
``scripts/docker_new_session_submit_verify.sh``.
"""

import json
import subprocess

from frontend_module_loader import module_path

SOURCES = {name: module_path(name).read_text() for name in (
    "app_launch.js", "app_display.js", "app_session_state.js", "app_session_catalog.js", "app_new_session.js",
)}

PRELUDE = r"""
const vm = require('vm'), assert = require('node:assert/strict');
const noop = ()=>{};
const storage = {data:new Map(),getItem(k){return this.data.get(k)||null},setItem(k,v){this.data.set(k,String(v))},removeItem(k){this.data.delete(k)}};
const ctx = {window:{CodoxearStorage:storage,CodoxearUrls:{resolveAppUrl:p=>p}}, console,
  HTMLElement: class {}, setTimeout:()=>1, clearTimeout:noop};
vm.createContext(ctx);
for (const [name,source] of Object.entries(SOURCES)) vm.runInContext(source,ctx,{filename:name});
const defaults = {default_backend:'pi',backends:{pi:{provider_choices:['p'],provider_choice:'p',model:'model-a',
  provider_models:{p:['model-a','model-b']},reasoning_effort:'high',reasoning_efforts:['low','high']}}};
function node(extra={}) {return {style:{},children:[],value:'',textContent:'',disabled:false,checked:false,
 classList:{toggle:noop,add:noop,remove:noop,contains:()=>false},setAttribute(k,v){this[k]=String(v)},removeAttribute:noop,
 appendChild(c){this.children.push(c);return c},insertBefore(c){this.children.unshift(c);return c},focus(){this.focused=true},
 contains(n){return n===this},querySelector:()=>null,querySelectorAll:()=>[],setSelectionRange:noop,...extra};}
const nodes = new Map();
const el = (tag,attrs={},children=[])=>{const n=node({tag});for(const [k,v] of Object.entries(attrs)){if(k==='text')n.textContent=v;else n[k]=v}n.children=children;if(n.id)nodes.set(n.id,n);return n};
const state = ctx.window.CodoxearSessionState.createSessionState({consoleError:noop});
const catalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({consoleError:noop});
catalog.set('newSessionDefaults',defaults);catalog.set('tmuxAvailable',false);catalog.set('latestSessions',[]);
const doc = {activeElement:null,createElement:()=>node(),body:node(),getElementById:id=>nodes.get(id),querySelectorAll:()=>[]};
function harness({result=4242}={}) {
 let args, closes=0;
 const controller=ctx.window.CodoxearNewSession.createNewSessionDialogController({
  root:node(),el,iconSvg:()=>'',document:doc,window:{requestAnimationFrame:noop},addEvent:noop,
  sessionState:state,sessionCatalog:catalog,isMobile:()=>false,prepareModalOpen:noop,
  afterModalVisibilityChanged:noop,isModalTargetOpen:n=>n.style.display!=='none',applyDialogMenus:noop,
  positionDialogMenu:noop,setPickerButtonContent:noop,fetchResumeCandidates:async()=>({sessions:[]}),
  sourceWorkspace:async()=>({available:false,path:null,can_setup:false,reason:''}),
  spawnSession:async(...a)=>{args=a;return result},
 });
 return {controller,get args(){return args},get spawns(){return args?1:0},
  node:id=>nodes.get(id), open(o){controller.open(o)}, close(){closes+=1}};
}
const tick=()=>new Promise(r=>setImmediate(r));
// A keydown as a browser would deliver it: the focused field's own handler, then
// the dialog surface's handler for the same event object.
function key(ev) { return Object.assign({key:ev.key||'Enter',ctrlKey:false,metaKey:false,shiftKey:false,altKey:false,
  isComposing:false,prevented:0,preventDefault(){this.prevented+=1},stopPropagation:noop},ev); }
function pressFieldThenDialog(h, fieldId, ev) {
  const field=h.node(fieldId);
  if (field && field.onkeydown) field.onkeydown(ev);
  const surface=h.node('newSessionViewer');
  surface.onkeydown(ev);
  return ev;
}
"""


def run(body):
    script = "const SOURCES=" + json.dumps(SOURCES) + ";\n" + PRELUDE
    script += "\n(async()=>{" + body + "\nconsole.log(JSON.stringify({ok:true}));})().catch(e=>{console.error(e);process.exit(1)});"
    proc = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_ctrl_and_meta_enter_start_from_the_name_field():
    run(r"""
for (const modifier of ['ctrlKey','metaKey']) {
  const h=harness(); h.open({cwd:'/work'});
  h.node('newSessionNameInput').value='refactor sessions';
  const ev=key({[modifier]:true});
  pressFieldThenDialog(h,'newSessionNameInput',ev);
  assert.equal(ev.prevented,1,'the gesture is consumed, not left to the browser');
  assert.ok(h.args,'Ctrl/Cmd+Enter must submit the dialog');
  assert.equal(h.args[0],'/work'); assert.equal(h.args[3],'refactor sessions');
  assert.equal(h.args[1],null); assert.equal(h.args[5],'model-a'); assert.equal(h.args[10],'pi');
  assert.equal(h.node('newSessionStartBtn').disabled,true,'the button latches while the launch is in flight');
  await tick();
  assert.equal(h.node('newSessionViewer').style.display,'none','a successful launch closes the dialog');
}
""")


def test_bare_enter_and_ime_composition_never_start_a_session():
    run(r"""
const plain=harness(); plain.open({cwd:'/work'});
plain.node('newSessionNameInput').value='typing a name';
let ev=key({}); pressFieldThenDialog(plain,'newSessionNameInput',ev);
assert.equal(ev.prevented,0); assert.equal(plain.spawns,0);
const ime=harness(); ime.open({cwd:'/work'});
ime.node('newSessionNameInput').value='名前';
ev=key({ctrlKey:true,isComposing:true}); pressFieldThenDialog(ime,'newSessionNameInput',ev);
assert.equal(ev.prevented,0); assert.equal(ime.spawns,0,'Enter during IME composition belongs to the IME');
""")


def test_ctrl_enter_starts_from_the_cwd_field_without_taking_the_highlighted_row():
    run(r"""
catalog.set('recentCwds',['/other']);
const h=harness(); h.open({cwd:'/work'});
const cwd=h.node('newSessionCwdInput');
cwd.onclick();                       // browsing clears the committed path
assert.equal(cwd.value,'');
cwd.onkeydown(key({key:'ArrowDown'}));  // the arrow keys pick a row
assert.equal(h.node('newSessionCwdMenu').children.length>0,true);
const ev=key({ctrlKey:true});
pressFieldThenDialog(h,'newSessionCwdInput',ev);
assert.ok(h.args,'a modified Enter still submits while the picker is open');
assert.equal(h.args[0],'/work','the browse-only restore, not the highlighted /other row');
""")


def test_ctrl_enter_from_the_model_field_launches_the_committed_pair_not_the_highlighted_row():
    run(r"""
const h=harness(); h.open({cwd:'/work'});
const model=h.node('newSessionModelInput');
assert.equal(model.value,'model-a · p');
model.onclick();                          // browsing clears the committed pair
model.onkeydown(key({key:'ArrowDown'}));
model.onkeydown(key({key:'ArrowDown'}));  // highlight the second row (model-b)
const ev=key({ctrlKey:true});
pressFieldThenDialog(h,'newSessionModelInput',ev);
assert.ok(h.args);
assert.equal(h.args[5],'model-a','browsing alone must never change the launched model');
assert.equal(h.args[4],'p');
""")


def test_start_shortcut_reports_a_missing_working_directory_instead_of_launching():
    run(r"""
const h=harness(); h.open({cwd:''});
h.node('newSessionNameInput').value='named but no cwd';
pressFieldThenDialog(h,'newSessionNameInput',key({ctrlKey:true}));
assert.equal(h.spawns,0);
assert.notEqual(h.node('newSessionCwdHint').textContent,'','the validation error is shown in place of a launch');
assert.notEqual(h.node('newSessionViewer').style.display,'none');
assert.equal(h.node('newSessionStartBtn').disabled,false,'a refused start must not leave the button latched');
""")
