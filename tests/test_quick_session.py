"""Execute quick-launch and full-dialog controllers against observable VM nodes."""
import json
import subprocess

from frontend_module_loader import module_path


SOURCES = {name: module_path(name).read_text() for name in (
    "app_launch.js", "app_display.js", "app_session_state.js", "app_session_catalog.js",
    "app_new_session.js", "app_quick_session.js", "app_session_lifecycle.js",
)}
PRELUDE = r"""
const vm = require('vm'), assert = require('node:assert/strict');
const storage = {data:new Map(),getItem(k){return this.data.get(k)||null},setItem(k,v){this.data.set(k,String(v))},removeItem(k){this.data.delete(k)}};
const noop = ()=>{};
const ctx = {window:{CodoxearStorage:storage,CodoxearUrls:{resolveAppUrl:p=>p}}, console,
  HTMLElement: class {}, setTimeout:()=>1, clearTimeout:noop};
vm.createContext(ctx);
for (const [name,source] of Object.entries(SOURCES)) vm.runInContext(source,ctx,{filename:name});
const L = ctx.window.CodoxearLaunch;
const defaults = {default_backend:'pi',backends:{pi:{provider_choices:['p'],provider_choice:'p',model:'model-a',provider_models:{p:['model-a','model-b']},reasoning_effort:'high',reasoning_efforts:['low','high']},codex:{provider_choice:'chatgpt',model:'codex-model'}}};
function node(extra={}) {return {style:{},children:[],value:'',textContent:'',disabled:false,checked:false,
 classList:{toggle:noop,add:noop,remove:noop,contains:()=>false},setAttribute(k,v){this[k]=String(v)},removeAttribute(k){delete this[k]},
 set innerHTML(value){this.children=[]},
 appendChild(c){this.children.push(c);return c},insertBefore(c){this.children.unshift(c)},focus(){this.focused=true},
 contains(n){return n===this},querySelector:()=>null,querySelectorAll:()=>[],setSelectionRange:noop,...extra};}
const nodes = new Map();
const el = (tag,attrs={},children=[])=>{const n=node({tag});for(const [k,v] of Object.entries(attrs)){if(k==='text')n.textContent=v;else n[k]=v} n.children=children; if(n.id)nodes.set(n.id,n);return n};
const state = ctx.window.CodoxearSessionState.createSessionState({consoleError:noop});
const catalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({consoleError:noop});
catalog.set('newSessionDefaults',defaults);catalog.set('tmuxAvailable',true);
const doc = {activeElement:null,createElement:()=>node(),body:node(),getElementById:id=>nodes.get(id),querySelectorAll:()=>[]};
const events=[];
const eventBindings={on(target,type,handler){events.push({target,type,handler})}};
const record={backend:'pi',providerChoice:'p',model:'model-b',providerAbsent:false,reasoningEffort:'low',fast:false,tmux:false};
const reserved={slot:7,name:'Quick Session 07',cwd:'/home/u/codoxear-quick/quick-07'};
function quickHarness({result=123,error=null,reserveError=null,holdReserve=false,reserveInfo=null}={}) {
 let resolveSpawn, spawnArgs, dialog, selections=[], restores=[], blocked=false, reserveCalls=0, releaseReserve=noop;
 const reserveValue=reserveInfo||reserved;
 const text=node(), copy=node({textContent:'Idle'});
 const controller=ctx.window.CodoxearQuickSession.createQuickSessionController({
  el,iconSvg:()=>'',sidebarHeaderActions:node(),emptyActions:node(),emptyCopy:copy,textarea:text,
  sessionState:state,sessionCatalog:catalog,eventBindings,document:doc,
  deselectSession(){state.set('selected',null);text.value=''},
  selectSession(id){state.set('selected',id);text.value=storage.getItem('draft.'+id)||'';selections.push(id);return Promise.resolve()},
  reserveQuickSession(){reserveCalls+=1;
   if(!holdReserve)return reserveError?Promise.reject({message:reserveError}):Promise.resolve(reserveValue);
   return new Promise((res,rej)=>{releaseReserve=()=>reserveError?rej({message:reserveError}):res(reserveValue)})},
  spawnSession(...args){spawnArgs=args;return new Promise(resolve=>{resolveSpawn=resolve})},
  restoreDraft(id,value){if(!text.value){text.value=value;restores.push([id,value])}},
  openDialog(o){dialog=o},closeSidebar:noop,shortcutBlocked:()=>blocked,
 });
 return {controller,text,copy,get args(){return spawnArgs},get dialog(){return dialog},selections,restores,
  get reserveCalls(){return reserveCalls},
  async settle(){await tick()},
  releaseReserve(){releaseReserve();releaseReserve=noop;return tick()},
  async resolve({ready=true}={}){await tick();if(error)spawnArgs[9]({message:error});if(ready&&result)await spawnArgs[11]('new');resolveSpawn(result)},
  block(v){blocked=v}};
}
function dialogHarness(sourceWorkspace=async()=>({available:true,path:"/source",can_setup:false,reason:""}), fetchOarModels=async(runtime,cwd)=>({runtime,kind:'ok',models:[],default_model:null,default_effort:null,effort_levels:[]})) {
 let result=null, args;
 const controller=ctx.window.CodoxearNewSession.createNewSessionDialogController({
  root:node(),el,iconSvg:()=>'',document:doc,window:{requestAnimationFrame:noop},addEvent:noop,
  sessionState:state,sessionCatalog:catalog,isMobile:()=>false,prepareModalOpen:noop,
  afterModalVisibilityChanged:noop,isModalTargetOpen:n=>n.style.display!=='none',applyDialogMenus:noop,
  positionDialogMenu:noop,setPickerButtonContent:noop,fetchResumeCandidates:async()=>({sessions:[]}),
  fetchOarModels,
  sourceWorkspace,
  spawnSession:async(...a)=>{args=a;return result},
 });
 return {controller,setResult(v){result=v},get args(){return args}};
}
const tick=()=>new Promise(r=>setImmediate(r));
"""


def run(body):
    script = "const SOURCES=" + json.dumps(SOURCES) + ";\n" + PRELUDE
    script += "\n(async()=>{" + body + "\nconsole.log(JSON.stringify({ok:true}));})().catch(e=>{console.error(e);process.exit(1)});"
    proc = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_last_launch_record_only_changes_after_successful_dialog_start():
    run(r"""
const h=dialogHarness(); h.controller.open({cwd:'~'});
assert.equal(storage.getItem('codoxear.lastLaunch'),null);
const tabs=nodes.get('newSessionBackendTabs');
// Actual backend tab buttons carry their click handlers, just like the browser.
for(const child of [...tabs.children]) if(child.onclick)child.onclick();
assert.equal(storage.getItem('codoxear.lastLaunch'),null);
h.controller.close(); h.controller.open({cwd:'~',launchPreset:record});
nodes.get('newSessionStartBtn').onclick(); await tick();
assert.equal(storage.getItem('codoxear.lastLaunch'),null);
h.setResult('launch-pending-id'); nodes.get('newSessionStartBtn').onclick(); await tick();
assert.deepEqual(JSON.parse(storage.getItem('codoxear.lastLaunch')),record);
h.controller.open({cwd:'/tmp'});
assert.deepEqual(JSON.parse(storage.getItem('codoxear.lastLaunch')),record);
assert.notEqual(nodes.get('newSessionReasoningBtn').textContent,'low');
""")


def test_record_and_fallback_use_dialog_defaults_and_remembered_pair():
    run(r"""
const plain=L.loadLastLaunch(defaults,true);
assert.equal(plain.backend,'pi');assert.equal(plain.model,'model-a');assert.equal(plain.reasoningEffort,'high');assert.equal(plain.tmux,true);
L.rememberProviderModelChoice('pi','p','model-b');
assert.equal(L.loadLastLaunch(defaults,true).model,'model-b');
L.rememberProviderModelChoice('pi','','org/model',{providerAbsent:true});
const absent=L.loadLastLaunch(defaults,false);assert.equal(absent.model,'org/model');assert.equal(absent.providerChoice,'');assert.equal(absent.providerAbsent,true);
L.rememberLastLaunch(record);assert.deepEqual(JSON.parse(JSON.stringify(L.loadLastLaunch(defaults,true))),record);
L.rememberLastLaunch({...record,backend:'unknown'});assert.equal(L.loadLastLaunch(defaults,false).backend,'pi');
storage.setItem('codoxear.lastLaunch','bad json');assert.equal(L.loadLastLaunch(defaults,false).backend,'pi');
""")


def test_quick_start_focus_cwd_repeat_guard_and_preselection_draft_capture():
    run(r"""
L.rememberLastLaunch(record);state.set('selected','old');const h=quickHarness({holdReserve:true});
const launch=h.controller.start();h.controller.start();
assert.equal(state.get('selected'),null);assert.equal(h.text.focused,true);assert.equal(h.controller.isStarting(),true);
// One reservation per gesture, and focus happens before the request so iOS
// still opens its keyboard inside the click.
assert.equal(h.reserveCalls,1);assert.equal(h.args,undefined);
assert.equal(h.copy.textContent,'Starting Pi · model-b · low in a fresh workspace…');
await h.releaseReserve();
assert.equal(h.args[0],'/home/u/codoxear-quick/quick-07');assert.equal(h.args[3],'Quick Session 07');
assert.equal(h.args[1],null);assert.equal(h.args[4],'p');assert.equal(h.args[5],'model-b');assert.equal(h.args[6],'low');assert.equal(h.args[8],false);
assert.equal(h.copy.textContent,'Starting Pi · model-b · low in Quick Session 07…');
h.text.value='Typed during startup';await h.resolve();await launch;
assert.deepEqual(h.restores,[['new','Typed during startup']]);assert.equal(h.text.value,'Typed during startup');assert.equal(h.controller.isStarting(),false);
assert.deepEqual(JSON.parse(storage.getItem('codoxear.lastLaunch')),record);
""")


def test_nonempty_target_draft_wins_and_manual_selection_cancels_handoff():
    run(r"""
const h=quickHarness();const launch=h.controller.start();h.text.value='scratch';storage.setItem('draft.new','existing');
await h.resolve();await launch;assert.equal(h.text.value,'existing');assert.deepEqual(h.restores,[]);
h.controller.dispose();const other=quickHarness();const next=other.controller.start();other.text.value='do not move';
state.set('selected','manual');assert.equal(other.controller.isStarting(),false);
// The manual selection lands while the reserve request is in flight, so the
// launch is abandoned before it ever spawns anything.
await next;assert.equal(state.get('selected'),'manual');assert.equal(other.args,undefined);
assert.deepEqual(other.selections,[]);assert.deepEqual(other.restores,[]);
""")


def test_failure_retains_text_and_opens_preset_dialog():
    run(r"""
L.rememberLastLaunch(record);const h=quickHarness({result:null,error:'Provider unavailable'});const launch=h.controller.start();
h.text.value='keep me';await h.resolve();await launch;
assert.equal(h.text.value,'keep me');assert.equal(h.controller.isStarting(),false);assert.equal(h.dialog.cwd,'~');assert.equal(h.dialog.statusText,'Provider unavailable');
assert.deepEqual(JSON.parse(JSON.stringify(h.dialog.launchPreset)),record);
""")


def test_reserve_failure_preserves_draft_and_opens_dialog_without_spawning():
    run(r"""
L.rememberLastLaunch(record);const h=quickHarness({reserveError:'Quick workspace unavailable'});const launch=h.controller.start();
h.text.value='keep me';await launch;
assert.equal(h.text.value,'keep me');assert.equal(h.controller.isStarting(),false);
assert.equal(h.args,undefined);assert.equal(h.dialog.cwd,'~');assert.equal(h.dialog.statusText,'Quick workspace unavailable');
assert.deepEqual(JSON.parse(JSON.stringify(h.dialog.launchPreset)),record);
""")


def test_pending_launch_matches_catalog_and_failed_launch_opens_dialog():
    run(r"""
const h=quickHarness({result:'launch-1'});const launch=h.controller.start();h.text.value='pending text';await h.resolve({ready:false});await launch;
assert.equal(h.controller.isStarting(),true);catalog.set('latestSessions',[{session_id:'waiting',launch_id:'launch-1',launch_state:'starting'}]);assert.equal(h.controller.isStarting(),true);
catalog.set('latestSessions',[{session_id:'new',launch_id:'launch-1'}]);await tick();assert.equal(h.text.value,'pending text');assert.equal(state.get('selected'),'new');
h.controller.dispose();const f=quickHarness({result:'launch-2'});const failed=f.controller.start();await f.resolve({ready:false});await failed;
catalog.set('latestSessions',[{session_id:'failed',launch_id:'launch-2',launch_state:'failed',launch_error:'Unavailable'}]);assert.equal(f.dialog.statusText,'Unavailable');
""")


def test_shift_n_respects_text_entry_modal_and_modifier_guards():
    run(r"""
const h=quickHarness();const handler=events.find(e=>e.target===doc&&e.type==='keydown').handler;
h.block(true);handler({key:'N'});assert.equal(h.controller.isStarting(),false);
h.block(false);handler({key:'N',ctrlKey:true});assert.equal(h.controller.isStarting(),false);
let prevented=false;handler({key:'N',preventDefault(){prevented=true}});assert.equal(prevented,true);assert.equal(h.controller.isStarting(),true);
await h.resolve();
""")


def test_source_workspace_requires_explicit_setup_and_preserves_launch_choices():
    run(r"""
let calls=[];
const h=dialogHarness(async setup=>{calls.push(setup);return setup ? {available:true,path:'/source',can_setup:false,reason:''} : {available:false,path:null,can_setup:true,reason:'Not installed'};});
h.controller.open({cwd:'/old',launchPreset:record});
const model=nodes.get('newSessionModelInput').value;
nodes.get('newSessionSourceBtn').onclick(); await tick();
assert.deepEqual(calls,[false]);
assert.equal(nodes.get('newSessionCwdInput').value,'/old');
assert.equal(nodes.get('newSessionSourceSetup').style.display,'');
assert.equal(nodes.get('newSessionSourceStatus').textContent,'Not installed');
nodes.get('newSessionSourceSetup').onclick(); await tick();
assert.deepEqual(calls,[false,true]);
assert.equal(nodes.get('newSessionCwdInput').value,'/source');
assert.equal(nodes.get('newSessionModelInput').value,model);
assert.equal(h.args,undefined);
h.setResult('started'); nodes.get('newSessionStartBtn').onclick(); await tick();
assert.equal(h.args[0],'/source');
""")


def test_delayed_source_choice_ignores_browsing_but_respects_edits_and_selections():
    run(r"""
async function scenario(action, expected) {
  let resolve;
  const h=dialogHarness(()=>new Promise(r=>{resolve=r}));
  catalog.set('recentCwds',['/other']);
  h.controller.open({cwd:'/old'});
  nodes.get('newSessionSourceBtn').onclick();
  const cwd=nodes.get('newSessionCwdInput');
  cwd.onclick();
  assert.equal(cwd.value,'');
  if (action==='type') { cwd.value='/typed'; cwd.oninput(); }
  if (action==='select') { nodes.get('newSessionCwdOption-0').onclick(); }
  resolve({available:true,path:'/source'}); await tick();
  assert.equal(cwd.value,expected);
}
await scenario('browse','/source');
await scenario('type','/typed');
await scenario('select','/other');
""")


def test_backend_metadata_drives_launch_helpers():
    run(r"""
      const source={backend_metadata:[{name:'pi',display_name:'Pi',logo_path:'/static/pi.svg'},
        {name:'oar',display_name:'OAR',logo_path:'/static/oar.svg'}],
        backends:{oar:{model:'m',provider_choices:[],reasoning_efforts:['low']}}};
      assert.equal(L.normalizeAgentBackendName('oar',source),'oar');
      assert.equal(L.normalizeAgentBackendName('codex',source),'pi');
      assert.equal(L.agentBackendDisplayName('oar',source),'OAR');
      assert.equal(L.agentBackendLogoPath('oar',source),'/static/oar.svg');
      assert.equal(L.defaultsForAgentBackend('oar',source).model,'m');
      assert.deepEqual(Array.from(L.backendMetadata({}),x=>x.name),['pi','oar']);
    """)


def test_oar_dialog_and_quick_launch_are_headless_and_providerless():
    run(r"""
defaults.backend_metadata = L.backendMetadata();
defaults.backends.oar = {agent_backend:'oar', oar_runtime:'antigravity', provider_choices:[], reasoning_efforts:[], supports_fast:false, supports_tmux:false};
assert.equal(L.normalizeAgentBackendName(' OAR ',defaults),'oar');
assert.equal(L.defaultsForAgentBackend('oar',defaults),defaults.backends.oar);
const h=dialogHarness(); h.setResult(42); h.controller.open({cwd:'/tmp/project'});
const tabs=()=>nodes.get('newSessionBackendTabs').children;
const runtime=nodes.get('newSessionOarRuntime');
const model=nodes.get('newSessionModelInput');
assert.deepEqual(tabs().map(x=>x.title), ['Pi','OAR']);
assert.equal(nodes.get('newSessionBackendName').textContent,'Pi');
for(const title of ['Pi']) {
  tabs().find(x=>x.title===title).onclick();
  assert.equal(runtime.style.display,'none');
  assert.equal(model.role,'combobox');
}
assert.equal(tabs()[1].children[0].src,'/static/logos/oar.svg');
tabs()[1].onclick();
assert.equal(runtime.style.display,'');
const selector=nodes.get('newSessionOarRuntimeSelect');
assert.equal(selector.value,'antigravity');
assert.equal(selector.children.length,10);
assert.equal(selector.children[0].textContent,'Antigravity (agy) (not installed)');
assert.equal(model.role,'combobox');
assert.equal(model.value,'');
assert.equal(nodes.get('newSessionTmuxField').style.display,'none');
assert.equal(nodes.get('newSessionFastField').style.display,'none');
assert.equal(L.loadRememberedBackendChoice(defaults),'oar');
assert.equal(L.loadLastLaunch(defaults,true).tmux,false);
model.value='org/model-with-slash'; model.oninput();
nodes.get('newSessionStartBtn').onclick(); await tick();
const record=L.loadLastLaunch(defaults,true);
assert.equal(record.backend,'oar');
assert.equal(record.model,'org/model-with-slash');
assert.equal(record.providerChoice,'');
assert.equal(record.reasoningEffort,'');
assert.equal(record.tmux,false);
const quick=quickHarness(); const starting=quick.controller.start(); await tick();
assert.equal(quick.args[5], record.model);
assert.equal(quick.args[10], 'oar');
await quick.resolve(); await starting;
""")


def test_oar_launch_posts_selected_runtime_without_codex_defaults():
    run(r"""
defaults.backend_metadata = L.backendMetadata();
defaults.backends.oar = {agent_backend:'oar', oar_runtime:'antigravity', supports_fast:false, supports_tmux:false};
const requests=[];
const deps={sessionCatalog:catalog, sessionState:state,
  asyncEpoch:{currentGeneration:()=>0,nextGeneration:()=>0,incrementGeneration:noop},
  normalizeAgentBackendName:L.normalizeAgentBackendName, providerChoiceToSettings:L.providerChoiceToSettings,
  backendSupportsFastForDefaults:L.backendSupportsFast,
  api:async(path,request)=>{assert.equal(path,'/api/sessions'); requests.push(request.body); return {broker_pid:5}},
  refreshSessions:async()=>[{session_id:'s',broker_pid:5}], setToast:noop,
};
const lifecycle=ctx.window.CodoxearSessionLifecycle.createSessionLifecycleController(new Proxy(deps,{
  get:(target,key)=>key in target?target[key]:noop,
}));
const start=(backend,model,effort,runtime)=>lifecycle.spawnSessionWithCwd('/tmp/project',null,null,'','',model,effort,true,true,null,backend,noop,runtime);
assert.equal(await start('oar','',''), 5);
assert.equal(await start('oar','org/model','CustomEffort','claude'), 5);
assert.equal(await start('pi','gpt','High'), 5);
assert.deepEqual(JSON.parse(JSON.stringify(requests)), [
  {cwd:'/tmp/project',agent_backend:'oar',oar_runtime:'antigravity'},
  {cwd:'/tmp/project',agent_backend:'oar',oar_runtime:'claude',model:'org/model',reasoning_effort:'CustomEffort'},
  {cwd:'/tmp/project',agent_backend:'pi',model:'gpt',reasoning_effort:'high',create_in_tmux:true},
]);
""")


def test_oar_runtime_picker_metadata_effort_and_persistence_reach_quick_launch():
    run(r"""
defaults.backend_metadata=L.backendMetadata();
const rows=L.oarRuntimeChoices().map(row=>({...row,available:row.id==='codex'}));
defaults.backends.oar={oar_runtime:'codex',oar_runtimes:[rows[2],...rows.filter(row=>row.id!=='codex')],supports_fast:false,supports_tmux:false};
const h=dialogHarness();h.setResult(10);h.controller.open({cwd:'/work',launchPreset:{...record,backend:'oar',model:'',reasoningEffort:'',oarRuntime:'codex'}});
const selector=nodes.get('newSessionOarRuntimeSelect');
assert.equal(selector.tag,'select');assert.equal(selector['aria-label'],'Runtime');
selector.onclick();assert.equal(selector.focused,true,'hint activation focuses the native select');
assert.equal(selector.value,'codex');
assert.equal(selector.children[0].textContent,'Codex');
assert.equal(selector.children[1].textContent,'Antigravity (agy) (not installed)');
assert.ok(selector.children.every(option=>!option.disabled),'uninstalled choices remain selectable');
await tick();
assert.equal(nodes.get('newSessionModelInput').placeholder,'Runtime default');
assert.equal(nodes.get('newSessionTmuxField').style.display,'none');
assert.equal(nodes.get('newSessionFastField').style.display,'none');
const event={preventDefault:noop,stopPropagation:noop};
nodes.get('newSessionReasoningBtn').onclick(event);
let menu=nodes.get('newSessionReasoningMenu');
assert.deepEqual(menu.children.map(item=>item.children[0].textContent),['Runtime default','low','medium','high','xhigh']);
// Choosing an uninstalled runtime is a valid explicit choice.
selector.value='grok';selector.onchange();
assert.equal(storage.getItem('codoxear.lastOarRuntime'),'grok');
menu.children[3].onclick();
nodes.get('newSessionStartBtn').onclick();await tick();
assert.equal(h.args[12],'grok');assert.equal(h.args[6],'high');
let saved=JSON.parse(storage.getItem('codoxear.lastLaunch'));
assert.equal(saved.oarRuntime,'grok');assert.equal(saved.reasoningEffort,'high');
h.controller.open({cwd:'/work'});assert.equal(selector.value,'grok');
const quick=quickHarness();const starting=quick.controller.start();await tick();
assert.equal(quick.args[12],'grok');assert.equal(quick.args[6],'high');
assert.match(quick.copy.textContent,/OAR · Grok/);
await quick.resolve();await starting;
// New-like-this and failed quick-launch presets retain their own runtime.
h.controller.open({likeSession:{agent_backend:'oar',oar_runtime:'qwen',cwd:'/qwen'}});
assert.equal(selector.value,'qwen');
h.controller.open({cwd:'/work',launchPreset:{...saved,oarRuntime:'claude',reasoningEffort:''}});
assert.equal(selector.value,'claude');
nodes.get('newSessionStartBtn').onclick();await tick();
assert.equal(h.args[12],'claude');assert.equal(h.args[6],'');
""")


def test_all_oar_runtime_names_and_legacy_launch_records_have_fallbacks():
    run(r"""
const names={antigravity:'Antigravity',claude:'Claude Code',codex:'Codex',codebuddy:'CodeBuddy',dsh:'DeepSeek Harness',grok:'Grok',kimi:'Kimi',opencode:'OpenCode',qoder:'Qoder',qwen:'Qwen'};
for(const [id,label] of Object.entries(names))assert.equal(L.oarRuntimeDisplayName(id),label);
assert.equal(L.oarRuntimeDisplayName('unknown'),'');
defaults.backend_metadata=L.backendMetadata();
defaults.backends.oar={oar_runtime:'codex',supports_fast:false,supports_tmux:false,oar_runtimes:[{id:'codex',label:'Codex test metadata',available:true}]};
assert.equal(L.oarRuntimeDisplayName('codex',defaults),'Codex test metadata');
assert.equal(L.oarRuntimeDisplayName('claude',defaults),'Claude Code');
L.rememberBackendChoice('oar',defaults);
assert.equal(L.loadLastLaunch(defaults).oarRuntime,'codex');
L.rememberOarRuntime('kimi');assert.equal(L.loadLastLaunch(defaults).oarRuntime,'kimi');
L.rememberLastLaunch({...record,backend:'oar',model:'',reasoningEffort:''});
assert.equal(L.loadLastLaunch(defaults).oarRuntime,'kimi','legacy records use remembered runtime');
L.rememberLastLaunch({...record,backend:'oar',oarRuntime:'bogus'});
assert.equal(L.loadLastLaunch(defaults).oarRuntime,'codex','unknown persisted runtime falls back to installed default');
""")


def test_oar_live_model_combobox_filter_effort_default_and_unavailable_fallback():
    run(r"""
defaults.backend_metadata=L.backendMetadata();
defaults.backends.oar={oar_runtime:'antigravity',supports_fast:false,supports_tmux:false};
const calls=[];
const fetchModels=async(runtime,cwd)=>{calls.push([runtime,cwd]);return runtime==='antigravity'?{
 runtime,kind:'ok',default_model:'gemini-4-neon',default_effort:'high',effort_levels:['low','high'],
 models:[
  {id:'gemini-4-neon',display_name:'Gemini Neon',default:true,effort_levels:['low','high'],default_effort:'high',disabled_reason:null},
  {id:'gemini-4-carbon',display_name:'Gemini Carbon',default:false,effort_levels:[],default_effort:null,disabled_reason:null},
  {id:'claude-opus-5-5',display_name:'Claude Opus',default:false,effort_levels:['medium'],default_effort:null,disabled_reason:'quota'},
 ],
}:{runtime,kind:'unavailable',detail:'codex is not installed',models:[]}};
const h=dialogHarness(undefined,fetchModels);h.setResult(42);
h.controller.open({cwd:'/work',launchPreset:{...record,backend:'oar',model:'',reasoningEffort:'',oarRuntime:'antigravity'}});await tick();
const model=nodes.get('newSessionModelInput'),menu=nodes.get('newSessionModelMenu');
assert.equal(model.role,'combobox');assert.equal(model['aria-controls'],'newSessionModelMenu');
model.onclick();
assert.equal(model.value,'');assert.equal(menu.children.length,4);
assert.equal(menu.children[0].children[0].textContent,'Runtime default');
assert.equal(menu.children[0].children[1].textContent,'gemini-4-neon');
assert.equal(menu.children[2].children[0].textContent,'Gemini Carbon');
assert.equal(menu.children[2].children[1].textContent,'gemini-4-carbon');
assert.equal(menu.children[3].disabled,true);assert.equal(menu.children[3].title,'quota');
model.value='carbon';model.oninput();assert.equal(menu.children.length,2);
nodes.get('newSessionModelOption-1').onclick();
assert.equal(model.value,'gemini-4-carbon');
assert.equal(storage.getItem('codoxear.lastOarModel.antigravity'),'gemini-4-carbon');
const event={preventDefault:noop,stopPropagation:noop};
nodes.get('newSessionReasoningBtn').onclick(event);
assert.deepEqual(nodes.get('newSessionReasoningMenu').children.map(item=>item.children[0].textContent),['Runtime default','low','high']);
nodes.get('newSessionReasoningMenu').children[1].onclick();
model.onclick();assert.equal(model.value,'');model.onkeydown({key:'Escape',...event});assert.equal(model.value,'gemini-4-carbon');
model.onclick();nodes.get('newSessionModelOption-0').onclick();
assert.equal(model.value,'');assert.equal(storage.getItem('codoxear.lastOarModel.antigravity'),null);
model.onclick();nodes.get('newSessionModelOption-2').onclick();assert.equal(model.value,'gemini-4-carbon');
const selector=nodes.get('newSessionOarRuntimeSelect');selector.value='codex';selector.onchange();await tick();
assert.equal(model.value,'');model.onclick();
assert.equal(menu.children.length,1);assert.equal(menu.children[0].textContent,'codex is not installed');
model.value='literal-codex';model.oninput();nodes.get('newSessionStartBtn').onclick();await tick();
assert.equal(h.args[5],'literal-codex');assert.equal(h.args[6],'low');assert.equal(h.args[12],'codex');
assert.equal(storage.getItem('codoxear.lastOarModel.codex'),'literal-codex');
assert.deepEqual(calls,[['antigravity','/work'],['codex','/work']]);
""")


def test_oar_remembers_models_per_runtime_and_preserves_typed_override_on_switch():
    run(r"""
defaults.backend_metadata=L.backendMetadata();defaults.backends.oar={oar_runtime:'antigravity',supports_fast:false,supports_tmux:false};
L.rememberBackendChoice('oar',defaults);L.rememberOarRuntime('antigravity');
L.rememberOarModel('antigravity','gemini-4-carbon');L.rememberOarModel('grok','grok-literal');
const h=dialogHarness();h.controller.open({cwd:'/work'});await tick();
const model=nodes.get('newSessionModelInput'),selector=nodes.get('newSessionOarRuntimeSelect');
assert.equal(model.value,'gemini-4-carbon');assert.equal(L.loadLastLaunch(defaults).model,'gemini-4-carbon');
selector.value='grok';selector.onchange();assert.equal(model.value,'grok-literal');
model.value='typed-override';model.oninput();selector.value='antigravity';selector.onchange();
assert.equal(model.value,'typed-override');
h.controller.close();h.controller.open({cwd:'/work'});assert.equal(model.value,'gemini-4-carbon');
""")
