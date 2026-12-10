"""Rest client behavior, exercised in Node with a controllable DOM and clock."""
import os
import subprocess
from pathlib import Path


def test_rest_client_controller():
    source = Path(__file__).resolve().parents[1] / "codoxear/static/app_rest.js"
    script = r'''
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const source = fs.readFileSync(process.argv[1], 'utf8').replace(/export\s*\{[^}]+\};/, '');
const context = { console, Date, setInterval, clearInterval };
vm.createContext(context); vm.runInContext(source, context);
const {upcomingWindow, countdown, bannerState, digestSummary, createRestController, createRestSettingsSection} = vm.runInContext('({upcomingWindow,countdown,bannerState,digestSummary,createRestController,createRestSettingsSection})', context);
assert.equal(upcomingWindow({enabled:true,upcoming:[[100,200]]},100).end_ts,200);
assert.equal(upcomingWindow({enabled:true,upcoming:[[100,200]]},200),null);
assert.equal(upcomingWindow({enabled:false,upcoming:[[100,200]]},150),null);
assert.equal(countdown(61.1),'1:02'); assert.equal(countdown(-2),'0:00');
assert.equal(bannerState({phase:'wind_down',next:{start_ts:1800}},0).kind,'wind_down');
assert.equal(bannerState({phase:'wind_down',next:{start_ts:300}},0).kind,'urgent');
assert.equal(bannerState({phase:'unlocked',unlock:{reason:'help'}},0).text,'Rest unlocked: help');
assert.equal(digestSummary({sessions:[{state:'running'},{state:'waiting'}],ledger:[{kind:'unlock'}]}),'Overnight: 2 sessions active · 1 waiting on you · 1 unlock');
class Node {
 constructor(tag){this.tagName=tag;this.children=[];this.parentNode=null;this.dataset={};this.attrs={};this.value='';this.textContent='';this.isConnected=true;}
 appendChild(c){c.parentNode=this;this.children.push(c);return c;} append(...cs){cs.forEach(c=>this.appendChild(c));}
 replaceChildren(...cs){this.children.forEach(c=>c.parentNode=null);this.children=[];this.append(...cs);}
 insertBefore(c,ref){c.parentNode=this;let i=this.children.indexOf(ref);if(i<0)i=this.children.length;this.children.splice(i,0,c);}
 setAttribute(k,v){this.attrs[k]=v;} get firstChild(){return this.children[0]||null;}
 get nextSibling(){if(!this.parentNode)return null;const i=this.parentNode.children.indexOf(this);return i>=0?this.parentNode.children[i+1]||null:null;}
}
let t=100, interval, calls=[], selected=[], cleaned=0, rendered=0, deleted=0, locked=0, reset=0;
const root=new Node('root'), main=new Node('main'), topbar=new Node('div'), chatWrap=new Node('div'), sidebar=new Node('sidebar'), sessions=new Node('sessions');
topbar.className='topbar'; chatWrap.className='chatWrap'; main.append(topbar, chatWrap);
main.querySelector=q=>q==='.topbar'?topbar:null;
sidebar.appendChild(sessions);
const document={body:root,createElement:t=>new Node(t),getElementById:id=>id==='root'?root:id==='sessions'?sessions:null,querySelector:q=>q==='.main'?main:null};
let rest={enabled:true,phase:'closed',current:{start_ts:0,end_ts:200},next:{start_ts:1000,end_ts:1100},upcoming:[[0,200],[1000,1100]],request:null};
let digest={show:true,window:{start_ts:0,end_ts:99},sessions:[{session_id:'s1',display_name:'Alpha',state:'waiting',updated_ts:80}],ledger:[{kind:'unlock',reason:'urgent',ts:50}]};
let restFailure = false, staleRest = false;
let api=async(path,options={})=>{calls.push([path,options]); if(path==='/api/rest' && restFailure) throw Error('offline'); if(path==='/api/rest' && staleRest) return {...rest, stale:true}; if(path==='/api/rest/unlock/request'){rest={...rest,request:{ready_at:105,expires_at:110}};return rest;} if(path==='/api/rest/unlock'){rest={...rest,phase:'unlocked',unlock:{reason:options.body.reason}};return rest;} if(path==='/api/rest/rearm'){rest={...rest,phase:'closed',request:null};return rest;} if(path==='/api/rest/digest')return digest; if(path==='/api/rest/digest/dismiss')return {ok:true}; if(path==='/api/rest')return rest; if(path==='/api/me')return {rest}; throw Error(path);};
const storeMap = new Map();
const storage = { getItem: k => storeMap.has(k) ? storeMap.get(k) : null, setItem: (k, v) => storeMap.set(k, String(v)), removeItem: k => storeMap.delete(k) };
const ctl=createRestController({document,api,isStale:x=>!!x.stale,cleanupApp:()=>cleaned++,renderApp:()=>rendered++,selectSession:id=>selected.push(id),resetLock:()=>reset++,claimLock:()=>locked++,cacheStorage:{delete:()=>{deleted++;return Promise.resolve();}},storage,now:()=>t,setInterval:f=>(interval=f,1),clearInterval:()=>{}});
const flush=()=>new Promise(r=>setImmediate(r));
(async()=>{
 ctl.showRest(rest); assert.equal(cleaned,1);assert.equal(deleted,1);assert.equal(locked,1);
 let card=root.children[0].children[0], controls=card.children[2];
 await controls.children[0].onclick(); assert.equal(controls.children[0].disabled,true);assert.match(controls.children[0].textContent,/0:05/);
 t=105; await interval(); assert.equal(controls.children[0].tagName,'input'); let input=controls.children[0]; input.value='ok';input.oninput(); assert.equal(controls.children[1].disabled,true);
 input.value='urgent';input.oninput(); assert.equal(controls.children[1].disabled,false); await interval(); assert.strictEqual(controls.children[0],input);
 await controls.children[1].onclick();await flush();assert.equal(rendered,1);assert.equal(reset,1);
 let banner=main.children[1];assert.strictEqual(main.children[0],topbar);assert.match(banner.children[0].textContent,/urgent/);
 let lead=sidebar.children[0];assert.equal(lead.hidden,false);let head=lead.children[0].children[0];head.children[0].onclick();lead.children[0].children[1].children[0].onclick();assert.deepEqual(selected,['s1']);
 await lead.children[0].children[0].children[1].onclick();assert.equal(lead.hidden,true);assert.equal(calls.at(-1)[0],'/api/rest/digest/dismiss');
 await main.children[1].children[1].onclick();assert.equal(cleaned,2);assert.equal(root.children[0].className,'restScreen');
 await root.children[0].children[0].children[2].children[0].onclick();t=116;await interval();assert.match(root.children[0].children[0].children[3].textContent,/expired/);
 ctl.showRest({...rest,current:{start_ts:100,end_ts:200}},true); assert.equal(root.children[0].children[0].children[2].children[0].textContent,'Reconnect to unlock.');
 t=201;rest={enabled:true,phase:'open'};await interval();assert.equal(rendered,2);
 // A failed boundary refresh cannot keep cached conversations visible.
 rest={enabled:true,phase:'open',next:{start_ts:220,end_ts:300},upcoming:[[220,300]]};ctl.showApp(rest);await flush();restFailure=true;t=220;await interval();await flush();
 assert.equal(root.children[0].className,'restScreen');assert.equal(root.children[0].children[0].children[2].children[0].textContent,'Reconnect to unlock.');
 restFailure=false;rest={...rest,phase:'open',next:{start_ts:400,end_ts:500},upcoming:[[400,500]]};ctl.showApp(rest);await flush();staleRest=true;t=400;await interval();await flush();assert.equal(root.children[0].className,'restScreen');
 // Offline reload after cache purge still recovers the rest screen from the persisted schedule.
 t=450; assert.equal(ctl.showOfflineIfInWindow(), true);
 assert.equal(root.children[0].className,'restScreen');
 assert.equal(root.children[0].children[0].children[2].children[0].textContent,'Reconnect to unlock.');
 t=550; assert.equal(ctl.showOfflineIfInWindow(), false);
 ctl.showApp({enabled:false,phase:'off'}); t=450; assert.equal(ctl.showOfflineIfInWindow(), false);
 ctl.stop();
 // Explicitly disabled state renders a non-modal lead, even with a late digest.
 const offCopy='Rest mode is off. Set CODOXEAR_REST_WINDOW=default in .env and restart to lock this app overnight while your agents keep running.';
 rest={enabled:false,phase:'off'}; ctl.showApp(rest);await flush();
 const latestLead=()=>sidebar.children[sidebar.children.indexOf(sessions)-1];
 let noticeLead=latestLead();assert.equal(noticeLead.hidden,false);
 assert.equal(noticeLead.children[0].className,'restDigest restOffNotice');
 assert.equal(noticeLead.children[0].children[0].children[0].textContent,offCopy);
 assert.notEqual(noticeLead.parentNode,sessions);
 assert.equal(sessions.children.length,0);
 noticeLead.children[0].children[0].children[1].onclick();assert.equal(noticeLead.hidden,true);
 await ctl.refresh();assert.equal(noticeLead.hidden,true);ctl.stop();
 const reload=createRestController({document,api,isStale:()=>false,cleanupApp(){},renderApp(){},selectSession(){},resetLock(){},claimLock(){},storage,now:()=>t,setInterval:()=>1,clearInterval(){}});
 reload.showApp(rest);await flush();assert.equal(latestLead().hidden,true);reload.stop();
 // Configured state never shows the notice, including on a fresh browser.
 storeMap.clear();rest={enabled:true,phase:'open',window:'00:00-07:00'};digest={show:false};
 const fresh=createRestController({document,api,isStale:()=>false,cleanupApp(){},renderApp(){},selectSession(){},resetLock(){},claimLock(){},storage,now:()=>t,setInterval:()=>1,clearInterval(){}});
 fresh.showApp(rest);await flush();assert.equal(latestLead().hidden,true);fresh.stop();
 // Settings is read-only and refreshes configuration on activation, not a timer.
 const el=(tag,attrs={},children=[])=>{const n=new Node(tag);for(const [k,v] of Object.entries(attrs)){if(k==='text')n.textContent=v;else n.setAttribute(k,v);}n.append(...children);return n;};
 let resolveSettings, requests=[];
 const settings=createRestSettingsSection({el,api:(path,opts)=>{requests.push([path,opts]);return new Promise(r=>resolveSettings=r);}});
 const fields=settings.section.children[1].children;
 assert.equal(settings.section.tagName,'section');assert.equal(settings.section.attrs.id,'restSettingsSection');
 assert.equal(settings.section.children[0].textContent,'Rest mode');assert.equal(fields[1].textContent,'Loading…');
 let pending=settings.activate();resolveSettings({enabled:false,phase:'off'});await pending;
 assert.equal(fields[0].textContent,'Not configured');assert.equal(fields[1].textContent,offCopy);
 pending=settings.activate();resolveSettings({enabled:true,window:'00:00-07:00',warn_minutes:45,unlock_delay_seconds:180});await pending;
 assert.equal(fields[0].textContent,'Rest mode: 00:00-07:00');assert.match(fields[1].textContent,/Warn 45 min before · Unlock delay 180 s/);
 assert.equal(requests.length,2);assert.equal(requests[0][0],'/api/rest');assert.equal(requests[0][1].cache,'no-store');
 const controlsIn=n=>['input','button','select','textarea'].includes(n.tagName)||n.children.some(controlsIn);
 assert.equal(controlsIn(settings.section),false);
 pending=settings.activate();settings.deactivate();resolveSettings({enabled:false});await pending;
 assert.equal(fields[1].textContent,'Loading…'); // hidden section cannot be changed by a late reply
 pending=settings.activate();settings.dispose();resolveSettings({enabled:false});await pending;assert.equal(fields[1].textContent,'Loading…');
 const broken=createRestSettingsSection({el,api:async()=>{throw Error('offline');}});await broken.activate();
 assert.match(broken.section.children[1].children[1].textContent,/Unable to load/);
 console.log('ok');
})().catch(e=>{console.error(e);process.exit(1)});
'''
    result = subprocess.run(["node", "-e", script, str(source)], text=True, capture_output=True, env={**os.environ, "TZ": "UTC"})
    assert result.returncode == 0, result.stderr


def test_rest_lock_is_notified_once_until_reset():
    from test_api_transport_lifecycle import run_api
    run_api(r"""
      let locks = [];
      ctx.window.CodoxearApi.setRestLockHandler(state => locks.push(state.phase));
      network = async () => Response.json({error:'rest', rest:{phase:'closed'}}, {status:423});
      await Promise.all([assert.rejects(api('/api/a')), assert.rejects(api('/api/b'))]);
      assert.deepEqual(locks, ['closed']);
      ctx.window.CodoxearApi.resetRestLock();
      await assert.rejects(api('/api/c')); assert.deepEqual(locks, ['closed','closed']);
      ctx.window.CodoxearApi.resetRestLock(); ctx.window.CodoxearApi.claimRestLock();
      await assert.rejects(api('/api/d')); assert.deepEqual(locks, ['closed','closed']);
      ctx.window.CodoxearApi.resetRestLock();
      network = async () => Response.json({error:'other'}, {status:423});
      await assert.rejects(api('/api/e')); assert.deepEqual(locks, ['closed','closed']);
    """)


def test_boot_routes_live_and_cached_rest_states():
    boot = Path(__file__).resolve().parents[1] / 'codoxear/static/app.js'
    script = r'''
const vm=require('vm'),fs=require('fs'),assert=require('assert');
(async()=>{for(const [me,expected] of [
 [{rest:{enabled:true,phase:'closed'}},'rest'],
 [{stale:true,rest:{enabled:true,phase:'open',upcoming:[[0,9999999999]]}},'offline'],
 [{stale:true,rest:{enabled:true,phase:'closed',upcoming:[[0,1]]}},'app'],
 [{rest:{enabled:false,phase:'off'}},'app']]) {
 let shown=[]; const ctx=vm.createContext({window:{},document:{},navigator:{},console,me,shown});
 const app=new vm.SourceTextModule(`export function createApplicationController(){return {api:async()=>me,renderApp(){},renderLogin(){},cleanupActiveApp(){},selectSession(){}}} export const resolveAppUrl=x=>x`,{context:ctx});
 const sw=new vm.SourceTextModule(`export const ensureAppServiceWorker=async()=>{}`,{context:ctx});
 const api=new vm.SourceTextModule(`export const apiResponseStale=x=>!!x.stale, resetRestLock=()=>{},claimRestLock=()=>{},setRestLockHandler=()=>{}`,{context:ctx});
 const rest=new vm.SourceTextModule(`export function upcomingWindow(r){let n=Date.now()/1000;let w=r.enabled&&r.upcoming?.find(([a,b])=>a<=n&&n<b);return w?{start_ts:w[0],end_ts:w[1]}:null} export function createRestController(){return {showRest:(s,offline)=>shown.push(offline?'offline':'rest'),showApp:()=>shown.push('app'),showOfflineIfInWindow:()=>false,stop:()=>{}}}`,{context:ctx});
 const boot=new vm.SourceTextModule(fs.readFileSync(process.argv[1],'utf8'),{context:ctx});
 await boot.link(s=>s.endsWith('app_sw.js')?sw:s.endsWith('app_api.js')?api:s.endsWith('app_rest.js')?rest:app);await boot.evaluate();await new Promise(setImmediate);assert.deepEqual(shown,[expected]);
 }
 // Network failure on /api/me after cache purge falls back to the stored rest window.
 for (const [inWindow, expected] of [[true, 'offline-stored'], [false, 'error']]) {
  let shown=[]; const body={innerHTML:'',children:[],appendChild(c){this.children.push(c);shown.push('error');}};
  const ctx=vm.createContext({window:{},document:{body,createElement:()=>({textContent:''})},navigator:{},console:{warn(){},error(){}},shown,inWindow});
  const app=new vm.SourceTextModule(`export function createApplicationController(){return {api:async()=>{throw new TypeError('Failed to fetch')},renderApp(){},renderLogin(){},cleanupActiveApp(){},selectSession(){}}} export const resolveAppUrl=x=>x`,{context:ctx});
  const sw=new vm.SourceTextModule(`export const ensureAppServiceWorker=async()=>{}`,{context:ctx});
  const api=new vm.SourceTextModule(`export const apiResponseStale=()=>false, resetRestLock=()=>{},claimRestLock=()=>{},setRestLockHandler=()=>{}`,{context:ctx});
  const rest=new vm.SourceTextModule(`export const upcomingWindow=()=>null; export function createRestController(){return {showRest(){},showApp(){},showOfflineIfInWindow:()=>{if(!inWindow)return false;shown.push('offline-stored');return true;},stop(){}}}`,{context:ctx});
  const boot=new vm.SourceTextModule(fs.readFileSync(process.argv[1],'utf8'),{context:ctx});
  await boot.link(s=>s.endsWith('app_sw.js')?sw:s.endsWith('app_api.js')?api:s.endsWith('app_rest.js')?rest:app);await boot.evaluate();await new Promise(setImmediate);assert.deepEqual(shown,[expected]);
 }
})().catch(e=>{console.error(e);process.exit(1)});
'''
    result = subprocess.run(['node', '--experimental-vm-modules', '-e', script, str(boot)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
