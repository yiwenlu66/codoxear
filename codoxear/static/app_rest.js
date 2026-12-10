/* Rest mode owns its screen, banner, sidebar lead, Settings section and clock. */
const SCHEDULE_KEY = "codoxear.restSchedule.v1";
const NOTICE_DISMISSED_KEY = "codoxear.restNoticeDismissed.v1";
const REST_OFF_COPY = "Rest mode is off. Set CODOXEAR_REST_WINDOW=default in .env and restart to lock this app overnight while your agents keep running.";

// Settings is only a host. This owner reads configuration on show, never writes
// it, and invalidates late answers when the section is hidden or disposed.
function createRestSettingsSection({ el, api }) {
  const status = el("span", { class: "fieldLabel" });
  const detail = el("span", { class: "fieldHint restSettingsDetail" });
  const section = el("section", { class: "settingsSection", id: "restSettingsSection", "aria-labelledby": "restSettingsHeading" }, [
    el("h3", { class: "settingsSectionTitle", id: "restSettingsHeading", text: "Rest mode" }),
    el("div", { class: "field" }, [status, detail]),
  ]);
  let generation = 0;
  function render(rest, error = false) {
    status.textContent = rest?.enabled === true ? `Rest mode: ${rest.window}` : rest?.enabled === false ? "Not configured" : "Rest configuration";
    detail.textContent = rest?.enabled === true
      ? `Warn ${rest.warn_minutes} min before · Unlock delay ${rest.unlock_delay_seconds} s. Configured in the server environment.`
      : rest?.enabled === false ? REST_OFF_COPY : error ? "Unable to load rest configuration. Reopen Settings to retry." : "Loading…";
  }
  render(null);
  async function activate() {
    const g = ++generation;
    render(null);
    try {
      const rest = await api("/api/rest", { cache: "no-store" });
      if (g === generation) render(rest);
    } catch (_) { if (g === generation) render(null, true); }
  }
  function deactivate() { generation++; }
  return Object.freeze({ section, activate, deactivate, dispose: deactivate });
}
function readSchedule(storage) {
  if (!storage?.getItem) return null;
  try {
    const parsed = JSON.parse(storage.getItem(SCHEDULE_KEY) || "null");
    return parsed?.enabled && Array.isArray(parsed.upcoming) ? parsed : null;
  } catch (_) { return null; }
}
function writeSchedule(storage, rest) {
  if (!storage?.setItem || !rest || typeof rest !== "object") return;
  try {
    if (rest.enabled === false) storage.removeItem?.(SCHEDULE_KEY);
    else if (rest.enabled && Array.isArray(rest.upcoming)) {
      storage.setItem(SCHEDULE_KEY, JSON.stringify({ enabled: true, upcoming: rest.upcoming }));
    }
  } catch (_) {}
}
function upcomingWindow(rest, now = Date.now() / 1000) {
  if (!rest?.enabled || !Array.isArray(rest.upcoming)) return null;
  const pair = rest.upcoming.find((item) => Array.isArray(item) && now >= item[0] && now < item[1]);
  return pair ? { start_ts: pair[0], end_ts: pair[1] } : null;
}
function countdown(seconds) {
  const s = Math.max(0, Math.ceil(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
function clock(ts) {
  return new Date(ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
}
function bannerState(rest, now = Date.now() / 1000) {
  if (rest?.phase === "unlocked") return { kind: "unlocked", text: `Rest unlocked: ${rest.unlock?.reason || ""}` };
  if (rest?.phase !== "wind_down" || !rest.next) return { kind: "hidden", text: "" };
  const minutes = Math.max(0, Math.ceil((rest.next.start_ts - now) / 60));
  return minutes <= 5
    ? { kind: "urgent", text: `Rest in ${minutes} min — send your last instruction` }
    : { kind: "wind_down", text: `Rest starts at ${clock(rest.next.start_ts)} · ${minutes} min` };
}
function digestSummary(digest) {
  const sessions = Array.isArray(digest?.sessions) ? digest.sessions : [];
  const waiting = sessions.filter((s) => s.state === "waiting").length;
  const unlocks = (digest?.ledger || []).filter((entry) => entry.kind === "unlock").length;
  return `Overnight: ${sessions.length} session${sessions.length === 1 ? "" : "s"} active · ${waiting} waiting on you · ${unlocks} unlock${unlocks === 1 ? "" : "s"}`;
}

function createRestController({ document, api, isStale, cleanupApp, renderApp, selectSession, resetLock, claimLock, cacheStorage, storage = typeof localStorage === "undefined" ? null : localStorage, now = () => Date.now() / 1000, setInterval: every = setInterval, clearInterval: cancel = clearInterval }) {
  let state = null, timer = null, mounted = false, offline = false, checking = false, lastRefresh = 0, lastAttempt = 0;
  let host = null, banner = null, digestHost = null, expanded = false, digest = null;
  let generation = 0;
  let noticeDismissed = false;
  try { noticeDismissed = storage?.getItem(NOTICE_DISMISSED_KEY) === "1"; } catch (_) {}
  const node = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  };
  function stop() { generation++; if (timer !== null) cancel(timer); timer = null; mounted = false; }
  function clearCache() {
    if (cacheStorage?.delete) void Promise.resolve(cacheStorage.delete("codoxear-api-v1")).catch(() => {});
  }
  function showApp(rest) {
    stop(); writeSchedule(storage, rest); state = rest; offline = false; resetLock(); renderApp(); mount();
  }
  function showOfflineIfInWindow() {
    const stored = readSchedule(storage);
    const current = upcomingWindow(stored, now());
    if (!current) return false;
    showRest({ ...stored, current }, true);
    return true;
  }
  function showRest(rest, isOffline = false) {
    stop(); claimLock(); cleanupApp(); clearCache(); writeSchedule(storage, rest); state = rest || {}; offline = isOffline;
    if (offline && !state.current) state = { ...state, current: upcomingWindow(state, now()) };
    const root = document.getElementById("root") || document.body;
    host = node("section", "restScreen");
    const card = node("div", "restScreenCard");
    const title = node("h1", "", state.current?.end_ts ? `Resting until ${clock(state.current.end_ts)}` : "Resting");
    const description = node("p", "", "Your agents keep running. Nothing is lost.");
    const controls = node("div", "restControls");
    const error = node("p", "restError"); error.setAttribute("role", "status");
    card.append(title, description, controls, error); host.appendChild(card); root.replaceChildren(host);
    if (typeof window !== "undefined" && typeof window.__codoxearMarkBootstrapped === "function") window.__codoxearMarkBootstrapped();
    let request = state.request || null;
    let busy = false;
    let reasonInput = null, renderedStage = "";
    function renderControls() {
      if (request && now() >= request.expires_at) {
        request = null; reasonInput = null; error.textContent = "Request expired — start again.";
      }
      const stage = offline ? "offline" : !request ? `request:${busy}` : now() < request.ready_at ? `waiting:${countdown(request.ready_at - now())}` : `reason:${busy}`;
      if (stage === renderedStage) return;
      renderedStage = stage;
      if (offline) { controls.replaceChildren(node("p", "restOffline", "Reconnect to unlock.")); return; }
      if (!request) {
        const button = node("button", "", "Emergency unlock"); button.type = "button"; button.disabled = busy;
        button.onclick = async () => {
          busy = true; error.textContent = ""; renderControls();
          try { state = await api("/api/rest/unlock/request", { method: "POST" }); request = state.request; }
          catch (e) { if (e.obj?.rest) state = e.obj.rest; error.textContent = e.message; }
          finally { busy = false; renderControls(); }
        };
        controls.replaceChildren(button); return;
      }
      if (now() < request.ready_at) {
        const button = node("button", "", `Unlock available in ${countdown(request.ready_at - now())}`);
        button.type = "button"; button.disabled = true; controls.replaceChildren(button); return;
      }
      if (!reasonInput) {
        reasonInput = node("input", "restReason"); reasonInput.type = "text"; reasonInput.placeholder = "Reason for unlocking";
        reasonInput.setAttribute("aria-label", "Reason for unlocking");
      }
      const button = node("button", "primary", "Unlock"); button.type = "button";
      const update = () => { button.disabled = busy || reasonInput.value.trim().length < 3; };
      reasonInput.oninput = update; update();
      button.onclick = async () => {
        busy = true; update(); error.textContent = "";
        try { const result = await api("/api/rest/unlock", { method: "POST", body: { reason: reasonInput.value.trim() } }); showApp(result); }
        catch (e) { if (e.obj?.rest) { state = e.obj.rest; request = state.request; } error.textContent = e.message; busy = false; renderControls(); }
      };
      controls.replaceChildren(reasonInput, button);
    }
    renderControls();
    let rechecking = false, lastCheck = 0;
    timer = every(async () => {
      if (!host?.isConnected) return;
      renderControls();
      const ended = state.current?.end_ts && now() >= state.current.end_ts;
      if (!rechecking && (ended || offline) && now() - lastCheck >= 5) {
        rechecking = true; lastCheck = now(); const g = generation;
        try {
          const me = await api("/api/me", { cache: "no-store", timeoutMs: 5000 });
          if (g !== generation || isStale(me)) return;
          if (me.rest?.phase !== "closed") showApp(me.rest);
          else if (offline) showRest(me.rest);
        } catch (_) { /* Remain on the rest screen until the server answers. */ }
        finally { rechecking = false; }
      }
    }, 1000);
  }
  async function refreshDigest() {
    const g = generation;
    try { const data = await api("/api/rest/digest", { cache: "no-store" }); if (g !== generation || isStale(data)) return; digest = data; renderDigest(); }
    catch (e) { if (g === generation) console.warn("rest digest unavailable", e); }
  }
  function renderDigest() {
    if (!digestHost) return;
    digestHost.replaceChildren();
    if (state?.enabled === false) {
      digestHost.hidden = noticeDismissed;
      if (noticeDismissed) return;
      const card = node("div", "restDigest restOffNotice");
      const head = node("div", "restDigestHead");
      const text = node("p", "restOffNoticeText", REST_OFF_COPY);
      const dismiss = node("button", "restDigestDismiss", "×");
      dismiss.type = "button"; dismiss.setAttribute("aria-label", "Dismiss rest mode notice");
      dismiss.onclick = () => {
        noticeDismissed = true;
        try { storage?.setItem(NOTICE_DISMISSED_KEY, "1"); } catch (_) {}
        renderDigest();
      };
      head.append(text, dismiss); card.appendChild(head); digestHost.appendChild(card);
      return;
    }
    digestHost.hidden = !state?.enabled || !digest?.show;
    if (digestHost.hidden) return;
    const card = node("div", "restDigest"); const head = node("div", "restDigestHead");
    const toggle = node("button", "restDigestToggle", digestSummary(digest)); toggle.type = "button"; toggle.setAttribute("aria-expanded", String(expanded));
    toggle.onclick = () => { expanded = !expanded; renderDigest(); };
    const dismiss = node("button", "restDigestDismiss", "×"); dismiss.type = "button"; dismiss.setAttribute("aria-label", "Dismiss overnight digest");
    dismiss.onclick = async () => {
      dismiss.disabled = true;
      try { await api("/api/rest/digest/dismiss", { method: "POST", body: { window_start: digest.window.start_ts } }); digest = null; renderDigest(); }
      catch (e) { dismiss.disabled = false; dismiss.title = e.message; }
    };
    head.append(toggle, dismiss); card.appendChild(head);
    if (expanded) {
      const detail = node("div", "restDigestDetails");
      for (const session of digest.sessions || []) {
        const row = node("button", "restDigestSession", `${session.display_name} · ${session.state} · ${clock(session.updated_ts)}`); row.type = "button";
        row.onclick = () => selectSession(session.session_id); detail.appendChild(row);
      }
      for (const entry of digest.ledger || []) {
        const label = entry.kind === "unlock" ? `Unlocked: ${entry.reason || ""}` : entry.kind === "server_start" ? "Server restarted during rest" : entry.kind === "clock_back" ? "Clock moved back" : entry.kind === "rearm" ? "Returned to rest" : entry.kind === "unlock_request" ? "Unlock requested" : "";
        if (label) detail.appendChild(node("div", "restDigestLedger", `${clock(entry.ts)} · ${label}`));
      }
      card.appendChild(detail);
    }
    digestHost.appendChild(card);
  }
  function renderBanner() {
    if (!banner) return;
    const view = bannerState(state, now()); banner.hidden = view.kind === "hidden"; banner.dataset.kind = view.kind;
    banner.replaceChildren(node("span", "", view.text));
    if (view.kind === "unlocked") {
      const button = node("button", "", "Back to rest"); button.type = "button";
      button.onclick = async () => {
        button.disabled = true;
        try { showRest(await api("/api/rest/rearm", { method: "POST" })); }
        catch (e) { button.disabled = false; button.title = e.message; }
      }; banner.appendChild(button);
    }
  }
  async function refresh(boundary = false) {
    if (checking) return; checking = true; lastAttempt = now(); const g = generation;
    try {
      const next = await api("/api/rest", { cache: "no-store", timeoutMs: 5000 });
      if (g !== generation) return;
      if (isStale(next)) { if (boundary) showRest(state, true); return; }
      const previous = state?.phase; state = next; lastRefresh = now(); writeSchedule(storage, next);
      if (next.phase === "closed") { showRest(next); return; }
      renderBanner(); renderDigest();
      if ((previous === "closed" || previous === "unlocked") && next.phase !== previous) void refreshDigest();
    } catch (_) { if (g === generation && boundary) showRest(state, true); }
    finally { checking = false; }
  }
  function mount() {
    const sessions = document.getElementById("sessions"); const main = document.querySelector(".main");
    if (!sessions?.parentNode || !main) return;
    mounted = true; banner = node("div", "restBanner"); banner.hidden = true;
    const topbar = typeof main.querySelector === "function" ? main.querySelector(".topbar") : null;
    main.insertBefore(banner, topbar ? topbar.nextSibling : main.firstChild);
    digestHost = node("div", "restDigestLead"); digestHost.hidden = true; sessions.parentNode.insertBefore(digestHost, sessions);
    renderBanner(); renderDigest(); void refreshDigest(); lastRefresh = now();
    timer = every(() => {
      if (!mounted) return;
      renderBanner();
      const boundary = !!(state?.enabled && state.next?.start_ts && now() >= state.next.start_ts);
      const warning = !!(state?.phase === "open" && state.next?.start_ts && now() >= state.next.start_ts - (state.warn_minutes || 30) * 60);
      const ended = !!(state?.phase === "unlocked" && state.current?.end_ts && now() >= state.current.end_ts);
      if (boundary || ((warning || ended || now() - lastRefresh >= 300) && now() - lastAttempt >= 5)) void refresh(boundary);
    }, 1000);
    void refresh();
  }
  return Object.freeze({ showRest, showApp, showOfflineIfInWindow, stop, refresh });
}
export { upcomingWindow, countdown, bannerState, digestSummary, createRestController, createRestSettingsSection };
