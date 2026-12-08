"""The session list carries the backend command inventory only where it is used.

Every Pi row used to repeat the same ~90-entry command/skill registry, which was
324 KiB of the 503 KiB a changed listing carried for 26 sessions. The client
names the selected session, and only that row keeps the list; the ETag channel
must keep working through the query string.
"""
import json
import subprocess

from frontend_module_loader import module_path

API = module_path("app_api.js")
NETWORK = module_path("app_network.js")

from codoxear.session_list import SessionListCoordinator


def test_the_listing_keeps_the_command_inventory_only_for_the_selected_row() -> None:
    rows = [
        {"session_id": "s1", "slash_commands": [{"name": "model", "description": "m"}], "backend_session_name": ""},
        {"session_id": "s2", "slash_commands": [{"name": "model", "description": "m"}], "backend_session_name": ""},
        {"session_id": "launch-1", "launch_state": "starting"},
    ]

    SessionListCoordinator._keep_slash_commands_for(rows, "s2")

    assert rows[0]["slash_commands"] == []
    assert rows[1]["slash_commands"] == [{"name": "model", "description": "m"}]
    # A provisional launch row has no inventory to trim and must stay intact.
    assert "slash_commands" not in rows[2]

    # With nothing selected (first paint, no selection yet) every row is small.
    SessionListCoordinator._keep_slash_commands_for(rows, "")
    assert rows[1]["slash_commands"] == []


def test_session_list_url_with_a_selection_still_uses_the_etag_channel() -> None:
    source = "const API_SOURCE = " + json.dumps(API.read_text()) + ";\n"
    source += "const NETWORK_SOURCE = " + json.dumps(NETWORK.read_text()) + ";\n"
    source += r"""
const vm = require('node:vm');
const ctx = {
  console, AbortController, performance: {now: () => 0},
  setTimeout: () => 1, clearTimeout: () => {},
  window: {CodoxearUrls: {resolveAppUrl: path => 'https://example.test' + path}},
};
const requests = [];
let etag = '"abc"';
ctx.fetch = (url, options) => {
  requests.push({url, headers: options.headers || {}});
  const conditional = Object.prototype.hasOwnProperty.call(options.headers || {}, 'If-None-Match');
  if (conditional) return new Response(null, {status: 304, headers: {'ETag': etag}});
  return new Response(JSON.stringify({sessions: []}), {status: 200, headers: {'ETag': etag, 'Content-Type': 'application/json'}});
};
vm.createContext(ctx);
vm.runInContext(API_SOURCE, ctx);
vm.runInContext(NETWORK_SOURCE, ctx);
const api = ctx.window.CodoxearApi.api;
(async () => {
  const url = '/api/sessions?selected=s1';
  await api(url);
  const second = await api(url);
  if (!second || !second.sessions) throw new Error('a 304 must still resolve to the cached body');
  if (requests[1].headers['If-None-Match'] !== '"abc"') {
    throw new Error('a selected-session listing lost its ETag conditional: ' + JSON.stringify(requests[1].headers));
  }
  // A different selection is a different URL, so it must not inherit the old tag.
  await api('/api/sessions?selected=s2');
  if (requests[2].headers['If-None-Match']) throw new Error('a new selection reused the previous tag');
  console.log('OK');
})().catch((error) => { console.error(error); process.exit(1); });
"""
    result = subprocess.run(["node", "-e", source], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_the_poll_names_the_selected_session_in_the_listing_url() -> None:
    """Only the selected row carries the command inventory, so the poll names it."""
    refresh = module_path("app_session_refresh.js")
    catalog = module_path("app_session_catalog.js")
    state = module_path("app_session_state.js")
    sources = [path.read_text(encoding="utf-8") for path in (refresh, catalog, state)]
    script = (
        "const vm = require('node:vm');\n"
        "const ctx = {window: {}, console};\n"
        "vm.createContext(ctx);\n"
        f"for (const source of {json.dumps(sources)}) vm.runInContext(source, ctx);\n"
        r"""
const noop = () => {};
const paths = [];
const sessionCatalog = ctx.window.CodoxearSessionCatalog.createSessionCatalog({consoleError: noop});
const sessionState = ctx.window.CodoxearSessionState.createSessionState({consoleError: noop});
const options = new Proxy({
  api: async (path) => { paths.push(path); return {sessions: [], external: [], recent_cwds: [], new_session_defaults: {}, tmux_available: false}; },
  isDisposed: () => false,
  apiResponseNotModified: () => false,
  sessionCatalog,
  sessionState,
  emptyDefaults: () => ({}),
  renderSessions: () => true,
}, {get: (target, field) => (field in target ? target[field] : noop)});
const controller = ctx.window.CodoxearSessionRefresh.createSessionRefreshController(options);
(async () => {
  await controller.refreshSessions();
  sessionState.set('selected', 'broker-9');
  await controller.refreshSessions();
  sessionState.set('selected', '');
  await controller.refreshSessions();
  console.log(JSON.stringify(paths));
})().catch((error) => {console.error(error); process.exit(1);});
"""
    )
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    # The parameter is always present (empty when nothing is selected): its
    # presence is what tells the server to trim, while an older client that
    # omits it still gets the inventory on every row.
    assert json.loads(result.stdout) == [
        "/api/sessions?selected=",
        "/api/sessions?selected=broker-9",
        "/api/sessions?selected=",
    ]
