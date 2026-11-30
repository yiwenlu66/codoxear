from frontend_module_loader import module_path
import json
import subprocess
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "codoxear" / "static" / "app.js"
APP_APPLICATION_JS = module_path("app_application.js")
APP_API_JS = module_path("app_api.js")
INDEX_HTML = ROOT / "codoxear" / "static" / "index.html"


def run_node_json(js: str) -> dict:
    proc = subprocess.run(["node", "-e", js], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return json.loads(proc.stdout)


def eval_api_module_real_order() -> dict:
    scripts = [APP_APPLICATION_JS, APP_API_JS]
    js = textwrap.dedent(
        f"""
        const fs = require("fs");
        const vm = require("vm");
        let now = 1000;
        const requests = [];
        const responses = [
          {{ status: 200, ok: true, etag: "etag-1", text: '{{"sessions":[{{"session_id":"s1"}}]}}' }},
          {{ status: 304, ok: true, etag: null, text: '' }},
          {{ status: 200, ok: true, etag: "etag-2", text: '{{"sessions":[{{"session_id":"s2"}}]}}' }},
          {{ status: 200, ok: true, etag: null, text: '{{"messages":[]}}' }},
          {{ status: 200, ok: true, etag: null, text: '{{"messages":[{{"kind":"init"}}]}}' }},
        ];
        const ctx = {{ AbortController, setTimeout, clearTimeout,
          URL,
          console,
          performance: {{ now() {{ now += 17; return now; }} }},
          fetch: async (url, opts) => {{
            requests.push({{ url, opts }});
            const item = responses.shift();
            return {{
              status: item.status,
              ok: item.ok,
              headers: {{ get(name) {{ return String(name).toLowerCase() === "etag" ? item.etag : null; }} }},
              text: async () => item.text,
            }};
          }},
          window: {{
            location: {{ href: "http://localhost/codoxear/", origin: "http://localhost", pathname: "/codoxear/" }},
          }},
        }};
        vm.createContext(ctx);
        for (const file of {json.dumps([str(path) for path in scripts])}) {{
          vm.runInContext(fs.readFileSync(file, "utf8"), ctx, {{ filename: file }});
        }}
        const api = ctx.window.CodoxearApi;
        (async () => {{
          const first = await api.api("/api/sessions");
          const second = await api.api("/api/sessions");
          api.clearApiCache();
          const afterClear = await api.api("/api/sessions");
          const pollMessages = await api.api("/api/sessions/s1/messages/live?cursor=abc");
          const initMessages = await api.api("/api/sessions/s1/messages/tail?init=1");
          process.stdout.write(JSON.stringify({{
            first,
            second,
            afterClear,
            pollMessages,
            initMessages,
            secondNotModified: api.apiResponseNotModified(second),
            firstNotModified: api.apiResponseNotModified(first),
            frozen: Object.isFrozen(api),
            requests,
            perf: ctx.window.CodoxearPerf.summarize(),
          }}));
        }})().catch((err) => {{ console.error(err && err.stack ? err.stack : err); process.exit(1); }});
        """
    )
    return run_node_json(js)


def eval_api_error_contract() -> dict:
    scripts = [APP_APPLICATION_JS, APP_API_JS]
    js = textwrap.dedent(
        f"""
        const fs = require("fs");
        const vm = require("vm");
        let now = 2000;
        const consoleErrors = [];
        const responses = [
          {{ status: 418, ok: false, etag: null, text: '{{"error":"teapot","detail":"short"}}' }},
          {{ status: 200, ok: true, etag: null, text: 'not json' }},
        ];
        const ctx = {{ AbortController, setTimeout, clearTimeout,
          URL,
          console: {{
            error: (...args) => consoleErrors.push(args.map((arg) => typeof arg === "string" ? arg : JSON.stringify(arg)).join(" ")),
          }},
          performance: {{ now() {{ now += 11; return now; }} }},
          fetch: async (_url, _opts) => {{
            const item = responses.shift();
            return {{
              status: item.status,
              ok: item.ok,
              headers: {{ get(name) {{ return String(name).toLowerCase() === "etag" ? item.etag : null; }} }},
              text: async () => item.text,
            }};
          }},
          window: {{
            location: {{ href: "http://localhost/codoxear/", origin: "http://localhost", pathname: "/codoxear/" }},
          }},
        }};
        vm.createContext(ctx);
        for (const file of {json.dumps([str(path) for path in scripts])}) {{
          vm.runInContext(fs.readFileSync(file, "utf8"), ctx, {{ filename: file }});
        }}
        const api = ctx.window.CodoxearApi;
        (async () => {{
          let nonOk;
          try {{
            await api.api("/api/fail");
          }} catch (err) {{
            nonOk = {{ message: err.message, status: err.status, obj: err.obj }};
          }}
          let invalid;
          try {{
            await api.api("/api/bad-json");
          }} catch (err) {{
            invalid = {{ name: err.name, message: String(err.message || "") }};
          }}
          process.stdout.write(JSON.stringify({{ nonOk, invalid, consoleErrors }}));
        }})().catch((err) => {{ console.error(err && err.stack ? err.stack : err); process.exit(1); }});
        """
    )
    return run_node_json(js)


class TestFrontendApiModuleSource(unittest.TestCase):
    def test_api_module_preserves_etag_perf_and_url_prefix_behavior(self) -> None:
        result = eval_api_module_real_order()
        self.assertEqual(result["first"], {"sessions": [{"session_id": "s1"}]})
        self.assertEqual(result["second"], {"sessions": [{"session_id": "s1"}]})
        self.assertEqual(result["afterClear"], {"sessions": [{"session_id": "s2"}]})
        self.assertEqual(result["pollMessages"], {"messages": []})
        self.assertEqual(result["initMessages"], {"messages": [{"kind": "init"}]})
        self.assertFalse(result["firstNotModified"])
        self.assertTrue(result["secondNotModified"])
        self.assertTrue(result["frozen"])
        self.assertEqual(result["requests"][0]["url"], "http://localhost/codoxear/api/sessions")
        self.assertEqual(result["requests"][1]["opts"]["headers"]["If-None-Match"], "etag-1")
        self.assertNotIn("If-None-Match", result["requests"][2]["opts"]["headers"])
        self.assertEqual(result["requests"][3]["url"], "http://localhost/codoxear/api/sessions/s1/messages/live?cursor=abc")
        self.assertEqual(result["requests"][4]["url"], "http://localhost/codoxear/api/sessions/s1/messages/tail?init=1")
        self.assertEqual(result["perf"]["api_sessions_ms"]["count"], 3)
        self.assertEqual(result["perf"]["api_messages_poll_ms"]["count"], 1)
        self.assertEqual(result["perf"]["api_messages_init_ms"]["count"], 1)

    def test_api_module_preserves_error_contract(self) -> None:
        result = eval_api_error_contract()
        self.assertEqual(result["nonOk"], {"message": "teapot", "status": 418, "obj": {"error": "teapot", "detail": "short"}})
        self.assertEqual(result["invalid"]["name"], "SyntaxError")
        self.assertIn("api: invalid json response", result["consoleErrors"][0])
        self.assertIn("/api/bad-json", result["consoleErrors"][0])


if __name__ == "__main__":
    unittest.main()


def eval_upload_progress_contract() -> dict:
    """The XHR path exists only for callers that asked to see their bytes.

    It must report upload progress, announce the confirmation phase when the
    response headers land, and keep the fetch path's outcome contract: parsed
    JSON, non-2xx as an error carrying `status`/`obj`, and caller abort as an
    AbortError.
    """
    scripts = [APP_APPLICATION_JS, APP_API_JS]
    js = textwrap.dedent(
        f"""
        const fs = require("fs");
        const vm = require("vm");
        const created = [];
        const reported = [];
        class FakeXHR {{
          // The real interface's readyState constants; api() compares against
          // HEADERS_RECEIVED to announce the confirmation phase.
          static UNSENT = 0;
          static OPENED = 1;
          static HEADERS_RECEIVED = 2;
          static LOADING = 3;
          static DONE = 4;
          constructor() {{
            this.upload = {{}};
            this.readyState = 0;
            this.status = 0;
            this.responseText = "";
            this.headers = {{}};
            this.aborted = false;
            this.sentBody = null;
            created.push(this);
          }}
          open(method, url) {{ this.method = method; this.url = url; }}
          setRequestHeader(name, value) {{ this.headers[name] = value; }}
          getResponseHeader(name) {{ return this.headers[name] === undefined ? null : this.headers[name]; }}
          send(body) {{ this.sentBody = body; }}
          abort() {{
            this.aborted = true;
            if (this.onabort) this.onabort();
          }}
          // Test controls
          progress(sent, total) {{ this.upload.onprogress({{ loaded: sent, total, lengthComputable: true }}); }}
          receiveHeaders(headers) {{
            Object.assign(this.headers, headers);
            this.readyState = 2;
            if (this.onreadystatechange) this.onreadystatechange();
          }}
          finish(status, text) {{
            this.receiveHeaders({{}});
            this.status = status;
            this.responseText = text;
            this.readyState = 4;
            if (this.onload) this.onload();
          }}
        }}
        const ctx = {{ AbortController, setTimeout, clearTimeout, URL, console, XMLHttpRequest: FakeXHR, fetch: null,
          performance: {{ now() {{ return 1; }} }},
          window: {{ location: {{ href: "http://localhost/codoxear/", origin: "http://localhost", pathname: "/codoxear/" }} }},
        }};
        vm.createContext(ctx);
        for (const file of {json.dumps([str(path) for path in scripts])}) {{
          vm.runInContext(fs.readFileSync(file, "utf8"), ctx, {{ filename: file }});
        }}
        const api = ctx.window.CodoxearApi;
        const transports = [];
        api.setTransportReporter((kind) => transports.push(kind));
        const body = new Uint8Array([1, 2, 3, 4]);
        (async () => {{
          const pending = api.api("/api/sessions/s1/inject_file", {{
            method: "POST", rawBody: body, headers: {{ "Content-Type": "application/octet-stream", "X-Codoxear-Upload-Id": "u1" }},
            onUploadProgress: (sample) => reported.push(["progress", sample.sent, sample.total]),
            onUploadSent: () => reported.push(["sent"]),
          }});
          const xhr = created[0];
          xhr.progress(2, 4);
          xhr.progress(4, 4);
          xhr.receiveHeaders({{ "X-Codoxear-Stale": null }});
          xhr.finish(200, JSON.stringify({{ ok: true, state: "committed" }}));
          const committed = await pending;

          const failing = api.api("/api/sessions/s1/inject_file", {{
            method: "POST", rawBody: body, onUploadProgress: () => {{}},
          }});
          created[1].finish(413, JSON.stringify({{ error: "too large" }}));
          let rejection = null;
          try {{ await failing; }} catch (error) {{ rejection = {{ message: error.message, status: error.status, obj: error.obj }}; }}

          const controller = new AbortController();
          const aborted = api.api("/api/sessions/s1/inject_file", {{
            method: "POST", rawBody: body, signal: controller.signal, onUploadProgress: () => {{}},
          }});
          controller.abort();
          let abortName = null;
          try {{ await aborted; }} catch (error) {{ abortName = error.name; }}

          let noProgress = null;
          try {{ await api.api("/api/sessions/s1/send", {{ method: "POST", body: {{}} , onUploadProgress: () => {{}} }}); }}
          catch (error) {{ noProgress = error.message; }}
          const fetchPath = await api.api("/api/sessions/s1", {{ method: "GET" }}).catch(() => "no-fetch");
          process.stdout.write(JSON.stringify({{
            reported, committed, rejection, abortName, noProgress, fetchPath,
            xhr: {{ method: created[0].method, url: created[0].url, headers: created[0].headers, bodyLength: created[0].sentBody.length }},
            abortedSent: created[2].aborted,
            transports,
          }}));
        }})().catch((error) => {{ console.error(error && error.stack ? error.stack : error); process.exit(1); }});
        """
    )
    return run_node_json(js)


class TestUploadProgressTransport(unittest.TestCase):
    def test_xhr_upload_reports_bytes_and_keeps_the_fetch_contract(self) -> None:
        result = eval_upload_progress_contract()
        self.assertEqual(result["reported"], [["progress", 2, 4], ["progress", 4, 4], ["sent"]])
        self.assertEqual(result["committed"], {"ok": True, "state": "committed"})
        self.assertEqual(result["rejection"], {"message": "too large", "status": 413, "obj": {"error": "too large"}})
        self.assertEqual(result["abortName"], "AbortError")
        self.assertIn("onUploadProgress requires rawBody", result["noProgress"])
        self.assertEqual(result["fetchPath"], "no-fetch")
        self.assertEqual(result["xhr"]["method"], "POST")
        self.assertTrue(result["xhr"]["url"].endswith("/api/sessions/s1/inject_file"))
        self.assertEqual(result["xhr"]["bodyLength"], 4)
        self.assertEqual(result["xhr"]["headers"]["X-Codoxear-Upload-Id"], "u1")
        self.assertTrue(result["abortedSent"])
        # A completed response is live transport evidence even when its status
        # is an error — contact happened (the 200 commit and the 413), while the
        # deliberately broken fetch reports the transport failure. Caller
        # cancellation reports nothing either way.
        self.assertEqual(result["transports"], ["live", "live", "failed"])
