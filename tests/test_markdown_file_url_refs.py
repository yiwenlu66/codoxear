"""Behavioral coverage for `file://` URL references to local files.

Editors (and agents describing one) write an absolute path as a `file://` URL:
`[config.json](file:///home/me/.pi/agent/config.json)` or the GitHub/VS Code
line-anchored form `connection.ts#L73-L82`. Codoxear's transcript must resolve
those to the same inline file link a bare absolute path already gets — a
`file:` anchor would otherwise be dropped by the sanitiser and rendered as plain
`label (href)` text.

These tests execute the real module in a Node VM: `parseLocalFileRef` directly,
and `rewriteTextFileRefs` / `rewriteInlineCodeFileRefs` against a minimal fake
DOM (the pattern `test_markdown_mention_refs.py` uses).
"""
from __future__ import annotations

from frontend_module_loader import module_path

import json
import subprocess
import textwrap


APP_MARKDOWN_JS = module_path("app_markdown.js")


def run_markdown_vm(body: str) -> object:
    source = APP_MARKDOWN_JS.read_text(encoding="utf-8")
    script = textwrap.dedent(
        f"""
        const vm = require("vm");
        const source = {json.dumps(source)};
        const ctx = {{
          URL,
          location: {{ origin: "http://localhost", href: "http://localhost/" }},
          window: {{ CodoxearUrls: {{ resolveAppUrl: (path) => path }} }},
        }};
        vm.createContext(ctx);
        vm.runInContext(source, ctx);
        const api = ctx.window.CodoxearMarkdown;

        function makeRoot(tagName) {{
          return {{ tagName, parentElement: null }};
        }}
        function textNode(text, parent) {{
          return {{
            nodeValue: text,
            parentElement: parent,
            replaced: null,
            replaceWith(fragment) {{ this.replaced = fragment; }},
          }};
        }}
        function makeDoc(nodes) {{
          const pending = nodes.slice();
          return {{
            createTreeWalker() {{ return {{ nextNode() {{ return pending.length ? pending.shift() : null; }} }}; }},
            createDocumentFragment() {{
              return {{ children: [], append(...items) {{ this.children.push(...items); }} }};
            }},
            createElement(tag) {{
              return {{ tagName: String(tag).toUpperCase(), dataset: {{}}, textContent: "", children: [], appendChild(child) {{ this.children.push(child); }} }};
            }},
          }};
        }}
        function spanSummary(span) {{
          const line = span.dataset.candidateFileLine;
          return {{ path: span.dataset.candidateFilePath, line: line == null ? null : String(line), label: span.textContent }};
        }}
        function fragmentSummary(fragment) {{
          return fragment.children
            .filter((child) => typeof child !== "string" || child !== "")
            .map((child) => (typeof child === "string" ? {{ text: child }} : spanSummary(child)));
        }}
        function codeNode(text) {{
          return {{
            tagName: "CODE",
            parentElement: null,
            textContent: text,
            replaced: null,
            replaceChildren(...children) {{ this.replaced = children; }},
          }};
        }}
        let result = null;
        """
    ) + textwrap.dedent(body) + "\nprocess.stdout.write(JSON.stringify(result));\n"
    completed = subprocess.run(["node", "-e", script], text=True, capture_output=True, check=False)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_file_url_paths_resolve_like_bare_absolute_paths() -> None:
    cases = [
        "file:///home/me/.pi/agent/config.json",
        "file:///home/me/src/acp/connection.ts#L73-L82",
        "file:///home/me/src/acp/connection.ts#L73-82",
        "file:///home/me/src/acp/connection.ts#L73",
        "file:///home/me/src/acp/connection.ts:73",
        "file://localhost/home/me/a.ts",
        "FILE:///home/me/a.ts",
        "file:///home/me/a%20b.ts",
        "file:///home/me/report.html#section-2",
        "file:///home/me/raw.md?plain=1",
        "file:///home/me/a%23b.ts",
        "file://server/share/a.ts",
        "file:///with/a/trailing-hyphen-/a.ts",
        "https://example.com/a.ts",
        "mailto:me@example.com",
    ]
    result = run_markdown_vm(
        "const refs = " + json.dumps(cases) + ".map((raw) => [raw, api.parseLocalFileRef(raw)]);\n"
        "result = { refs };"
    )
    assert dict(result["refs"]) == {
        "file:///home/me/.pi/agent/config.json": {"path": "/home/me/.pi/agent/config.json", "line": None},
        "file:///home/me/src/acp/connection.ts#L73-L82": {"path": "/home/me/src/acp/connection.ts", "line": 73},
        "file:///home/me/src/acp/connection.ts#L73-82": {"path": "/home/me/src/acp/connection.ts", "line": 73},
        "file:///home/me/src/acp/connection.ts#L73": {"path": "/home/me/src/acp/connection.ts", "line": 73},
        "file:///home/me/src/acp/connection.ts:73": {"path": "/home/me/src/acp/connection.ts", "line": 73},
        "file://localhost/home/me/a.ts": {"path": "/home/me/a.ts", "line": None},
        "FILE:///home/me/a.ts": {"path": "/home/me/a.ts", "line": None},
        "file:///home/me/a%20b.ts": {"path": "/home/me/a b.ts", "line": None},
        "file:///home/me/report.html#section-2": {"path": "/home/me/report.html", "line": None},
        "file:///home/me/raw.md?plain=1": {"path": "/home/me/raw.md", "line": None},
        "file:///home/me/a%23b.ts": {"path": "/home/me/a#b.ts", "line": None},
        "file://server/share/a.ts": None,
        "file:///with/a/trailing-hyphen-/a.ts": {"path": "/with/a/trailing-hyphen-/a.ts", "line": None},
        "https://example.com/a.ts": None,
        "mailto:me@example.com": None,
    }


def test_prose_file_url_tokens_become_candidate_links() -> None:
    cases = [
        "open file:///home/me/src/acp/connection.ts#L73-L82 now",
        "open file:///home/me/src/acp/connection.ts now",
        "(file:///home/me/config.json)",
        "看看file:///home/me/报告.md",
        "https://example.com/a.ts stays a url",
        "file://server/share/a.ts is not local",
        "bare /home/me/a.ts#L73-L82 links",
        "bare /home/me/a.ts#L73-82 links",
    ]
    result = run_markdown_vm(
        "const cases = " + json.dumps(cases) + ";\n"
        "const rows = cases.map((text) => {\n"
        "  const root = makeRoot('DIV');\n"
        "  const node = textNode(text, root);\n"
        "  const doc = makeDoc([node]);\n"
        "  api.rewriteTextFileRefs(root, doc, {});\n"
        "  return { text, parts: node.replaced ? fragmentSummary(node.replaced) : null };\n"
        "});\n"
        "result = { rows };"
    )
    assert result["rows"] == [
        {
            "text": "open file:///home/me/src/acp/connection.ts#L73-L82 now",
            "parts": [
                {"text": "open "},
                {
                    "path": "/home/me/src/acp/connection.ts",
                    "line": "73",
                    "label": "file:///home/me/src/acp/connection.ts#L73-L82",
                },
                {"text": " now"},
            ],
        },
        {
            "text": "open file:///home/me/src/acp/connection.ts now",
            "parts": [
                {"text": "open "},
                {
                    "path": "/home/me/src/acp/connection.ts",
                    "line": None,
                    "label": "file:///home/me/src/acp/connection.ts",
                },
                {"text": " now"},
            ],
        },
        {
            "text": "(file:///home/me/config.json)",
            "parts": [
                {"text": "("},
                {"path": "/home/me/config.json", "line": None, "label": "file:///home/me/config.json"},
                {"text": ")"},
            ],
        },
        # Same boundary rule as a bare path: CJK prose has no inter-word space,
        # so a token glued to it has no boundary (a `@` mention supplies one).
        {"text": "看看file:///home/me/报告.md", "parts": None},
        {"text": "https://example.com/a.ts stays a url", "parts": None},
        {"text": "file://server/share/a.ts is not local", "parts": None},
        {
            "text": "bare /home/me/a.ts#L73-L82 links",
            "parts": [{"text": "bare "}, {"path": "/home/me/a.ts", "line": "73", "label": "/home/me/a.ts#L73-L82"}, {"text": " links"}],
        },
        {
            "text": "bare /home/me/a.ts#L73-82 links",
            "parts": [{"text": "bare "}, {"path": "/home/me/a.ts", "line": "73", "label": "/home/me/a.ts#L73-82"}, {"text": " links"}],
        },
    ]


def test_inline_code_file_url_becomes_a_link() -> None:
    result = run_markdown_vm(
        """
        const root = makeRoot("DIV");
        const cases = ["file:///home/me/config.json", "https://example.com/a.ts", "file:///home/me/a.ts#L73-L82"];
        result = {
          rows: cases.map((text) => {
            const code = codeNode(text);
            root.querySelectorAll = () => [code];
            api.rewriteInlineCodeFileRefs(root, makeDoc([]), {});
            return { text, parts: code.replaced ? code.replaced.map(spanSummary) : null };
          }),
        };
        """
    )
    assert result["rows"] == [
        {
            "text": "file:///home/me/config.json",
            "parts": [{"path": "/home/me/config.json", "line": None, "label": "file:///home/me/config.json"}],
        },
        {"text": "https://example.com/a.ts", "parts": None},
        {
            "text": "file:///home/me/a.ts#L73-L82",
            "parts": [{"path": "/home/me/a.ts", "line": "73", "label": "file:///home/me/a.ts#L73-L82"}],
        },
    ]
