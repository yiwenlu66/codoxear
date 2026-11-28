from frontend_module_loader import module_path
import json
import subprocess
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_MARKDOWN_JS = module_path("app_markdown.js")


def run_renderer_with_marked_stub(markdown: str) -> tuple[str, str]:
    source = APP_MARKDOWN_JS.read_text(encoding="utf-8")
    js = textwrap.dedent(
        f"""
        const vm = require("vm");
        let parsed = "";
        const ctx = {{
          URL,
          location: {{ origin: "http://localhost", href: "http://localhost/" }},
          console,
          window: {{
            marked: {{ parse(value) {{ parsed = value; return `<p>${{value}}</p>`; }} }},
            CodoxearUrls: {{ resolveAppUrl: (path) => new URL(String(path ?? "").replace(/^\\//, ""), "http://localhost/").toString() }},
          }},
        }};
        vm.createContext(ctx);
        vm.runInContext({json.dumps(source)}, ctx);
        const html = ctx.window.CodoxearMarkdown.mdToHtml({json.dumps(markdown)});
        process.stdout.write(JSON.stringify([parsed, html]));
        """
    )
    proc = subprocess.run(["node", "-e", js], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return tuple(json.loads(proc.stdout))


class TestMarkdownRendererSource(unittest.TestCase):
    def test_math_is_extracted_before_marked_including_single_dollars(self) -> None:
        parsed, html = run_renderer_with_marked_stub("Inline $x$; display $$y$$; and \\(z\\).")
        self.assertNotIn("$x$", parsed)
        self.assertNotIn("$$y$$", parsed)
        self.assertNotIn("\\(z\\)", parsed)
        self.assertIn("@@MATH0@@", parsed)
        self.assertIn("md-math-fallback md-math-inline", html)
        self.assertIn("md-math-fallback md-math-display", html)

    def test_inline_dollar_math_accepts_plain_tex_expressions(self) -> None:
        for expression in ("x", "p(x)", "O(n)", "n+1", "E = mc^2"):
            with self.subTest(expression=expression):
                markdown = f"Formula: ${expression}$."
                parsed, html = run_renderer_with_marked_stub(markdown)
                self.assertNotIn(f"${expression}$", parsed)
                self.assertIn("@@MATH0@@", parsed)
                self.assertIn(
                    f'<span class="md-math-fallback md-math-inline">\\({expression}\\)</span>',
                    html,
                )

    def test_currency_dollar_amounts_stay_literal(self) -> None:
        for markdown in ("$72 to $102", "$5 and $10", "$5-$10", "$99.99"):
            with self.subTest(markdown=markdown):
                parsed, html = run_renderer_with_marked_stub(markdown)
                self.assertEqual(markdown, parsed)
                self.assertIn(markdown, html)
                self.assertNotIn("md-math-fallback", html)

    def test_math_does_not_rewrite_code_spans_or_fenced_code(self) -> None:
        parsed, _html = run_renderer_with_marked_stub("`$code$`\n\n```text\n$also_code$\n```")
        self.assertIn("`$code$`", parsed)
        self.assertIn("$also_code$", parsed)

    def test_display_math_delimiters_may_occupy_their_own_lines(self) -> None:
        markdown = "before\n\n$$\n\\frac{a}{b}\n$$\n\nafter"
        parsed, html = run_renderer_with_marked_stub(markdown)
        self.assertNotIn("$$", parsed)
        self.assertIn("@@MATH0@@", parsed)
        self.assertIn("before", parsed)
        self.assertIn("after", parsed)
        self.assertIn('<span class="md-math-fallback md-math-display">\\[\\frac{a}{b}\\]</span>', html)

    def test_code_fences_are_never_math(self) -> None:
        for markdown in (
            "```text\n$$\nnot math\n$$\n```",
            "```text\n\\[\nnot math\n\\]\n```",
            "```text\n\\(not math\\)\n```",
        ):
            with self.subTest(markdown=markdown):
                parsed, html = run_renderer_with_marked_stub(markdown)
                self.assertIn("not math", parsed)
                self.assertNotIn("@@MATH", parsed)
                self.assertNotIn("md-math-fallback", html)

    def test_display_math_does_not_pair_a_fence_with_later_prose(self) -> None:
        markdown = "```text\n$$\n```\n\nprose half $$ and half $$ again"
        parsed, _html = run_renderer_with_marked_stub(markdown)
        self.assertIn("@@MATH0@@", parsed)
        self.assertIn("prose half @@MATH0@@ again", parsed)
        self.assertEqual(parsed.count("$$\n"), 1)

    def test_display_math_does_not_span_a_blank_line(self) -> None:
        markdown = "prose with a stray $$ here\n\nand another $$ later"
        parsed, html = run_renderer_with_marked_stub(markdown)
        self.assertEqual(markdown, parsed)
        self.assertNotIn("md-math-fallback", html)

    def test_single_line_display_math_keeps_rendering_in_prose(self) -> None:
        parsed, html = run_renderer_with_marked_stub("显示公式 $$\\frac{a}{b}$$ 结束")
        self.assertEqual("显示公式 @@MATH0@@ 结束", parsed)
        self.assertIn('<span class="md-math-fallback md-math-display">\\[\\frac{a}{b}\\]</span>', html)

    def test_midline_dollars_never_open_a_block_equation(self) -> None:
        # Only a `$$` that opens its line may span lines, so an adjacent `$$$
        # placeholder cannot pair with a real equation on a later line and
        # swallow the text between them.
        parsed, _html = run_renderer_with_marked_stub('call("$$$")\nand $$\\frac{a}{b}$$ end')
        self.assertEqual('call("$$$")\nand @@MATH0@@ end', parsed)

    def test_display_math_body_must_have_something_to_typeset(self) -> None:
        # Prose that names the delimiters must stay prose; padded real math
        # (spaces around the body) must still render.
        for markdown in ("why does ($$ ... $$) not render?", "a $$ $$ b", "a $$\t$$ b"):
            with self.subTest(markdown=markdown):
                parsed, html = run_renderer_with_marked_stub(markdown)
                self.assertEqual(markdown, parsed)
                self.assertNotIn("md-math-fallback", html)
        parsed, html = run_renderer_with_marked_stub("padded $$ x $$ math")
        self.assertEqual("padded @@MATH0@@ math", parsed)
        self.assertIn('<span class="md-math-fallback md-math-display">\\[x\\]</span>', html)

    def test_inline_dollar_math_stays_within_a_line(self) -> None:
        parsed, _html = run_renderer_with_marked_stub("a $x\nb$ c")
        self.assertEqual("a $x\nb$ c", parsed)

    def test_citation_rewrite_happens_before_marked(self) -> None:
        parsed, _html = run_renderer_with_marked_stub(
            "<oai-mem-citation><citation_entries>notes/plan.md:7-9|note=[Plan]</citation_entries><rollout_ids>r1</rollout_ids></oai-mem-citation>"
        )
        self.assertIn("Memory citations:", parsed)
        self.assertIn("[Plan](~/.codex/memories/notes/plan.md#L7-9)", parsed)


if __name__ == "__main__":
    unittest.main()
