"""The restate prompt's exact text, executed from the real module.

The wording is the feature: a silent change to these rules changes what the
agent does, so the sent string is pinned here rather than described.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from frontend_module_loader import module_path

MODULE = module_path("app_restate_prompt.js")

HARNESS = r"""
const out = {};
const prompt = ctx.window.CodoxearRestatePrompt;

out.constants = {
  marker: prompt.RESTATE_MARKER,
  sentinel: prompt.RESTATE_SENTINEL,
  maxChars: prompt.RESTATE_MAX_REQUEST_CHARS,
  skipPrefix: prompt.restateSkipPrefix(),
};

out.simple = prompt.buildRestatePrompt("why is the tail slow?");
out.multiline = prompt.buildRestatePrompt("first line\n\nthird line\n");
out.crlf = prompt.buildRestatePrompt("windows\r\nline\r\n");
out.long = (() => {
  const text = "x".repeat(prompt.RESTATE_MAX_REQUEST_CHARS + 250);
  return prompt.buildRestatePrompt(text);
})();
out.customMax = prompt.buildRestatePrompt("abcdefghij", { maxChars: 4 });
out.compose = {
  withDraft: prompt.composeRestateMessage(prompt.buildRestatePrompt("the request"), "do it faster"),
  blockOnly: prompt.composeRestateMessage(prompt.buildRestatePrompt("the request"), "   "),
  noBlock: prompt.composeRestateMessage("", "just my text"),
  slash: prompt.composeRestateMessage(prompt.buildRestatePrompt("the request"), "/model opus"),
  slashAfterSpace: prompt.composeRestateMessage(prompt.buildRestatePrompt("the request"), "   /effort high"),
  multilineDraft: prompt.composeRestateMessage("BLOCK", "line one\nline two"),
};
out.detection = {
  built: prompt.isRestateText(prompt.buildRestatePrompt("hello")),
  plain: prompt.isRestateText("hello"),
  leadingSpace: prompt.isRestateText("   \u21ba Restating my last request"),
  nonString: prompt.isRestateText(null),
};
try {
  prompt.buildRestatePrompt("   ");
  out.emptyThrew = false;
} catch (error) {
  // Cross-realm: the module throws inside the vm context, so compare by name.
  out.emptyThrew = Boolean(error) && error.name === "TypeError";
}
console.log(JSON.stringify(out));
"""


def _run() -> dict:
    source = MODULE.read_text(encoding="utf-8")
    js = (
        "const vm = require('vm');\n"
        "const ctx = { window: {}, console, Date, URL, encodeURIComponent };\n"
        "vm.createContext(ctx);\n"
        "vm.runInContext(" + json.dumps(source) + ", ctx);\n"
        + HARNESS
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".js", encoding="utf-8") as script:
        script.write(js)
        script.flush()
        proc = subprocess.run(["node", script.name], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return json.loads(proc.stdout)


def test_sentinel_opens_the_message_and_names_the_intent() -> None:
    out = _run()
    assert out["constants"]["marker"] == "\u21ba Restating my last request"
    assert out["constants"]["sentinel"] == "\u21ba Restating my last request \u2014 answer with results, not activity."
    assert out["simple"].startswith(out["constants"]["sentinel"] + "\n\n")


def test_request_is_quoted_verbatim() -> None:
    text = _run()["simple"]
    assert "> why is the tail slow?" in text.split("\n")


def test_blank_lines_inside_the_request_stay_inside_the_quote() -> None:
    text = _run()["multiline"]
    assert "> first line\n>\n> third line" in text


def test_windows_line_endings_are_normalized() -> None:
    text = _run()["crlf"]
    assert "> windows\n> line" in text
    assert "\r" not in text


def test_every_instruction_rule_is_present() -> None:
    text = _run()["simple"]
    assert "Answer it directly:" in text
    assert "Lead with the conclusion" in text
    # Process, not conclusions.
    assert "No play-by-play of what you tried, read, ran or discarded" in text
    # Standing alone: no labels, no back-references, no undefined terms.
    assert "Write it so it stands alone" in text
    assert "I have read none of your progress reports" in text
    assert "no shorthand labels" in text
    assert "no back-references" in text
    # Concision is scoped to process.
    assert "Be concise: short on process, not on meaning" in text
    # The answer is restated, not pointed at.
    assert "state it again here in full rather than pointing back at it" in text
    # Domain-neutral: no implementation vocabulary leaked into the template.
    assert "file" not in text.lower().split("if you already reached")[0]
    assert "command" not in text.lower()
    assert "function" not in text.lower()


def test_a_long_request_is_elided_with_its_real_length() -> None:
    out = _run()
    max_chars = out["constants"]["maxChars"]
    quoted = [line for line in out["long"].split("\n") if line.startswith("> x")][0]
    assert quoted.count("x") == max_chars
    assert "> \u2026[250 characters elided]" in out["long"]


def test_a_custom_cap_is_honored() -> None:
    text = _run()["customMax"]
    assert "> abcd\n> \u2026[6 characters elided]" in text


def test_an_empty_request_is_a_programming_error() -> None:
    assert _run()["emptyThrew"] is True


def test_restate_text_is_detected_by_its_marker() -> None:
    detection = _run()["detection"]
    assert detection == {"built": True, "plain": False, "leadingSpace": True, "nonString": False}


def test_skip_prefix_is_the_stable_opening_words() -> None:
    assert _run()["constants"]["skipPrefix"] == "\u21ba Restating my last request"


def test_a_staged_block_is_separated_from_the_draft_by_a_rule() -> None:
    compose = _run()["compose"]
    text = compose["withDraft"]
    assert text.startswith("↺ Restating my last request")
    # A blank line before the rule keeps it a rule: `---` under text is a heading.
    assert "\n\n---\n\ndo it faster" in text
    assert text.endswith("do it faster")
    # The draft is trimmed at the boundary, never inside the block.
    assert compose["multilineDraft"] == "BLOCK\n\n---\n\nline one\nline two"


def test_a_staged_block_alone_is_the_whole_message() -> None:
    compose = _run()["compose"]
    assert compose["blockOnly"].startswith("↺ Restating my last request")
    assert "---" not in compose["blockOnly"]
    assert compose["noBlock"] == "just my text"


def test_a_slash_command_never_carries_the_block() -> None:
    compose = _run()["compose"]
    assert compose["slash"] == "/model opus"
    assert compose["slashAfterSpace"] == "   /effort high"
