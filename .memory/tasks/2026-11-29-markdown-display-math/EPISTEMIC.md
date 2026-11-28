# Epistemic model: display `$$` math

## Phenomenon

`$$\n<latex>\n$$` in an assistant message reached the transcript as literal text
(`$$<br>\mathrm{PPL} = …`), while `$x_1,\dots,x_N$` in the same message rendered.

## Mechanism (established)

`app_markdown.js` extracts math into opaque `@@MATHn@@` tokens before marked runs.
`extractMathFromText` split the text into lines and applied `extractDollarMath`
per line, so `/\$\$([\s\S]+?)\$\$/` could never match a `$$` opener and closer on
different lines. `\[...\]`/`\(...\)` had been moved to a full-text pass in
`e00ab51f`, which is why only the dollar display form was broken (OPS 1, 2).
Second symptom of the same leak: markdown ate `\exp\!` down to `\exp!`.

Same-ordering bug in the other direction: that full-text pass ran *before*
fence detection, so `\[...\]`/`\(...\)` inside a fenced block were extracted and
substituted into `<code>` (OPS 3, 7).

## Fix

Fences first, then math per prose run: `\[…\]`, `\(…\)` and `$$…$$` over the
run; inline `$…$` per line (its span cannot cross a newline). Two display forms
so neither widens the other's blast radius: a `$$` that opens its line may span
lines but never across a blank line; a mid-line `$$` pairs only within its line.
One rule: code is never math.

## Evidence that the change is not a regression

5000-message corpus from real Pi session logs rendered with old and new modules
(OPS 5): every diff is either the intended fix (`katex-display` appearing where
there was none, `\[`/`\(` no longer mangling code) or a reshuffle of the same
pre-existing `$`-flanking false positives (Python regex literals in prose,
3 errors → 5 in one pathological document). The punctuation-only-body guard
additionally drops exactly two bodies corpus-wide, `...` and `"):  #` (OPS 11).
No case loses a legitimate equation.

## Verification

- `tests/test_markdown_renderer_source.py`: extraction contract (multi-line
  `$$`, fence immunity for `$$`/`\[`/`\(`, no fence→prose pairing, blank-line
  boundary, mid-line `$$` cannot open a block, inline `$` line-boundedness).
- `tests/test_katex_rendering.py`: real vendored KaTeX; `katex-display` plus an
  intact `\exp\!\left(` annotation.
- `scripts/docker_math_render_verify.py` (OPS 6): PASS at commit `0a249c17`,
  desktop + coarse-pointer phone, real bundle in a browser.
- Deployed snapshot moved to `0a249c17` (OPS 8).

## Open

None. A wide display equation on a phone scrolls inside its own box
(`.md .katex-display { overflow-x: auto }`); page overflow stays 0, pinned.
