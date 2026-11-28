# OPS — display `$$` math

## 2026-11-29

1. Reproduction (VM, real vendored marked+KaTeX, user's actual text):
   `mdToHtml` returned `$$<br>\mathrm{PPL} = \exp!\left(…` — literal delimiters,
   and `\exp\!` had become `\exp!` because the span was never extracted and
   markdown's backslash-escape ate `!`.
2. Read `extractMathFromText` / `extractDollarMath`: per-line `$$` extraction.
   `git show e00ab51f` — commit explicitly fixed multi-line `\[...\]` only,
   "Dollar math ($...) still runs per-line".
3. Old behaviour measured on `HEAD:codoxear/static/app_markdown.js` via the
   stripped-ESM VM harness: `$$\n\frac{a}{b}\n$$` → literal; `\[not math\]` and
   `\(not math\)` inside a fenced block → extracted (leak into code).
4. Applied the fence-first restructure in `codoxear/static/app_markdown.js`;
   user's message now yields one `katex-display` with annotation
   `\mathrm{PPL} = \exp\!\left(-\frac{1}{N}…` and the same inline math.
5. Tests: `tests/test_markdown_renderer_source.py` +4 behavioral cases,
   `tests/test_katex_rendering.py` +1 real-KaTeX case. Full suite:
   3061 passed, 2 failed — both pre-existing on `HEAD` (`test_hint_mode_coverage`
   `draftUndoBtn`, `test_pi_prompt_receipt`), verified by stashing the change.
6. Rebuilt `codoxear/static/dist/app.bundle.js` with esbuild (deploy flags).
7. Docker UI acceptance `scripts/docker_math_render_verify.py`: see below.
8. Docker UI acceptance re-run against `0a249c17`: PASS, artifacts
   `/tmp/codoxear-math-render-results.34bs927_` — displayCount 2, no fallback,
   `visibleDollarPairs` 2 (the fence's only), annotations keep
   `\exp\!\left(-…\mid x_{<i}`, fenced `$$` literal with 0 KaTeX, page overflow 0
   at 1280 and at 393 (the PPL equation scrolls inside its 280px box).
   An earlier run over `41cc8b68` failed only on the fixture's control-log check
   (the server also pushes the default session name once); fixed in the script.
9. Corpus comparison, second pass with the line-owning-delimiter rule:
   4848/5000 identical, 3 newly-correct `katex-display` documents, 0 regressions
   by classification (newKaTeX-error and text-shrink candidates all inspected by
   hand: each was the old code mangling `\[`/`\(` inside a fence or code span).
10. Deployed: `scripts/deploy.sh 0a249c17` → snapshot rebuilt bundle, pipx
    reinstall, server restart, smoke test passed.
11. Placeholder guard: `MATH_BODY_RE = /[^\s\p{P}\p{S}]/u` now gates both `$$`
    display forms, because the user's own sentence `($$ ... $$)` typeset as a
    centered ellipsis. Corpus delta vs `0a249c17` (5000 messages): 13 documents
    change, all dropping exactly two distinct bodies — `...` and `"):  #`. No
    equation lost.
12. Docker acceptance re-run at `62539483`: PASS, artifacts
    `/tmp/codoxear-math-render-results.cj8l7vsc`; the fixture now carries the
    delimiters-as-prose sentence and asserts it stays literal (visible `$$`
    count 4: fence 2 + mention 2) while both equations still typeset.
13. Full suite at `62539483`: 3065 passed, the same 2 pre-existing failures
    (`test_hint_mode_coverage` draftUndoBtn, `test_pi_prompt_receipt`).
14. Deployed `62539483` (snapshot rebuild + pipx + server restart + smoke test).
