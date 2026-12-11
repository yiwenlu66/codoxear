# Codoxear

<p align="center">
  <img src="codoxear/static/codoxear-icon.png" alt="Codoxear icon" width="140" />
</p>

Unofficial mobile handoff for local CLI agent sessions.

Codoxear runs a small web server on your computer and exposes a phone-friendly UI for continuing the same live CLI agent session from mobile. Your environment stays local (filesystem, tools, credentials). The phone is a view/controller.

Currently supported agent backends:

- Codex
- Pi (default backend)
- Claude Code (`cc` backend; launches the `claude` CLI)
- OAR (experimental headless backend for Antigravity, Grok, Kimi, OpenCode, and 10+ more via [@botiverse/oar](https://www.npmjs.com/package/@botiverse/oar))

Name: "codoxear" = "codex dogear" (dog-ear a page so you can pick up where you left off), meaning you can seamlessly continue the same work from different devices.

Not affiliated with OpenAI, the Pi Coding Agent project, or Anthropic. "Codex", "Pi", and "Claude" are referenced only for CLI compatibility.

Attachment upload API, interrupted-transfer recovery, storage migration and explicit downgrade instructions are documented in [Attachment uploads: consistency and recovery](docs/attachment-upload-robustness.md).

## Platform support

Supported:

- Linux (uses `/proc`, PTYs)
- macOS (uses `lsof`/`pgrep`, PTYs)

Not supported:

- Windows (no POSIX PTY/termios model; use WSL2 if you want a Linux environment)

## Quick start

Requires Python 3.10+.

Install the agent CLI you intend to use (`pi`, `codex`, or `claude`) separately. See [System dependencies](#system-dependencies) for feature-specific prerequisites and the optional doctor/provisioning helper.

Install Codoxear (installs `codoxear-server`, `codoxear-broker`, `codoxear-sessiond`, `codoxear-doctor`, and `codoxear-pi-extension`):

- `python3 -m pip install .`
- `codoxear-pi-extension install` — default-on setup step for Pi: makes plain terminal `pi` sessions visible too. To opt out, skip this step (or run `codoxear-pi-extension uninstall`). Existing Pi processes need `/reload` or a restart.

1. Create `.env`:

   - Copy `.env.example` to `.env`
   - Set `CODEX_WEB_PASSWORD`
   - Codoxear reads `.env` from your current working directory

2. Start the server:

   - `codoxear-server`
    - Default bind: `::` (IPv6, usually reachable on LAN)
    - Default port: `8743`

3. Add separate wrappers for terminal-owned brokered sessions (zsh/bash function, not an alias):

   Never wrap or replace `codex()` or `pi()` themselves. Web-owned sessions launch the underlying CLI directly, so wrapping the original command to call `codoxear-broker` can recurse back into the broker and create an unbounded session-spawn loop.

   Add to `~/.zshrc` or `~/.bashrc`:

   ```sh
   codox() {
     codoxear-broker -- "$@"
   }

   piox() {
     CODEX_WEB_AGENT_BACKEND=pi codoxear-broker -- "$@"
   }

   ccox() {
     CODEX_WEB_AGENT_BACKEND=cc codoxear-broker -- "$@"
   }
   ```

   Restart your shell or `source` your rc file.

4. Use `codox`, `piox`, and `ccox` for brokered sessions with the full Codoxear feature set. Leave plain `codex`, `pi`, and `claude` unwrapped. With the Pi extension installed, plain `pi` also appears in the sidebar's External section.

   For a headless helper process without a foreground terminal wrapper, use `codoxear-sessiond` with the same backend environment convention, for example:

   ```sh
   codoxear-sessiond --cwd /path/to/repo
   CODEX_WEB_AGENT_BACKEND=pi codoxear-sessiond --cwd /path/to/repo
   CODEX_WEB_AGENT_BACKEND=cc codoxear-sessiond --cwd /path/to/repo
   ```

   Arguments after `--` are passed to the selected backend; do not repeat the backend executable name. `codoxear-sessiond` uses the same backend adapter launch options as web-owned sessions for Codex/Pi/Claude Code, writes the same socket metadata shape, and exposes the same control state schema (`busy`, `queue_len`, `token`, `interrupted_idle`) for server readiness and token projection. It is headless by design, so it does not preserve a foreground terminal UI.

5. On your phone, open `http://<your-computer>:8743`, enter the password, and select the session.

6. (Optional) Enable Unattended mode for a session:

   - Click the Unattended icon in the top bar, toggle it on, tune cooldown minutes and injection count, and edit the optional extra request.
   - Unattended mode runs in the server process (not the browser tab), so it continues even if you close the web page.
   - Settings are per session; each injection decrements the remaining count and unattended mode turns itself off at zero. Enabled sessions show an `unattended` badge in the sidebar.

## OAR backend (experimental)

Codoxear can run headless agent sessions through [OAR](https://www.npmjs.com/package/@botiverse/oar), a provider-independent control plane for 13+ agent CLIs (Antigravity `agy`, Grok, Kimi, OpenCode, Qwen Code, Qoder, CodeBuddy, DeepSeek Harness, Cursor, DSH, and more). One backend covers all of them with no per-harness log parsers.

- OAR sessions are **headless web-owned sessions** — there is no TUI to attach to. Pi sessions keep the full terminal broker experience; terminal-owned Codex/Claude Code brokers are unaffected.
- Sends return a definitive accepted/rejected answer (OAR `ControlOutcome`); the undelivered-prompt recovery machinery used for PTY backends never arms for OAR sessions.
- Token usage: OAR reports cumulative totals where the runtime provides them (Antigravity reports context only); the token chip shows only what the runtime reports.
- Resume works for Codoxear-started sessions after a restart via the snapshot store. Sessions created in the runtime's own TUI are not enumerable through OAR and are not offered.
- Model and reasoning-effort choices apply at launch; mid-session changes a runtime refuses are hidden, not emulated.

Requirements: Node.js ≥ 24, a one-time `npm ci` in the installed package's `oar_bridge` directory (the deploy script runs it automatically), and the target runtime CLI installed and logged in (for Antigravity: `agy login`, a Google OAuth browser flow). `OAR_ANTIGRAVITY_BIN` points at the `agy` executable if it is not on `PATH`.

OAR's Antigravity adapter launches `agy acp` non-interactively with `--dangerously-skip-permissions`, so tool calls run unsupervised in the session workspace without interactive permission prompts.

Architecture: `codoxear.oar_host` (Python) owns the control socket, sidecar metadata, and a transcript JSONL under `<app_dir>/sessions/oar/`, spawning `codoxear/oar_bridge/oar-bridge.mjs` (Node) as a child. The bridge imports the OAR runtime entry (never the root package), opens the session, and streams events to the host over NDJSON stdin/stdout. The host projects events into the same normalized transcript rows every backend writes, so the web UI, search, export, snapshot, and tmux mirror work unchanged.

## System dependencies

The Python package does not install native programs. `codoxear-doctor` checks them;
installation is a separate, explicitly selected operation. The server and preview
routes never install packages.

| Dependency | Used for |
| --- | --- |
| Git | Required by `codoxear-sessiond` when initializing its root repository, by the deployment script, and by Git/diff features. Keep `git` on the launching process's PATH for those existing workflows. |
| LibreOffice (Writer, Calc, Impress) | Optional Word (`.doc/.docx`), Excel (`.xls/.xlsx`), and PowerPoint (`.ppt/.pptx`) PDF previews. Originals remain available for download. |
| Noto fonts | Recommended baseline and CJK coverage for readable document previews. Additional script-specific Noto families may be needed; substitute fonts do not guarantee identical Office layout or pagination. |
| FFmpeg **with libx264, AAC, and libmp3lame**, plus ffprobe | Optional browser-compatible local audio and video conversion, and merged voice HLS. Browser-native audio/video still plays without conversion tools; missing tools/codecs produce an explicit preview error. |
| tmux | Optional “Create in tmux” sessions. Ordinary broker sessions do not require it. |

Check everything, or only a selected feature:

```sh
codoxear-doctor
codoxear-doctor --media --json
codoxear-doctor --office --probe-office  # temporary text-to-PDF conversion
```

Default checks run versions, a temporary Git repository initialization, and a
short real libx264 + AAC encode with no persistent media output. Font inspection
uses fontconfig when available, otherwise native font directories (including
`~/Library/Fonts` on macOS). An unavailable font inventory reports **unknown**,
not “no fonts installed.” The Office version check alone does not prove that all
conversion filters/modules work; `--probe-office` additionally checks a basic
text-to-PDF conversion with an isolated temporary profile. It does not certify
workbook/presentation fidelity.

Plan or explicitly install selected groups:

```sh
codoxear-doctor --dry-run --office --fonts
codoxear-doctor --install --office --fonts        # displays plan, asks [y/N]
codoxear-doctor --install --media --git --tmux --yes
# Equivalent without an installed entrypoint, from the source checkout:
python3 -m codoxear.dependency_doctor --dry-run --office --fonts --json
```

There is no implicit install-all. `--install`/`--dry-run` require at least one of
`--office --fonts --media --git --tmux`. Healthy selected groups are skipped;
non-ok groups are passed to the native manager (which resolves already-installed
packages). **Office is the exception:** explicit `--install --office` always
ensures all Writer/Calc/Impress packages (or the full Arch/Homebrew suite), even
when `soffice --version` or a basic text conversion succeeds. Neither of those
probes certifies Calc/Impress availability. Installation is rechecked and codec
failures remain failures.
The helper performs no whole-system upgrade, index refresh, repository addition,
or Homebrew bootstrap. It uses `sudo` for native Linux installs when non-root;
Homebrew runs as the current non-root user. Review the dry-run before installing.
Package-manager errors are surfaced; stale indexes or unavailable packages need
manual distribution-specific maintenance. Arch users must follow Arch's normal
full-upgrade policy first if their package database/system is stale; the helper
does not run `pacman -Sy` or create a partial-upgrade policy.

Native package plans (subject to availability in the configured repositories):

| Platform | Office | Noto baseline + CJK | Media |
| --- | --- | --- | --- |
| Debian/Ubuntu (`apt-get`) | `libreoffice-writer libreoffice-calc libreoffice-impress` | `fonts-noto-core fonts-noto-cjk` | `ffmpeg` |
| Fedora/RHEL family (`dnf`) | `libreoffice-writer libreoffice-calc libreoffice-impress` | `google-noto-sans-fonts google-noto-sans-cjk-vf-fonts` | `ffmpeg-free` (see below) |
| Arch (`pacman`) | `libreoffice-fresh` | `noto-fonts noto-fonts-cjk` | `ffmpeg` |
| openSUSE (`zypper`) | `libreoffice-writer libreoffice-calc libreoffice-impress` | `google-noto-sans-fonts google-noto-sans-cjk-fonts` | `ffmpeg` |
| macOS (Homebrew) | cask `libreoffice` | casks `font-noto-sans font-noto-sans-cjk` | formula `ffmpeg` |

Git and tmux use the `git`/`tmux` package or formula in each row. Homebrew casks
and formulae are installed in separate commands. Fedora's native `ffmpeg-free`
can lack libx264; a successful package install therefore may still leave media
unavailable. Choose a full-codec FFmpeg source yourself if the probe fails. The
helper never silently adds RPM Fusion, Packman, or another repository; older
enterprise distributions may need manual package choices as well. Unsupported
platforms report manual guidance instead of attempting a guessed installer.

The doctor and Office/media/tmux runtime use the same executable resolver:
current PATH first, then `~/.local/bin`, `~/bin`, standard native directories,
Homebrew `/opt/homebrew/bin` and `/usr/local/bin`, and Linux user Homebrew paths.
On macOS, `/Applications/LibreOffice.app/Contents/MacOS/soffice` is also supported.
This lets a narrow service PATH find native tools for Office/media/tmux and the
shared Git viewer operations. Existing deployment and sessiond Git initialization
still require `git` on their process PATH. Restart a running server after
installing new dependencies to clear cached availability/failure results. Run
the doctor as the service user for matching user font/tool locations.

Generated Office PDFs are cached independently of installed fonts and the
LibreOffice version. After adding fonts or upgrading LibreOffice, explicitly
clear those derivatives so missing-glyph/old-rendering PDFs regenerate on next
open:

```sh
codoxear-doctor --clear-office-cache
codoxear-doctor --clear-office-cache --json
```

This standalone operation deletes only renderer-owned, SHA-256-named cached PDF
files in `~/.local/share/codoxear/office_previews`, obtained from the same
`default_app_dir()` policy as the server. Run it as the service user. Original
documents and other files are untouched. A conversion already running may repopulate the cache;
clear when previews are idle, then reopen the document.

Exit status: **0** = selected checks healthy (or a supported dry-run plan),
**1** = selected features missing/failing/unverified, **2** = invalid arguments,
unsupported install, cancellation, or package-manager failure. `--json` keeps the
report on stdout; installation plans, prompts, and installer output go to stderr.

Package references: [Homebrew LibreOffice](https://formulae.brew.sh/cask/libreoffice),
[Noto Sans](https://formulae.brew.sh/cask/font-noto-sans),
[Noto Sans CJK](https://formulae.brew.sh/cask/font-noto-sans-cjk),
[Fedora CJK fonts](https://packages.fedoraproject.org/pkgs/google-noto-sans-cjk-vf-fonts/google-noto-sans-cjk-vf-fonts/),
[Arch CJK fonts](https://archlinux.org/packages/extra/any/noto-fonts-cjk/).

### Deployment-only tools

`scripts/deploy.sh` additionally needs `pipx`, `curl`, Node.js (JavaScript syntax
checking/build tooling), and a working user systemd service. These are deployment
prerequisites, not dependencies of the running Python server; the doctor does
not provision them. Backend agent CLIs and their provider authentication are also
outside this helper's scope.

## Deployment and operations

Deploy a reviewed commit as an immutable snapshot; do not point the service at this editable checkout:

```sh
scripts/deploy.sh HEAD
```

The deploy script resolves the commit, creates or updates a detached worktree at `~/.local/share/codoxear/deploy`, installs that snapshot with pipx, and rewrites only the service `WorkingDirectory` and `ExecStart` to use it. It preserves the service environment and runtime state, then restarts only `codoxear-server.service` and verifies `/` (200) plus unauthenticated `/api/sessions` (401).

A server restart does not lose conversations: they remain in backend logs. Do not kill `codoxear-broker` or an underlying agent CLI to deploy or restart the server. Roll back by deploying the previous commit with the same command.

## Source workspace and contributing

Choose **Use Codoxear source** in New Session (or **Help → Ask an agent about Codoxear**) to fill the directory field with an editable checkout. Backend/model choices stay unchanged; **Start** launches the session. If no checkout is available, **Set up source workspace** explicitly creates one — opening the dialog never clones.

Inside that workspace, ask the agent to report a bug or submit a fix. `codoxear-report-issue` checks duplicates and files evidence on the canonical upstream `yiwenlu66/codoxear`; `codoxear-contribute-fix` preserves existing work, scopes the change, verifies in Docker, and opens a PR via `gh`. Pi and Codex discover the skills from `.agents/skills/`; Claude Code follows `.claude/skills/` symlinks to the same bodies.

Workspace edits do not change the supported deployed service: it uses a committed snapshot installed by `scripts/deploy.sh`. A manually started development server can read an editable checkout; agent-run verification still belongs in Docker. See [docs/source-workspace.md](docs/source-workspace.md) for skill invocation, discovery paths, and deployment instructions.

## Tailscale HTTPS

If you want browser notifications or iOS Web Push, use HTTPS instead of plain `http://<host>:8743`.

The simplest setup is Tailscale Serve on port `8443`:

```sh
tailscale serve --bg --yes --https=8443 http://127.0.0.1:8743
```

Then open Codoxear at:

```text
https://<device>.<tailnet>.ts.net:8443/
```

Example:

```text
https://yiwen-workstation.tail0de6f7.ts.net:8443/
```

Notes:

- Browser notification APIs require a secure context (`https://...` or `http://localhost`).
- iOS Web Push requires an installed Home Screen web app on HTTPS; a normal Safari tab is not enough.
- Tailscale-issued HTTPS works for the `*.ts.net` name, not for a bare local hostname.

If you run Codoxear as a user systemd service, you can attach Tailscale Serve to the same lifecycle with:

```ini
[Service]
ExecStartPost=/usr/bin/tailscale serve --bg --yes --https=8443 http://127.0.0.1:8743
ExecStopPost=-/usr/bin/tailscale serve --bg --yes --https=8443 off
```

Then reload and restart:

```sh
systemctl --user daemon-reload
systemctl --user restart codoxear-server.service
tailscale serve status
```

## User stories

- Desktop Linux: start Codex, Pi, or Claude Code in your GUI terminal emulator, then continue the same live session on your phone or a laptop browser.
- Headless Linux: start Codex, Pi, or Claude Code inside `tmux`, then attach from your phone or a laptop browser. This avoids using a mobile terminal emulator for TUI interaction (for example Termius).
- Web-owned sessions: start a new Codex, Pi, or Claude Code session from the Codoxear UI, use it from mobile, and kill it from the UI when finished.
- Web-owned tmux sessions: start a new Codex, Pi, or Claude Code session from the Codoxear UI with `Create in tmux` enabled to run it inside tmux session `codoxear` for shell-side observability.

## Session ownership

Codoxear shows three kinds of brokered sessions, plus external Pi sessions:

- Terminal-owned: sessions started from your local terminal via `codox`, `piox`, or `ccox` (the broker wrappers). They are marked `T` in the UI.
- Web-owned: sessions started from the Codoxear UI ("New session"). They are marked `W` in the UI.
- Web-owned tmux: sessions started from the Codoxear UI with `Create in tmux` enabled. They are marked with the tmux split-pane icon in the UI and run under tmux session `codoxear`.

Delete sends a shutdown request to the underlying broker, so deleting a terminal-owned brokered session also stops the corresponding terminal session. External sessions offer Dismiss instead: it hides the row until the Codoxear server restarts, without stopping Pi.

If you start a web-owned session and later want to continue it in your terminal while keeping it registered with Codoxear, use the matching backend workflow: Codex sessions resume through `codox ...`, Pi sessions through `piox ...` or plain `pi --session <session-file>` if you want to continue the same Pi session file directly, and Claude Code sessions through `ccox --resume <session-id>`.

### External sessions

With the **Codoxear Pi extension installed**, a plain `pi` started in a terminal appears in **External**, at the bottom of the sidebar. In-process Pi SDK hosts such as **Raft** appear there too: each session has its own row and independently targeted send/interrupt, even when many sessions share one Node process. Raft agents never set a Pi session name, so their rows take the agent's name from the `# <name>` heading that opens `~/.raft/agents/<id>/MEMORY.md`; a Pi session name, once set (for example by renaming the row), takes precedence. Without the extension, those sessions are invisible to Codoxear. You can read their live transcript, send **real user messages** from the composer, steer an active turn, and interrupt it. Pi subagent children are excluded. SDK hosts that do not emit `session_start` become visible at their first turn. Disposing one SDK session removes only that row; a surviving host PID does not keep it listed.

Pi's `/new`, resume, fork and `/reload` preserve the row through an exact destination-session-file handoff, so a selected conversation follows its new transcript. A host that replaces a session without an explicit destination-file shutdown event (or a same-file reload event) gets a new row instead; unrelated sessions in the same process never share an identity.

```sh
codoxear-pi-extension install
codoxear-pi-extension status
codoxear-pi-extension uninstall  # opt out
```

The installer writes `~/.pi/agent/extensions/codoxear-bridge.ts` (or `$PI_CODING_AGENT_DIR/extensions/codoxear-bridge.ts`). This tiny loader imports the packaged bridge's global entry point by absolute path, so updates at that package location propagate without another copy. Status detects a missing target after a package/environment move and legacy loaders that need migration; rerun install to repair either. When upgrading from the first external-session release, rerun `codoxear-pi-extension install` once to select the global entry point, then reload/restart Pi or restart the SDK host. Existing Pi sessions need `/reload` or a restart. `codoxear-doctor` reports its status; `codoxear-doctor --install --pi-extension` installs just the loader. Native-group installs include it by default; pass `--no-pi-extension` to opt out. The service itself never installs extensions.

Keep `piox` or web launch for the full integration. The broker owns a PTY: it can pass `--approve` to suppress an otherwise invisible project-trust dialog, route native TUI commands and pickers such as `/model`, and observe terminal-level evidence that a prompt landed. Brokered sends have a write-ahead journal and draft recovery that fires only when non-delivery is proven (a swallowed prompt is otherwise marked, never retracted); brokered sessions can be restored after process death, launched in tmux windows mirrored to the sidebar, queued, and used in unattended mode. Those broker facilities do not apply to external sessions. Native `/new` and `/resume` still belong in the external session's real terminal; the browser's external slash menu omits TUI builtins and model/effort pickers, exposing registry commands, skills and templates while Pi is idle, with known interactive commands filtered out. Pi treats busy submissions as literal steering text rather than dispatching extension commands, so that menu is hidden during a run. External sends are text-only; there are no attachment, queue, snooze or unattended controls. External drafts and file history last for the server process, not across its restart.

## Frontend architecture

`codoxear/static/app.js` is a 34-line bootstrap: it authenticates, creates the application controller, and selects login or application rendering. Composition lives in `app_application.js` (dependency facade), `app_application_composition.js` (lifecycle assembly), and `app_wiring.js` (per-controller `select()` contracts — no option bags, no spreads). Mutable session-runtime state lives in `app_session_state.js` (7-field observable store: `selected`, `running`, `queueLen`, `subagentsRunning`, `turnOpen`, `sending`, `token`). Session-list and defaults state lives in `app_session_catalog.js` (derived `sessionIndex`, atomic `applySnapshot`/`patchSession`). `app_polling.js` owns poll scheduling and async-epoch cancellation. Widgets follow a one-module rule: element + render + subscription in one file. `app_topbar.js` owns the status chip, context chip, and interrupt button end-to-end. `app_notifications.js` owns notification runtime. `app_help.js` owns the help overlay. `app_shell.js` owns only the `topMeta`, `titleRow`, and `topActions` layout slots; `app.css` owns presentation. Domain modules (`app_chat_interaction.js`, `app_file_ops.js`, `app_session_lifecycle.js`, `app_session_refresh.js`) and peripheral controllers (`app_message_flow.js`, `app_composer.js`, `app_unattended.js`, plus transcript, queue, file-viewer, launch, search, and voice modules) own their stateful workflows. An architecture guard (`scripts/check_wiring.py`, 7 check types, monotonic allowlist ratchet) prevents wiring regression. On the backend, log-derived session projection commits through one ordered boundary (`LogDerivedSessionObservation` + `commit_log_observation`); poll and SSE share one live-delta projection; `SessionManager` uses a retained coordinator graph with focused dependency records.

## UI features

- **Live transcript via SSE.** When a session is selected and bound to a backend log, the browser opens a persistent `EventSource` connection (`/api/sessions/<id>/live`) so new messages stream in real time; polling is the automatic fallback.
- **Full-transcript search.** Press `/` to search the whole backend transcript. The browser queries the server, which searches the normalized log and returns cursored matches so selecting one can load its surrounding history.
- **Subagent activity (Pi).** Pi subagent events surface as inline commentary rows in the transcript. Active work also has a `▸N` sidebar marker and remains visible as a compact activity row when the parent session is otherwise idle.
- **Typing, thinking, and subagent indicators.** Busy rows show live tool activity and a reasoning-token count only when positive authoritative token data exists. During an open turn, resumable session snapshots can recover a missed increase but never lower live tool/thinking counts. Active subagents are a separate current-liveness gauge (`▸N`), so that number may fall as workers finish without changing the turn counters.
- **Live model and effort pickers.** Type `/model` or `/effort` in the composer and choose a completion. Pi model selection goes through its shared TUI command; Pi effort is supplied by the live bridge (`/thinking` remains an alias). Claude Code receives its native `/model` and `/effort` commands.
- **Slash-command completion.** Type `/` in the composer to browse and filter the browser-safe commands advertised for the selected backend.
- **Markdown rendering.** Assistant messages render with the `marked` library, preserve single line breaks, support clickable file-reference links (bare paths, `./relative` paths, and `file://` URLs to this machine, with `#L73-L82` / `:73` line anchors) and KaTeX math, and include per-code-block copy buttons. Rendered image dimensions are cached locally to prevent layout jumps on later renders.
- **Paper design language.** A square, high-contrast warm-charcoal/paper interface (`#2f2b26` ink, paper white, warm wash) with ink-on-paper primaries, square state dots, transparent backdrops without dimming, and no decorative shadows. Chrome controls stay visually compact while touch hit areas reach 44px; composer and dialog controls grow to 44px on touch screens.
- **Rest mode.** An opt-in nightly window during which the browser cannot use Codoxear while every broker, agent, queue and unattended session keeps running. See [Rest mode](#rest-mode).

## Rest mode

Codoxear can remove *your* access for a configured nightly window without touching your agents. It exists because this is a turn-based tool built for exactly the hours you should be asleep: the compulsion is the check-in loop (send → wait → check the sidebar → send), not minutes on screen.

The schedule is **environment-only, by design**. A boundary you can edit from the app is not a boundary, so there is no UI to change it, shorten it or disable it. It is **off until you configure it** — an unattended update never starts locking you out.

```sh
# ~/.env, then restart the server
CODOXEAR_REST_WINDOW=00:00-07:00     # or `default` (= 00:00-07:00)
CODOXEAR_REST_WARN_MINUTES=30        # wind-down notice; 30 is the floor
CODOXEAR_REST_UNLOCK_DELAY_SECONDS=180
```

Times are server local time, and a window may wrap midnight (`23:30-06:45`). Unset or empty disables the feature; a malformed value stops the server at startup instead of silently disabling it. While unconfigured, the app shows a one-time notice and a read-only Rest mode row in Settings naming the variable to set.

**What you see.** 30 minutes before the window a quiet strip appears under the top bar; at 5 minutes it turns urgent (`send your last instruction`). At the boundary, any open page switches to a rest screen without a reload — no session list, no transcripts, no notifications, no voice, and open live streams end. At the end of the window the app reopens by itself. The next morning, one dismissible card above the session list summarizes what ran overnight and lists the previous night's unlocks, with no prompt sent to any agent.

**Emergency bypass.** Tap *Emergency unlock*, wait, then type why. The wait (default 3 minutes) is enforced by the server, so reloading, opening another device, or restarting the page does not reset it. A 3 a.m. impulse rarely survives three minutes; a production incident does. Unlocks are logged, and the app then offers *Back to rest* in one tap — leaving costs minutes, returning costs nothing.

**What it does not stop.** Anyone with shell access can stop the server, edit `~/.local/share/codoxear/rest_mode.json`, or move the system clock. Rest mode records those instead of pretending to prevent them: a server start inside a closed window and a backward clock jump appear in the next morning's summary. If you want a firmer wall, enforce it below this app (router schedule, DNS block, or the host's firewall) — Codoxear is one layer, not the only one.

## Keyboard shortcuts

- `f` — Vimium-style hint mode. Press `f`, then the letter shown over an activatable control in the current viewport. Hidden, off-screen, disabled, and hit-test-covered controls never receive a hint. Stable labels include sessions `1`–`9`, `s` sidebar, `t` edit conversation title, `b` files, `d` details, `u` unattended, `z` interrupt, `/` search, `p`/`n` previous/next message, `o` older messages, `g` latest, `a` attach, `q` queued messages, `e` send, `i` message box, and `c` new session; visible clickable file references receive dynamic labels. Press `Esc` or `Backspace` to cancel.
- `i` — focus the message composer.
- `j` / `k` — scroll down / up.
- `d` / `u` — scroll half a page down / up.
- `G` — jump to the bottom of the conversation.
- `D` — delete the current session (with confirmation).
- `/` — search the full conversation.
- Type `/` in the composer — browse and filter slash-command completions for the selected backend.
- On a Pi session, type `/model` to open Pi's model selector, or `/effort` to switch the reasoning level through the live bridge; `/thinking` is an alias. Existing sessions need `/reload` or a restart before the bridge can advertise effort support.
- On a Claude Code session, type `/model` or `/effort` to open Codoxear's picker, which sends Claude Code's corresponding native command.
- In an open dialog, press a visible button's first distinctive letter to activate it. When buttons share their first letter, use a later distinctive letter (for example Confirm→`o`, Cancel→`a`). `Esc` closes the dialog.

Most shortcuts are ignored while the message composer is focused; press `Esc` to leave it.

## Known limitations

### Codex confirmation prompts still need a terminal

Codoxear cannot drive Codex confirmation prompts in `default` mode or `plan` mode from the browser UI.

For full remote interaction, run Codex in YOLO mode so confirmations do not block on interactive terminal prompts.

### Codex `/new` may show as pending until first prompt

Codex does not always materialize (open) the new `rollout-*.jsonl` file immediately after `/new`. Codoxear tracks the active rollout by scanning the Codex process tree for open rollout-log file descriptors, so the UI may show the session as pending until the first prompt is sent and the rollout file is created/opened.

## Security model

This project intentionally keeps security out of scope. It provides password gating only and does not provide TLS.

Login state persists until the user logs out, the browser deletes the cookie, or the server HMAC secret is rotated.

Assume anyone who can reach the port can:

- observe traffic (including the password)
- modify traffic

Use your own secure channel (VPN, SSH port-forward, reverse proxy with TLS) if you need network security.

## Configuration

Set these in `.env` (or in the process environment):

- `CODEX_WEB_PASSWORD` (required)
- `CODEX_WEB_HOST` (default `::`)
- `CODEX_WEB_PORT` (default `8743`)
- `CODEX_WEB_URL_PREFIX` (default empty). Example: `/codoxear` serves the UI at `/codoxear/` and the API under `/codoxear/api/*`.
- `CODEX_WEB_DEFAULT_AGENT_BACKEND` (default `pi`) - default backend tab for new web-owned sessions
- `CODEX_HOME` (default `~/.codex`)
- `CODEX_BIN` (default `codex`)
- `PI_HOME` (default `~/.pi`)
- `PI_BIN` (default `pi`)
- `CLAUDE_CONFIG_DIR` (default `~/.claude`)
- `CLAUDE_BIN` (default `claude`)
- `CODEX_WEB_COOKIE_NAME` (default `codoxear_auth`; use a distinct valid cookie-token name when multiple Codoxear services share one hostname)
- `CODEX_WEB_COOKIE_SECURE` (default `0`; set to `1` behind HTTPS)
- Versioned static assets (`?v=...`) are served with a one-year immutable cache policy; HTML and unversioned assets revalidate on every use. Static asset responses are gzip-compressed when the client accepts it.
- `CODEX_WEB_TRANSCRIPT_EXPORT_MAX_BYTES` (default `52428800`; maximum backend log size eligible for full-conversation copy/export)
- `CODEX_WEB_UNATTENDED_SWEEP_SECONDS` (default `2.5`)
- `CODEX_WEB_QUEUE_SWEEP_SECONDS` (default `1.0`)
- `CODEX_WEB_QUEUE_SWEEP_MAX_DRAINS` (default `4`; maximum successful queued-prompt promotions per sweep)
- `CODEX_WEB_QUEUE_SWEEP_MAX_ATTEMPTS` (default `16`; maximum queued sessions attempted per sweep, clamped to at least `CODEX_WEB_QUEUE_SWEEP_MAX_DRAINS`)
- `CODEX_WEB_QUEUE_IDLE_GRACE_SECONDS` (default `10.0`)
- `CODEX_WEB_DISCOVER_MIN_INTERVAL_SECONDS` (default `1.0`)
- `CODEX_WEB_METRICS_WINDOW` (default `256`)
- `CODEX_WEB_FILE_READ_MAX_BYTES` (default `2097152`)
- `CODEX_WEB_FILE_HISTORY_MAX` (default `20`)
- `CODEX_WEB_GIT_DIFF_MAX_BYTES` (default `819200`)
- `CODEX_WEB_GIT_DIFF_TIMEOUT_SECONDS` (default `4.0`)
- `CODEX_WEB_GIT_CHANGED_FILES_MAX` (default `400`)
- `CODEX_WEB_FD_POLL_SECONDS` (default `1.0`) - how often the broker scans `/proc` to detect the active `rollout-*.jsonl`
- `CODOXEAR_UPDATE_COMMAND` (default empty) — shell command the server runs to apply a self-update (see [Self-update](#self-update) below)
- `CODOXEAR_REST_WINDOW` (default empty = disabled) — nightly rest window in server local time, `HH:MM-HH:MM`, may wrap midnight; `default` means `00:00-07:00` (see [Rest mode](#rest-mode))
- `CODOXEAR_REST_WARN_MINUTES` (default `30`, minimum `30`) — how long before the window the wind-down notice appears
- `CODOXEAR_REST_UNLOCK_DELAY_SECONDS` (default `180`) — server-enforced wait before an emergency unlock can be confirmed

Runtime state is stored under `~/.local/share/codoxear` (legacy `~/.local/share/codex-web` is no longer used).

### Validation sandbox

`scripts/codoxear-docker-sandbox` runs the server in an isolated Docker container with a throwaway `HOME` mounted from `CODOXEAR_DOCKER_ROOT` (default `/tmp/codoxear-docker-sandbox-<port>`), so `~/.local/share/codoxear`, sockets, and logs never reach the host live runtime. An `ensure_isolation` preflight refuses to start if `CODOXEAR_DOCKER_ROOT`/home or a host `CODEXEAR_APP_DIR` / `CODEX_WEB_APP_DIR` override would alias, sit inside, or contain the host live runtime (`~/.local/share/codoxear` or legacy `~/.local/share/codex-web`). The container never forwards either app-dir variable, so `APP_DIR` always resolves under the throwaway container `HOME`. Run `scripts/codoxear-docker-sandbox preflight` to verify isolation without starting Docker. Never run dev/certification verification directly against the host live runtime.

Backend-specific session logs live under the backend home:

- Codex: `~/.codex/sessions/rollout-*.jsonl`
- Pi: `~/.pi/agent/sessions/*.jsonl`
- Claude Code: `~/.claude/projects/**/*.jsonl` (main project logs; Codoxear ignores `subagents/` logs)

## Self-update

Codoxear can check for updates and apply them from the web UI.

**How it works:** The server compares its git HEAD against the remote branch. When updates are available, the Settings dialog shows the count and an "Update now" button. Clicking it spawns a detached process that runs your configured update command, then the server restarts at the new commit and the page reloads automatically.

**Setup:** Set `CODOXEAR_UPDATE_COMMAND` to a shell command that pulls, installs, and restarts the server. The command runs with the server's working directory as cwd and inherits its environment. Examples:

| Setup | Command |
|---|---|
| systemd + pipx + deploy script | `CODOXEAR_UPDATE_COMMAND=/path/to/codoxear/scripts/deploy.sh origin/main` |
| Docker (container restart policy) | `CODOXEAR_UPDATE_COMMAND="git pull && pip install -e . && kill 1"` |
| Bare terminal | `CODOXEAR_UPDATE_COMMAND="git pull && pip install -e . && pkill -f codoxear.server"` |

**Auto-update:** The Settings dialog has an "Update automatically" checkbox. When enabled and a command is configured, the server applies available updates automatically on the next page load — no manual click needed.

**When not configured:** The UI shows available update counts but no button. A setup guide directs the user to start an agent session in the installation directory and send "Set up Codoxear auto-updates".

**Failure recovery:** If an update fails, the previous version keeps running. The UI shows a diagnostic guide directing the user to an agent session with a prompt that points at `~/.local/share/codoxear/update.log`.

**Safety:** The update command is entirely yours — Codoxear only invokes it. Live agent sessions (brokers, backend CLIs) are not affected by a server restart. The command is responsible for validation, installation, and restart.

## License

MIT, see `LICENSE`.
