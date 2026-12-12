import * as CodoxearDisplay from "./app_display.js";
import * as CodoxearLaunch from "./app_launch.js";
import * as CodoxearPathCompletion from "./app_path_completion.js";




function requireFunction(value, name) {
    if (typeof value !== "function") throw new TypeError(`new session controller dependency missing: ${name}`);
    return value;
  }

  function requireInputNode(value, name) {
    if (!value || !("value" in value)) throw new TypeError(`new session controller dependency missing: ${name}`);
    return value;
  }

  function requireClassListNode(value, name) {
    if (!value || !value.classList || typeof value.classList.toggle !== "function" || typeof value.classList.remove !== "function") throw new TypeError(`new session controller dependency missing: ${name}`);
    return value;
  }

  function requireTextNode(value, name) {
    if (!value || !("textContent" in value)) throw new TypeError(`new session controller dependency missing: ${name}`);
    return value;
  }

  function requirePresentNode(value, name) {
    if (!value || typeof value !== "object") throw new TypeError(`new session controller dependency missing: ${name}`);
    return value;
  }

  // Provider/model + reasoning decision logic for the New Session dialog.
  // Selection state (backend/provider/reasoningEffort/literalModel/launchPresetProviderAbsent)
  // is owned by app.js and exposed to this controller through accessor + mutator
  // closures; DOM nodes the controller writes to are injected directly. Pure
  // launch helpers come from CodoxearLaunch.
  function createNewSessionController(options = {}) {
    if (!options || typeof options !== "object") throw new TypeError("new session controller dependency missing: options");

    const backend = requireFunction(options.backend, "backend");
    const provider = requireFunction(options.provider, "provider");
    const reasoningEffort = requireFunction(options.reasoningEffort, "reasoningEffort");
    const literalModelInputValue = requireFunction(options.literalModelInputValue, "literalModelInputValue");
    const launchPresetProviderAbsent = requireFunction(options.launchPresetProviderAbsent, "launchPresetProviderAbsent");
    const sessionCatalog = options.sessionCatalog;
    if (!sessionCatalog || typeof sessionCatalog.get !== "function") throw new TypeError("new session controller dependency missing: sessionCatalog");
    const defaultsSource = () => sessionCatalog.get("newSessionDefaults");
    const latestSessions = () => sessionCatalog.get("latestSessions");
    const tmuxAvailable = () => sessionCatalog.get("tmuxAvailable");
    const oarRuntime = typeof options.oarRuntime === "function" ? options.oarRuntime : () => "";
    const oarModelsState = typeof options.oarModelsState === "function" ? options.oarModelsState : () => null;
    const cwdSettled = typeof options.cwdSettled === "function" ? options.cwdSettled : () => {};

    const assignProvider = requireFunction(options.assignProvider, "assignProvider");
    const assignReasoningEffort = requireFunction(options.assignReasoningEffort, "assignReasoningEffort");
    const assignLiteralModelInputValue = requireFunction(options.assignLiteralModelInputValue, "assignLiteralModelInputValue");
    const assignLaunchPresetProviderAbsent = requireFunction(options.assignLaunchPresetProviderAbsent, "assignLaunchPresetProviderAbsent");

    const modelInput = requireInputNode(options.modelInput, "modelInput");
    const modelField = requireClassListNode(options.modelField, "modelField");
    const status = requireTextNode(options.status, "status");
    const reasoningBtn = requirePresentNode(options.reasoningBtn, "reasoningBtn");

    const setPickerButtonContent = requireFunction(options.setPickerButtonContent, "setPickerButtonContent");
    const renderReasoningMenu = requireFunction(options.renderReasoningMenu, "renderReasoningMenu");
    const renderModelMenu = requireFunction(options.renderModelMenu, "renderModelMenu");
    const setFast = requireFunction(options.setFast, "setFast");
    const setBackend = requireFunction(options.setBackend, "setBackend");
    const setTmuxChecked = requireFunction(options.setTmuxChecked, "setTmuxChecked");
    const applyDialogMenus = requireFunction(options.applyDialogMenus, "applyDialogMenus");
    const closeModelMenu = requireFunction(options.closeModelMenu, "closeModelMenu");

    // Cwd menu + recent-cwd suggestion dependencies.
    const cwdInput = requireInputNode(options.cwdInput, "cwdInput");
    const cwdMenu = requirePresentNode(options.cwdMenu, "cwdMenu");
    const cwdField = requireClassListNode(options.cwdField, "cwdField");
    const cwdHint = requirePresentNode(options.cwdHint, "cwdHint");
    const nameInput = requireInputNode(options.nameInput, "nameInput");
    const recentCwds = () => sessionCatalog.get("recentCwds");
    const cwdMenuFocus = requireFunction(options.cwdMenuFocus, "cwdMenuFocus");
    const cwdMenuOpen = requireFunction(options.cwdMenuOpen, "cwdMenuOpen");
    const cwdMenuFocusMoved = requireFunction(options.cwdMenuFocusMoved, "cwdMenuFocusMoved");
    const assignCwdMenuFocus = requireFunction(options.assignCwdMenuFocus, "assignCwdMenuFocus");
    const closeCwdMenu = requireFunction(options.closeCwdMenu, "closeCwdMenu");
    // The committed path cleared by opening the list, or null. Owned by the
    // dialog; injected so the menu can switch to the history-only browse view.
    const cwdBrowseAnchor = requireFunction(options.cwdBrowseAnchor, "cwdBrowseAnchor");
    const el = requireFunction(options.el, "el");

    // Resume-conversation menu dependencies.
    const resumeMenu = requirePresentNode(options.resumeMenu, "resumeMenu");
    const resumeBtn = requirePresentNode(options.resumeBtn, "resumeBtn");
    const closeResumeMenu = requireFunction(options.closeResumeMenu, "closeResumeMenu");
    const fetchResumeCandidates = requireFunction(options.fetchResumeCandidates, "fetchResumeCandidates");

    // Worktree / tmux UI dependencies.
    const tmuxToggle = requirePresentNode(options.tmuxToggle, "tmuxToggle");
    const tmuxField = requirePresentNode(options.tmuxField, "tmuxField");
    const worktreeToggle = requirePresentNode(options.worktreeToggle, "worktreeToggle");
    const worktreeInput = requireInputNode(options.worktreeInput, "worktreeInput");
    const worktreeField = requirePresentNode(options.worktreeField, "worktreeField");
    const startBtn = requirePresentNode(options.startBtn, "startBtn");

    // Controller-owned state for cwd validation, resume selection, and the
    // debounced resume-candidate load. App.js reads these only through the
    // exposed accessors / methods.
    let cwdError = "";
    let cwdInfo = { exists: false, will_create: false, git_repo: false, git_root: "", git_branch: "" };
    let resumeSelection = null;
    let resumeCandidates = [];
    let resumeLoadSeq = 0;
    let resumeLoadTimer = null;
    let cwdSuggestInput = null;
    let cwdSuggestLoadSeq = 0;
    let cwdSuggestTimer = null;
    // An arrow pressed before the listing produced any row is an intent, not a
    // no-op: the first row is selected as soon as rows exist, so the gesture ends
    // the same way whether or not the listing had arrived yet.
    let cwdArrowPending = false;
    // The filesystem listing for one requested value:
    // `{query, names: [{name, path, isDir}], truncated}`, or null while a request is
    // in flight. One object feeds both the menu rows and Tab's cached answer, so
    // there is no second copy that can disagree.
    let filesystemCwdListing = null;

    const MODEL_PROVIDER_SEPARATOR = " · ";

    function abbreviatedNewSessionProvider(providerChoice) {
      // Do not abbreviate: a lossy provider abbreviation is non-injective
      // (dexgem-messages and dexgem-responses both became "de…es"), which made
      // the display ambiguous and the parse resolve to the wrong provider.
      return String(providerChoice || "").trim();
    }

    function formatNewSessionProviderModelDisplay(model, providerChoice = "") {
      const cleanModel = String(model || "").trim() || "default";
      const cleanProvider = String(providerChoice || "").trim();
      return cleanProvider ? `${cleanModel}${MODEL_PROVIDER_SEPARATOR}${cleanProvider}` : cleanModel;
    }

    function displayedNewSessionProviderModel(value, { choices, allowCustomProvider }) {
      const raw = String(value || "").trim();
      const separator = raw.lastIndexOf(MODEL_PROVIDER_SEPARATOR);
      if (separator < 1) return null;
      const model = raw.slice(0, separator).trim();
      const providerDisplay = raw.slice(separator + MODEL_PROVIDER_SEPARATOR.length).trim();
      const candidates = choices.concat(provider()).filter((candidate, index, values) => candidate && values.indexOf(candidate) === index);
      const providerChoice = candidates.find((candidate) => candidate === providerDisplay || abbreviatedNewSessionProvider(candidate) === providerDisplay) || "";
      if (!model || !providerChoice || (!choices.includes(providerChoice) && !allowCustomProvider)) return null;
      return { model, providerChoice };
    }

    function newSessionProviderChoices() {
      return CodoxearLaunch.providerChoicesForBackend(backend(), defaultsSource());
    }

    function newSessionHasProviderChoices() {
      return newSessionProviderChoices().length > 0;
    }

    function defaultNewSessionProviderChoice() {
      const choices = newSessionProviderChoices();
      if (!choices.length) return "";
      const defaults = CodoxearLaunch.defaultsForAgentBackend(backend(), defaultsSource());
      const configured = typeof defaults.provider_choice === "string" ? defaults.provider_choice.trim() : "";
      const remembered = CodoxearLaunch.loadRememberedProviderChoice(backend(), defaultsSource());
      if (remembered && choices.includes(remembered)) return remembered;
      if (configured && choices.includes(configured)) return configured;
      const currentProvider = provider();
      if (currentProvider && choices.includes(currentProvider)) return currentProvider;
      return choices[0] || "";
    }

    function newSessionProviderModelDisplay(model, providerChoice = "") {
      return formatNewSessionProviderModelDisplay(model, abbreviatedNewSessionProvider(providerChoice));
    }

    function newSessionAllowsCustomProvider() {
      return backend() === "pi";
    }

    function parseNewSessionProviderModelInput(value = modelInput.value) {
      const raw = String(value || "").trim();
      if (backend() === "oar") return { providerChoice: "", model: raw, providerError: "", providerAbsent: false };
      const choices = newSessionProviderChoices();
      const allowCustomProvider = newSessionAllowsCustomProvider();
      const hasProviders = choices.length > 0 || allowCustomProvider;
      const defaults = CodoxearLaunch.defaultsForAgentBackend(backend(), defaultsSource());
      const fallbackModel = typeof defaults.model === "string" && defaults.model.trim() ? defaults.model.trim() : "default";
      let providerChoice = hasProviders ? defaultNewSessionProviderChoice() : "";
      let model = raw || fallbackModel;
      let providerError = "";
      const providerAbsent = Boolean(launchPresetProviderAbsent() && raw && raw === literalModelInputValue());
      if (providerAbsent) providerChoice = "";
      const display = displayedNewSessionProviderModel(raw, { choices, allowCustomProvider });
      if (display) {
        providerChoice = display.providerChoice;
        model = display.model;
      } else if (hasProviders && raw.includes("/") && raw !== literalModelInputValue()) {
        const slash = raw.indexOf("/");
        const typedProvider = raw.slice(0, slash).trim();
        const typedModel = raw.slice(slash + 1).trim();
        if (typedProvider && (choices.includes(typedProvider) || allowCustomProvider)) {
          providerChoice = typedProvider;
        } else if (typedProvider) {
          providerError = `Provider must be one of ${choices.join(", ")}.`;
        }
        model = typedModel || fallbackModel;
      }
      return { providerChoice, model: model || "default", providerError, providerAbsent };
    }

    function rememberedNewSessionProviderModelChoice() {
      if (backend() === "oar") {
        const model = CodoxearLaunch.loadRememberedOarModel(oarRuntime());
        return model ? { providerChoice: "", model, providerError: "", providerAbsent: false } : null;
      }
      const remembered = CodoxearLaunch.loadRememberedProviderModelChoice(backend(), defaultsSource());
      if (!remembered) return null;
      const absent = CodoxearLaunch.rememberedProviderModelAbsentChoice(remembered);
      if (absent) return absent;
      const parsed = parseNewSessionProviderModelInput(remembered);
      if (parsed.providerError) return null;
      const choices = newSessionProviderChoices();
      if (choices.length && parsed.providerChoice && !choices.includes(parsed.providerChoice) && !newSessionAllowsCustomProvider()) return null;
      return parsed;
    }

    function newSessionDefaultsWarningText() {
      const defaults = defaultsSource();
      const warnings = defaults && typeof defaults === "object" && defaults.warnings && typeof defaults.warnings === "object" ? defaults.warnings : null;
      if (!warnings) return "";
      const names = Object.keys(warnings).map((name) => CodoxearLaunch.agentBackendDisplayName(name, defaultsSource())).filter(Boolean);
      if (!names.length) return "";
      return `Launch defaults degraded for ${names.join(", ")}; using safe defaults.`;
    }

    function clearNewSessionProviderModelError() {
      modelField.classList.remove("error");
      if (String(status.textContent || "").startsWith("Provider must be one of ")) {
        status.textContent = newSessionDefaultsWarningText();
      }
    }

    function syncNewSessionProviderFromModelInput() {
      const parsed = parseNewSessionProviderModelInput();
      modelField.classList.toggle("error", Boolean(parsed.providerError));
      if (!parsed.providerError) clearNewSessionProviderModelError();
      if (parsed.providerChoice && !parsed.providerError && parsed.providerChoice !== provider()) {
        setNewSessionProvider(parsed.providerChoice);
      }
      return parsed;
    }

    function currentNewSessionModelForCapabilities() {
      const parsed = parseNewSessionProviderModelInput();
      const model = parsed.model;
      return model && model.toLowerCase() !== "default" ? model : null;
    }

    function currentReasoningChoices() {
      if (backend() === "oar") {
        const snapshot = oarModelsState() || {};
        const models = Array.isArray(snapshot.models) ? snapshot.models : [];
        const selectedId = String(modelInput.value || "").trim();
        const selected = models.find((item) => item && item.id === selectedId);
        const selectedLevels = selected && Array.isArray(selected.effort_levels) ? selected.effort_levels : [];
        const inheritedLevels = Array.isArray(snapshot.effortLevels) ? snapshot.effortLevels : [];
        const levels = selectedLevels.length ? selectedLevels : inheritedLevels.length ? inheritedLevels : ["low", "medium", "high", "xhigh"];
        const choices = [""];
        for (const value of levels) {
          const effort = String(value || "").trim().toLowerCase();
          if (effort && !choices.includes(effort)) choices.push(effort);
        }
        return choices;
      }
      const parsed = parseNewSessionProviderModelInput();
      return CodoxearLaunch.reasoningChoicesForBackend(backend(), defaultsSource(), {
        provider: parsed.providerAbsent ? "" : parsed.providerChoice || provider(),
        model: currentNewSessionModelForCapabilities(),
      });
    }

    function newSessionModelOption(model, { providerChoice = "", recent = false, configured = false, providerAbsent = false } = {}) {
      const cleanModel = String(model || "").trim() || "default";
      const cleanProvider = providerAbsent ? "" : String(providerChoice || "").trim();
      const displayText = newSessionProviderModelDisplay(cleanModel, cleanProvider);
      return {
        model: cleanModel,
        providerChoice: cleanProvider,
        providerAbsent: !!providerAbsent,
        recent: !!recent,
        configured: !!configured,
        displayText,
        searchText: cleanProvider ? `${cleanProvider}/${cleanModel} ${cleanModel}` : cleanModel,
      };
    }

    function addNewSessionModelOption(out, seen, model, opts = {}) {
      const cleanModel = String(model || "").trim();
      if (!cleanModel) return;
      const cleanProvider = String(opts.providerChoice || "").trim();
      const key = `${cleanProvider}|${cleanModel}`;
      if (seen.has(key)) return;
      seen.add(key);
      out.push(newSessionModelOption(cleanModel, opts));
    }

    function sessionModelOptions() {
      const seen = new Set();
      const out = [];
      const currentBackend = backend();
      const defaults = CodoxearLaunch.defaultsForAgentBackend(currentBackend, defaultsSource());
      const providerChoices = newSessionProviderChoices();
      const configuredDefault = typeof defaults.model === "string" ? defaults.model.trim() : "";
      const activeProvider = providerChoices.length ? defaultNewSessionProviderChoice() : "";
      const rawProviderModelMap = defaults.provider_models && typeof defaults.provider_models === "object" ? defaults.provider_models : null;
      const providerModelMap = rawProviderModelMap && Object.values(rawProviderModelMap).some((models) => Array.isArray(models) && models.length)
        ? rawProviderModelMap
        : null;
      const configuredModels = Array.isArray(defaults.models) ? defaults.models : [];
      const configuredDefaultBelongsToProvider = !providerModelMap
        || !activeProvider
        || (Array.isArray(providerModelMap[activeProvider]) && providerModelMap[activeProvider].includes(configuredDefault));
      const isConfiguredProviderModel = (providerChoice, model) => {
        if (providerChoices.length && !providerChoices.includes(providerChoice)) return false;
        if (providerModelMap) return Array.isArray(providerModelMap[providerChoice]) && providerModelMap[providerChoice].includes(model);
        return model === configuredDefault || configuredModels.includes(model);
      };
      if (configuredDefault && configuredDefaultBelongsToProvider) addNewSessionModelOption(out, seen, configuredDefault, { providerChoice: activeProvider, configured: true });
      for (const item of latestSessions()) {
        if (CodoxearLaunch.sessionAgentBackend(item, defaultsSource()) !== currentBackend) continue;
        const model = typeof item.model === "string" ? item.model.trim() : "";
        if (!model) continue;
        const prov = CodoxearLaunch.sessionProviderChoice(item, defaultsSource());
        const providerChoice = providerChoices.includes(prov) ? prov : "";
        if (!isConfiguredProviderModel(providerChoice, model)) continue;
        addNewSessionModelOption(out, seen, model, { providerChoice, recent: true });
      }
      if (providerChoices.length) {
        if (providerModelMap) {
          // Pi: each model belongs to a specific provider — no cross-product.
          for (const providerChoice of providerChoices) {
            const models = providerModelMap[providerChoice];
            if (Array.isArray(models)) {
              for (const value of models) addNewSessionModelOption(out, seen, value, { providerChoice, configured: true });
            }
          }
        } else {
          for (const providerChoice of providerChoices) {
            for (const value of configuredModels) addNewSessionModelOption(out, seen, value, { providerChoice, configured: true });
          }
        }
      } else {
        for (const value of configuredModels) addNewSessionModelOption(out, seen, value, { configured: true });
      }
      if (!out.length) addNewSessionModelOption(out, seen, "default", { providerChoice: activeProvider, configured: true });
      return out;
    }

    // Unfiltered browsing is a directory, not a ranked result list: every
    // configured pair is shown (no 12-item cap), recents first and then one
    // group per provider, so a long list does not have to repeat the provider
    // hint on every row. Selection identity is unchanged — a group label is
    // presentation, and selectNewSessionModel still takes one of these items.
    function browseModelOptions() {
      const groups = new Map();
      for (const item of sessionModelOptions()) {
        // Provider choices are strings; null is the recents bucket, so a
        // provider literally named "Recent" cannot collide with it.
        const key = item.recent ? null : item.providerChoice;
        const bucket = groups.get(key);
        if (bucket) bucket.push(item);
        else groups.set(key, [item]);
      }
      const ordered = [];
      for (const [key, items] of groups) {
        const groupLabel = key === null ? "Recent" : key || "No provider";
        for (const item of items) ordered.push({ ...item, groupLabel });
      }
      const recent = ordered.filter((item) => item.recent);
      return recent.length ? [...recent, ...ordered.filter((item) => !item.recent)] : ordered;
    }

    function filteredNewSessionModelOptions() {
      const rawQuery = String(modelInput.value || "").trim();
      const display = displayedNewSessionProviderModel(rawQuery, {
        choices: newSessionProviderChoices(),
        allowCustomProvider: newSessionAllowsCustomProvider(),
      });
      const query = display ? `${display.providerChoice}/${display.model}`.toLowerCase() : rawQuery.toLowerCase();
      if (!query) return browseModelOptions();
      const options = sessionModelOptions();
      const exact = options.filter((item) => String(item.model || "").toLowerCase() === query || String(item.searchText || "").toLowerCase() === query);
      const prefix = options.filter((item) => !exact.includes(item) && String(item.searchText || item.model || "").toLowerCase().startsWith(query));
      const contains = options.filter((item) => !exact.includes(item) && !prefix.includes(item) && CodoxearLaunch.modelOptionMatches(item, query));
      return exact.concat(prefix, contains).slice(0, 12);
    }

    function setNewSessionReasoningEffort(value) {
      const choices = currentReasoningChoices();
      const next = String(value || "").trim().toLowerCase();
      const fallback = String(CodoxearLaunch.defaultsForAgentBackend(backend(), defaultsSource()).reasoning_effort || "").trim().toLowerCase();
      const resolved = choices.includes(next) ? next : choices.includes(fallback) ? fallback : choices[0] || (backend() === "oar" ? "" : "high");
      assignReasoningEffort(resolved);
      setPickerButtonContent(reasoningBtn, backend() === "oar" && !resolved ? "Runtime default" : resolved);
    }

    function setNewSessionProvider(value) {
      const currentBackend = backend();
      const options = CodoxearLaunch.providerChoicesForBackend(currentBackend, defaultsSource());
      const fallback = String(CodoxearLaunch.defaultsForAgentBackend(currentBackend, defaultsSource()).provider_choice || "").trim();
      const next = String(value || "").trim();
      const resolved = options.includes(next) || (next && newSessionAllowsCustomProvider()) ? next : (fallback && options.includes(fallback) ? fallback : options[0] || "");
      assignProvider(resolved);
      CodoxearLaunch.rememberProviderChoice(currentBackend, resolved, defaultsSource());
      setNewSessionReasoningEffort(reasoningEffort());
      renderReasoningMenu();
    }

    function selectNewSessionModel(option) {
      assignLiteralModelInputValue("");
      assignLaunchPresetProviderAbsent(false);
      const item = option && typeof option === "object" ? option : newSessionModelOption(option || "default");
      const isOar = backend() === "oar";
      const selectedModel = isOar ? String(item.id ?? item.model ?? "").trim() : item.model || "default";
      const selectedProvider = item.providerAbsent ? "" : item.providerChoice || provider();
      if (item.providerChoice && !item.providerAbsent && newSessionProviderChoices().includes(item.providerChoice)) {
        setNewSessionProvider(item.providerChoice);
      }
      modelInput.value = isOar ? selectedModel : newSessionProviderModelDisplay(selectedModel, selectedProvider);
      if (item.providerAbsent) {
        assignLiteralModelInputValue(modelInput.value);
        assignLaunchPresetProviderAbsent(true);
      }
      if (isOar) CodoxearLaunch.rememberOarModel(oarRuntime(), selectedModel);
      else CodoxearLaunch.rememberProviderModelChoice(backend(), selectedProvider, selectedModel, { providerAbsent: Boolean(item.providerAbsent), defaultsSource: defaultsSource() });
      modelField.classList.remove("error");
      closeModelMenu();
      setNewSessionReasoningEffort(reasoningEffort());
      renderReasoningMenu();
      applyDialogMenus();
      modelInput.focus();
      const end = modelInput.value.length;
      try {
        modelInput.setSelectionRange(end, end);
      } catch (_) {}
    }

    function launchPresetProviderChoice(s) {
      if (!s || typeof s !== "object") return "";
      return CodoxearLaunch.sessionProviderChoice(s, defaultsSource());
    }

    function applyNewSessionLaunchPreset(sessionInfo) {
      const s = sessionInfo && typeof sessionInfo === "object" ? sessionInfo : null;
      if (!s) return false;
      const backendValue = CodoxearLaunch.sessionAgentBackend(s, defaultsSource());
      if (backendValue !== backend()) setBackend(backendValue, { resetSelections: true });
      const prov = launchPresetProviderChoice(s);
      const providerChoices = newSessionProviderChoices();
      const acceptsProvider = Boolean(prov && (providerChoices.includes(prov) || newSessionAllowsCustomProvider()));
      if (acceptsProvider) setNewSessionProvider(prov);
      const model = typeof s.model === "string" && s.model.trim() ? s.model.trim() : "";
      const providerAbsent = backendValue === "pi" && !prov;
      assignLiteralModelInputValue("");
      assignLaunchPresetProviderAbsent(false);
      if (backendValue === "oar") modelInput.value = model;
      else if (model || providerAbsent || acceptsProvider) {
        modelInput.value = newSessionProviderModelDisplay(model || "default", acceptsProvider ? prov : "");
        if (!acceptsProvider) {
          assignLiteralModelInputValue(modelInput.value);
          assignLaunchPresetProviderAbsent(providerAbsent);
        }
      }
      clearNewSessionProviderModelError();
      const reasoning = typeof s.reasoning_effort === "string" ? s.reasoning_effort.trim().toLowerCase() : "";
      if (reasoning) setNewSessionReasoningEffort(reasoning);
      const defaults = CodoxearLaunch.defaultsForAgentBackend(backend(), defaultsSource());
      if (defaults && defaults.supports_fast) setFast(String(s.service_tier || "").trim().toLowerCase() === "fast");
      if (tmuxAvailable()) setTmuxChecked(Boolean(s.transport === "tmux" || s.tmux_session || s.tmux_window));
      renderReasoningMenu();
      renderModelMenu();
      return true;
    }

    // ---- Cwd input + recent-cwd suggestion menu ----

    function renderRecentCwdOptions() {
      const out = [];
      const seen = new Set();
      for (const raw of recentCwds()) {
        const cwd = typeof raw === "string" ? raw.trim() : "";
        if (!cwd || seen.has(cwd)) continue;
        seen.add(cwd);
        out.push(cwd);
      }
      return out;
    }

    function filteredRecentCwdOptions() {
      return recentCwdRowsFor(String(cwdInput.value || "").trim());
    }

    function recentCwdRowsFor(raw) {
      const items = renderRecentCwdOptions();
      const query = String(raw || "").trim();
      if (!query) {
        // Opening the picker on a committed path browses the whole history;
        // the plain empty field keeps its bounded list, because filesystem
        // entries are listed alongside it there.
        const listed = cwdBrowseAnchor() ? items : items.slice(0, 10);
        return listed.map((cwd, idx) => ({ cwd, idx, score: 1000 - idx }));
      }
      return items
        .map((cwd, idx) => ({ cwd, idx, score: CodoxearDisplay.fuzzyRecentCwdScore(cwd, query) }))
        .filter((item) => item.score >= 0)
        .sort((a, b) => b.score - a.score || a.idx - b.idx || a.cwd.localeCompare(b.cwd))
        .slice(0, 10);
    }

    function syncNewSessionNamePlaceholder() {
      const fallback = CodoxearDisplay.baseName(String(cwdInput.value || "").trim());
      nameInput.placeholder = fallback || "session-name";
    }

    function syncNewSessionCwdHint() {
      const errorText = String(cwdError || "").trim();
      const hintText = !errorText && cwdInfo && cwdInfo.will_create ? "Directory will be created when you start the session." : "";
      const text = errorText || hintText;
      cwdField.classList.toggle("error", !!errorText);
      cwdHint.classList.toggle("danger", !!errorText);
      cwdHint.textContent = text;
    }

    function setNewSessionCwdError(message) {
      cwdError = String(message || "").trim();
      syncNewSessionCwdHint();
    }

    function clearNewSessionCwdInfo() {
      cwdInfo = { exists: false, will_create: false, git_repo: false, git_root: "", git_branch: "" };
      syncNewSessionCwdHint();
    }

    function applyNewSessionCwdSuggestion(cwd) {
      cwdInput.value = String(cwd || "");
      setNewSessionCwdError("");
      syncNewSessionNamePlaceholder();
      closeCwdMenu();
      applyDialogMenus();
      scheduleNewSessionResumeLoad();
      cwdInput.focus();
      const end = cwdInput.value.length;
      try {
        cwdInput.setSelectionRange(end, end);
      } catch (_) {}
    }

    function cwdSuggestionQuery(raw) {
      const value = String(raw || "").trim();
      // `~` is a directory with no separator in it: list the home directory's
      // children instead of asking the root for names starting with "~".
      if (value === "~" || value === "~/") return { path: "~", prefix: "" };
      const slash = value.lastIndexOf("/");
      if (slash < 0) return { path: "/", prefix: value };
      if (slash === 0) return { path: "/", prefix: value.slice(1) };
      return { path: value.slice(0, slash) || "/", prefix: value.slice(slash + 1) };
    }

    async function loadFilesystemCwdOptions(raw, seq) {
      const query = cwdSuggestionQuery(raw);
      try {
        const response = await fetch(`/api/cwd-suggest?path=${encodeURIComponent(query.path)}&prefix=${encodeURIComponent(query.prefix)}`, {
          credentials: "same-origin",
        });
        if (!response.ok) throw new Error(`cwd suggestions failed: ${response.status}`);
        const result = await response.json();
        if (seq !== cwdSuggestLoadSeq) return;
        const directories = Array.isArray(result && result.directories)
          ? result.directories.filter((item) => item && typeof item.name === "string" && typeof item.path === "string")
          : [];
        filesystemCwdListing = {
          query: raw,
          ok: true,
          names: directories.map((item) => ({ name: String(item.name || ""), path: String(item.path || ""), isDir: true })),
          truncated: Boolean(result && result.truncated),
        };
        renderRecentCwdMenu();
        applyDialogMenus();
      } catch (_) {
        if (seq !== cwdSuggestLoadSeq) return;
        // A failed load is not an empty directory: marked so Tab asks again.
        filesystemCwdListing = { query: raw, ok: false, names: [], truncated: false };
        renderRecentCwdMenu();
        applyDialogMenus();
      }
    }

    // Run the pending listing load immediately instead of waiting out the
    // debounce: an arrow pressed before the list had rows must not be answered a
    // quarter of a second later than the same arrow pressed when it did.
    function setCwdArrowPending(value) {
      cwdArrowPending = Boolean(value);
      return cwdArrowPending;
    }

    function flushFilesystemCwdLoad() {
      const raw = String(cwdInput.value || "").trim();
      if (cwdSuggestTimer) clearTimeout(cwdSuggestTimer);
      cwdSuggestTimer = null;
      cwdSuggestInput = raw;
      filesystemCwdListing = null;
      const seq = ++cwdSuggestLoadSeq;
      void loadFilesystemCwdOptions(raw, seq);
    }

    function scheduleFilesystemCwdLoad() {
      const raw = String(cwdInput.value || "").trim();
      if (raw === cwdSuggestInput) return;
      cwdSuggestInput = raw;
      filesystemCwdListing = null;
      const seq = ++cwdSuggestLoadSeq;
      if (cwdSuggestTimer) clearTimeout(cwdSuggestTimer);
      cwdSuggestTimer = setTimeout(() => {
        cwdSuggestTimer = null;
        void loadFilesystemCwdOptions(raw, seq);
      }, 250);
    }

    function cwdMenuOptions(raw) {
      const recent = filteredRecentCwdOptions().map((item) => ({ cwd: item.cwd, source: "recent" }));
      // A picker-cleared field means "show me the directories I have used": an
      // empty path would otherwise add the filesystem root next to the recents.
      if (cwdBrowseAnchor()) return recent;
      const seen = new Set(recent.map((item) => item.cwd));
      const prefix = cwdSuggestionQuery(raw).prefix.toLocaleLowerCase();
      for (const item of (filesystemCwdListing ? filesystemCwdListing.names : [])) {
        const cwd = String(item.path || "").trim();
        const name = String(item.name || "").trim();
        if (!cwd || !name || seen.has(cwd) || (prefix && !name.toLocaleLowerCase().startsWith(prefix))) continue;
        seen.add(cwd);
        recent.push({ cwd, source: "filesystem" });
      }
      return recent;
    }

    // Tab for the cwd field. The decision lives in app_path_completion.js (one
    // table, shared with the file picker); this supplies the three inputs it
    // needs, each already scoped to the text being completed: the row the user
    // arrowed onto, the listing for this text, and — because the recents list is
    // computed synchronously from the catalog — a single-row answer that costs no
    // request at all. The listing is fetched here rather than borrowed from the
    // menu, so the outcome cannot depend on the menu's own debounce.
    async function resolveCwdTab(value) {
      const raw = String(value == null ? "" : value).trim();
      // `~` is a directory whose name contains no separator: the only thing left
      // to do is mark it as one, which lists the home directory's contents.
      if (raw === "~") return { apply: "~/" };
      const focus = cwdMenuFocus();
      const pickedRow = cwdMenuFocusMoved() && focus >= 0 ? cwdMenuOptions(raw)[focus] : null;
      return CodoxearPathCompletion.resolveTabCompletion({
        value: raw,
        defaultDir: "/",
        picked: pickedRow && typeof pickedRow.cwd === "string" ? { path: String(pickedRow.cwd) } : null,
        cachedListing: filesystemCwdListing,
        // The list is a selection surface: while it is open with rows, Tab takes
        // its top row (exactly what Enter would take) instead of leaving the
        // field. `cwdMenuOptions` is computed synchronously from this text, so the
        // row can never belong to an older value.
        firstRow: (text) => {
          if (!cwdMenuOpen()) return null;
          const row = cwdMenuOptions(text)[0];
          return row && typeof row.cwd === "string" ? { path: String(row.cwd) } : null;
        },
        fetchListing: async (text) => {
          try {
            const query = cwdSuggestionQuery(text);
            const response = await fetch(`/api/cwd-suggest?path=${encodeURIComponent(query.path)}&prefix=${encodeURIComponent(query.prefix)}`, {
              credentials: "same-origin",
            });
            if (!response.ok) return null;
            const result = await response.json();
            const directories = Array.isArray(result && result.directories)
              ? result.directories.filter((item) => item && typeof item.name === "string")
              : [];
            return {
              query: text,
              names: directories.map((item) => ({ name: String(item.name || ""), isDir: true })),
              truncated: Boolean(result && result.truncated),
            };
          } catch (_) {
            return null;
          }
        },
      });
    }

    function renderRecentCwdMenu() {
      cwdMenu.innerHTML = "";
      const raw = String(cwdInput.value || "").trim();
      const anchor = String(cwdBrowseAnchor() || "").trim();
      if (!anchor) scheduleFilesystemCwdLoad();
      const items = cwdMenuOptions(raw);
      let focus = cwdMenuFocus();
      if (cwdArrowPending && items.length) {
        cwdArrowPending = false;
        focus = 0;
        assignCwdMenuFocus(0);
      }
      if (focus < 0 && anchor) {
        const index = items.findIndex((item) => item.cwd === anchor);
        if (index >= 0) { focus = index; assignCwdMenuFocus(index); }
      }
      if (focus >= items.length) {
        focus = items.length ? items.length - 1 : -1;
        assignCwdMenuFocus(focus);
      }
      if (!items.length) {
        const emptyText = raw ? "No matching directories. Start still uses the typed path." : "No recent directories";
        cwdMenu.appendChild(el("div", { class: "pickerEmpty", text: emptyText }));
        cwdInput.removeAttribute("aria-activedescendant");
        return items;
      }
      for (const [idx, item] of items.entries()) {
        const cwd = item.cwd;
        const active = focus === idx || (focus < 0 && raw === cwd);
        const btn = el("button", {
          id: `newSessionCwdOption-${idx}`,
          class: "fileMenuItem" + (active ? " active" : ""),
          type: "button",
          role: "option",
          "aria-selected": active ? "true" : "false",
          title: cwd,
        });
        // Clip only the label; keep the full path isolated in natural LTR order.
        btn.appendChild(el("span", { class: "fileMenuPath" }, [
          el("span", { class: "cwdPathClip" }, [el("bdi", { dir: "ltr", text: cwd })]),
        ]));
        if (item.source === "recent") btn.appendChild(el("span", { class: "cwdSuggestionSource", text: "Recent" }));
        btn.onmousedown = (e) => e.preventDefault();
        btn.onclick = () => applyNewSessionCwdSuggestion(cwd);
        cwdMenu.appendChild(btn);
      }
      if (focus >= 0) cwdInput.setAttribute("aria-activedescendant", `newSessionCwdOption-${focus}`);
      else cwdInput.removeAttribute("aria-activedescendant");
      return items;
    }

    // ---- Resume-conversation menu ----

    function newSessionResumeLabel(item) {
      if (!item || typeof item !== "object") return "Start fresh";
      const alias = typeof item.alias === "string" ? item.alias.trim() : "";
      const firstUser = typeof item.first_user_message === "string" ? item.first_user_message.trim() : "";
      const primary = alias || firstUser || CodoxearDisplay.shortSessionId(item.session_id);
      const ts = Number(item.updated_ts || 0);
      const age = ts > 0 ? CodoxearDisplay.fmtRelativeAge(Math.max(0, Date.now() / 1000 - ts)) : "";
      return `${age ? `${age} | ` : ""}${primary}`;
    }

    function setNewSessionResumeSelection(item) {
      resumeSelection = item && typeof item === "object" ? item : null;
      setPickerButtonContent(
        resumeBtn,
        resumeSelection ? newSessionResumeLabel(resumeSelection) : "Start fresh",
        "",
        !resumeSelection
      );
      syncNewSessionWorktreeUi();
    }

    function renderNewSessionResumeMenu() {
      resumeMenu.innerHTML = "";
      const freshBtn = el("button", {
        class: "fileMenuItem" + (!resumeSelection ? " active" : ""),
        type: "button",
        title: "Start a new conversation",
      });
      freshBtn.appendChild(el("span", { class: "fileMenuPath", text: "Start fresh" }));
      freshBtn.onclick = () => {
        setNewSessionResumeSelection(null);
        closeResumeMenu();
        applyDialogMenus();
      };
      resumeMenu.appendChild(freshBtn);
      if (!resumeCandidates.length) {
        resumeMenu.appendChild(el("div", { class: "pickerEmpty", text: "No matching sessions" }));
        return;
      }
      for (const item of resumeCandidates) {
        const btn = el("button", {
          class: "fileMenuItem" + (resumeSelection && resumeSelection.session_id === item.session_id ? " active" : ""),
          type: "button",
          title: newSessionResumeLabel(item),
        });
        btn.appendChild(el("span", { class: "fileMenuPath", text: newSessionResumeLabel(item) }));
        btn.onclick = () => {
          setNewSessionResumeSelection(item);
          closeResumeMenu();
          applyDialogMenus();
        };
        resumeMenu.appendChild(btn);
      }
    }

    async function loadNewSessionResumeCandidates(cwd) {
      const raw = String(cwd || "").trim();
      const seq = ++resumeLoadSeq;
      const backendValue = backend();
      if (!raw) {
        setNewSessionCwdError("");
        resumeCandidates = [];
        setNewSessionResumeSelection(null);
        clearNewSessionCwdInfo();
        renderNewSessionResumeMenu();
        syncNewSessionWorktreeUi();
        cwdSettled(raw);
        return;
      }
      try {
        const res = await fetchResumeCandidates(raw, backendValue);
        if (seq !== resumeLoadSeq) return;
        cwdInfo = {
          exists: !!(res && res.exists),
          will_create: !!(res && res.will_create),
          git_repo: !!(res && res.git_repo),
          git_root: res && typeof res.git_root === "string" ? res.git_root : "",
          git_branch: res && typeof res.git_branch === "string" ? res.git_branch : "",
        };
        setNewSessionCwdError("");
        const items = Array.isArray(res && res.sessions) ? res.sessions.filter((item) => item && typeof item === "object" && typeof item.session_id === "string") : [];
        resumeCandidates = items;
        const currentId = resumeSelection && typeof resumeSelection.session_id === "string" ? resumeSelection.session_id : "";
        const next = currentId ? items.find((item) => item.session_id === currentId) || null : null;
        setNewSessionResumeSelection(next);
        renderNewSessionResumeMenu();
        syncNewSessionWorktreeUi();
        cwdSettled(raw);
      } catch (e) {
        if (seq !== resumeLoadSeq) return;
        resumeCandidates = [];
        setNewSessionResumeSelection(null);
        clearNewSessionCwdInfo();
        if (e && e.obj && e.obj.field === "cwd") setNewSessionCwdError(e.message);
        renderNewSessionResumeMenu();
        syncNewSessionWorktreeUi();
        cwdSettled(raw);
      }
    }

    function scheduleNewSessionResumeLoad() {
      if (resumeLoadTimer) clearTimeout(resumeLoadTimer);
      const cwd = String(cwdInput.value || "").trim();
      resumeLoadTimer = setTimeout(() => {
        resumeLoadTimer = null;
        void loadNewSessionResumeCandidates(cwd);
      }, 180);
    }

    function clearNewSessionResumeCandidates() {
      resumeCandidates = [];
    }

    function currentResumeSelection() {
      return resumeSelection;
    }

    function disposeResumeLoadTimer() {
      if (resumeLoadTimer) clearTimeout(resumeLoadTimer);
      resumeLoadTimer = null;
      if (cwdSuggestTimer) clearTimeout(cwdSuggestTimer);
      cwdSuggestTimer = null;
      cwdSuggestInput = null;
      filesystemCwdListing = null;
      cwdSuggestLoadSeq += 1;
    }

    // ---- Worktree / tmux UI sync ----

    function syncNewSessionTmuxUi() {
      const supportsTmux = CodoxearLaunch.defaultsForAgentBackend(backend(), defaultsSource()).supports_tmux !== false;
      if (!tmuxAvailable()) tmuxToggle.checked = false;
      tmuxToggle.disabled = !supportsTmux || !tmuxAvailable();
      tmuxField.style.display = supportsTmux ? "" : "none";
      tmuxField.style.opacity = tmuxAvailable() ? "1" : "0.58";
    }

    function syncNewSessionWorktreeUi() {
      const canOffer = !!(cwdInfo && cwdInfo.git_repo) && !resumeSelection;
      if (!canOffer) worktreeToggle.checked = false;
      const enabled = canOffer && !!worktreeToggle.checked;
      worktreeField.style.display = canOffer ? "" : "none";
      worktreeInput.disabled = !enabled;
      worktreeInput.style.display = enabled ? "" : "none";
      if (resumeSelection) startBtn.textContent = "Resume session";
      else if (enabled) startBtn.textContent = "Create worktree session";
      else startBtn.textContent = "Start session";
    }

    return Object.freeze({
      newSessionProviderChoices,
      newSessionHasProviderChoices,
      defaultNewSessionProviderChoice,
      newSessionProviderModelDisplay,
      newSessionAllowsCustomProvider,
      parseNewSessionProviderModelInput,
      rememberedNewSessionProviderModelChoice,
      newSessionDefaultsWarningText,
      clearNewSessionProviderModelError,
      syncNewSessionProviderFromModelInput,
      currentNewSessionModelForCapabilities,
      currentReasoningChoices,
      newSessionModelOption,
      sessionModelOptions,
      filteredNewSessionModelOptions,
      setNewSessionReasoningEffort,
      setNewSessionProvider,
      selectNewSessionModel,
      launchPresetProviderChoice,
      applyNewSessionLaunchPreset,
      renderRecentCwdOptions,
      filteredRecentCwdOptions,
      cwdMenuOptions,
      syncNewSessionNamePlaceholder,
      syncNewSessionCwdHint,
      setNewSessionCwdError,
      clearNewSessionCwdInfo,
      applyNewSessionCwdSuggestion,
      resolveCwdTab,
      flushFilesystemCwdLoad,
      setCwdArrowPending,
      renderRecentCwdMenu,
      newSessionResumeLabel,
      setNewSessionResumeSelection,
      renderNewSessionResumeMenu,
      scheduleNewSessionResumeLoad,
      clearNewSessionResumeCandidates,
      currentResumeSelection,
      disposeResumeLoadTimer,
      syncNewSessionTmuxUi,
      syncNewSessionWorktreeUi,
    });
  }

  function createNewSessionDialogController(options = {}) {
    if (!options || typeof options !== "object") throw new TypeError("new session dialog dependency missing: options");
    const root = requirePresentNode(options.root, "root");
    const el = requireFunction(options.el, "el");
    const iconSvg = requireFunction(options.iconSvg, "iconSvg");
    const doc = requirePresentNode(options.document, "document");
    const win = requirePresentNode(options.window, "window");
    const addEvent = requireFunction(options.addEvent, "addEvent");
    const sessionCatalog = options.sessionCatalog;
    if (!sessionCatalog || typeof sessionCatalog.get !== "function" || typeof sessionCatalog.subscribe !== "function") {
      throw new TypeError("new session dialog dependency missing: sessionCatalog");
    }
    const defaultsSource = () => sessionCatalog.get("newSessionDefaults");
    const latestSessions = () => sessionCatalog.get("latestSessions");
    const recentCwds = () => sessionCatalog.get("recentCwds");
    const tmuxAvailable = () => sessionCatalog.get("tmuxAvailable");
    const sessionState = options.sessionState;
    if (!sessionState || typeof sessionState.get !== "function") throw new TypeError("new session dialog dependency missing: sessionState");
    const sessionForId = (sessionId) => sessionCatalog.get("sessionIndex").get(sessionId);
    const isMobile = requireFunction(options.isMobile, "isMobile");
    const prepareModalOpen = requireFunction(options.prepareModalOpen, "prepareModalOpen");
    const afterModalVisibilityChanged = requireFunction(options.afterModalVisibilityChanged, "afterModalVisibilityChanged");
    const isModalTargetOpen = requireFunction(options.isModalTargetOpen, "isModalTargetOpen");
    const applyDialogMenus = requireFunction(options.applyDialogMenus, "applyDialogMenus");
    const positionDialogMenu = requireFunction(options.positionDialogMenu, "positionDialogMenu");
    const setPickerButtonContent = requireFunction(options.setPickerButtonContent, "setPickerButtonContent");
    const fetchResumeCandidates = requireFunction(options.fetchResumeCandidates, "fetchResumeCandidates");
    const fetchOarModels = requireFunction(options.fetchOarModels, "fetchOarModels");
    const spawnSession = requireFunction(options.spawnSession, "spawnSession");
    const sourceWorkspace = requireFunction(options.sourceWorkspace, "sourceWorkspace");

    let backend = "pi";
    let provider = "";
    let reasoningEffort = "high";
    let oarRuntime = "";
    let oarModelsEpoch = 0;
    let oarModelsKey = "";
    let oarModelsState = {
      runtime: "", cwd: "", loading: false, kind: "", detail: "", reason: "", models: [],
      defaultModel: null, defaultEffort: null, effortLevels: [],
    };
    let fast = false;
    let literalModelInputValue = "";
    let launchPresetProviderAbsent = false;
    let cwdMenuOpen = false;
    let cwdMenuFocus = -1;
    // One Tab at a time: a superseded Tab (another press, text that moved on, the
    // user leaving the field) must not write text or move focus.
    let cwdTabSeq = 0;
    // Only a user-authored edit or selection supersedes a pending source choice.
    let cwdEditSeq = 0;
    // A row counts as picked only when the arrow keys chose it; the renderer's own
    // anchored highlight on a browse-state path is not a choice.
    let cwdMenuFocusMoved = false;
    // Same two states as the model field: cwdBrowseRestore is the committed path
    // captured when opening the list cleared it, cwdQueryDirty marks text the
    // user typed (a path to keep, never a value to restore over).
    let cwdBrowseRestore = null;
    let cwdQueryDirty = false;
    let modelMenuOpen = false;
    let modelMenuFocus = -1;
    // The model field shows either a committed pair or a query being typed, and
    // the picker must tell them apart. browseRestoreText is the display text
    // captured when opening the list cleared a committed value: while it is
    // non-null the field is showing a browse-only empty, so closing without a
    // selection puts that text back. modelQueryDirty marks content the user
    // authored: such text is a query to keep, never a value to replace.
    let browseRestoreText = null;
    let modelQueryDirty = false;
    let reasoningMenuOpen = false;
    let resumeMenuOpen = false;
    let startBusy = false;
    let returnFocusEl = null;
    let sourceSeq = 0;
    let sourcePath = "";

    const backdrop = el("div", { class: "modalBackdrop", id: "newSessionBackdrop" });
    const closeBtn = el("button", { id: "newSessionCloseBtn", class: "icon-btn", title: "Close", "aria-label": "Close", type: "button", html: iconSvg("x") });
    const status = el("div", { class: "muted", id: "newSessionStatus", text: "" });
    const cwdInput = el("input", { id: "newSessionCwdInput", type: "text", placeholder: "/path/to/project", autocomplete: "off", spellcheck: "false", autocorrect: "off", autocapitalize: "off", role: "combobox", "aria-autocomplete": "list", "aria-controls": "newSessionCwdMenu", "aria-expanded": "false" });
    const cwdMenu = el("div", { id: "newSessionCwdMenu", class: "filePickerMenu dialogPickerMenu cwdSuggestionMenu", role: "listbox" });
    const cwdField = el("div", { class: "pickerField cwdPickerField cwdComboboxField", id: "newSessionCwdField" }, [el("span", { class: "cwdComboboxIcon", html: iconSvg("chevronDown"), "aria-hidden": "true" }), cwdInput, cwdMenu]);
    const sourceButton = el("button", { id: "newSessionSourceBtn", class: "sourceWorkspaceLink", type: "button", text: "Use Codoxear source" });
    const sourceSetup = el("button", { id: "newSessionSourceSetup", type: "button", text: "Set up source workspace" });
    sourceSetup.style.display = "none";
    const sourceStatus = el("div", { class: "fieldHint", id: "newSessionSourceStatus", role: "status", "aria-live": "polite" });
    const sourceContext = el("div", { id: "newSessionSourceContext", class: "fieldHint", text: "Ask how Codoxear works, investigate a bug, or make changes." });
    sourceContext.style.display = "none";
    const cwdHint = el("div", { class: "fieldHint", id: "newSessionCwdHint", text: "" });
    const nameInput = el("input", { id: "newSessionNameInput", type: "text", placeholder: "session-name", autocomplete: "off", spellcheck: "false", autocorrect: "off", autocapitalize: "off" });
    const modelInput = el("input", { id: "newSessionModelInput", type: "text", placeholder: "Provider/model", autocomplete: "off", spellcheck: "false", autocorrect: "off", autocapitalize: "off", role: "combobox", "aria-autocomplete": "list", "aria-controls": "newSessionModelMenu", "aria-expanded": "false" });
    const modelMenu = el("div", { id: "newSessionModelMenu", class: "filePickerMenu dialogPickerMenu cwdSuggestionMenu", role: "listbox" });
    const modelChevron = el("span", { class: "cwdComboboxIcon", html: iconSvg("chevronDown"), "aria-hidden": "true" });
    const modelField = el("div", { class: "pickerField comboboxField cwdComboboxField", id: "newSessionModelField" }, [modelChevron, modelInput, modelMenu]);
    const modelLabel = el("span", { class: "fieldLabel", text: "Provider / model" });
    const backendTabs = el("div", { class: "agentBackendTabs", id: "newSessionBackendTabs" });
    const backendName = el("span", { class: "agentBackendTabName", id: "newSessionBackendName" });
    const runtimeSelect = el("select", { id: "newSessionOarRuntimeSelect", "aria-label": "Runtime" });
    const runtimeControl = el("label", { id: "newSessionOarRuntime", class: "field" }, [el("span", { class: "fieldLabel", text: "Runtime" }), runtimeSelect]);
    const reasoningBtn = el("button", { id: "newSessionReasoningBtn", class: "filePickerBtn dialogPickerBtn sidePickerBtn", type: "button", "aria-label": "Choose reasoning effort", "aria-haspopup": "menu", "aria-expanded": "false" });
    const reasoningMenu = el("div", { id: "newSessionReasoningMenu", class: "filePickerMenu dialogPickerMenu" });
    const reasoningField = el("div", { class: "pickerField comboboxField pickerButtonField", id: "newSessionReasoningField" }, [el("span", { class: "cwdComboboxIcon", html: iconSvg("chevronDown"), "aria-hidden": "true" }), reasoningBtn]);
    const reasoningControl = el("label", { class: "field" }, [el("span", { class: "fieldLabel", text: "Reasoning effort" }), reasoningField]);
    const resumeBtn = el("button", { id: "newSessionResumeBtn", class: "filePickerBtn dialogPickerBtn sidePickerBtn", type: "button", "aria-label": "Choose a conversation to resume", "aria-haspopup": "menu", "aria-expanded": "false" });
    const resumeMenu = el("div", { id: "newSessionResumeMenu", class: "filePickerMenu dialogPickerMenu" });
    const tmuxToggle = el("input", { id: "newSessionTmuxToggle", type: "checkbox" });
    const tmuxField = el("div", { class: "field", id: "newSessionTmuxField" }, [el("span", { class: "fieldLabel", text: "Launch mode" }), el("label", { class: "checkField" }, [tmuxToggle, el("span", { text: "Create in tmux" })])]);
    const fastToggle = el("input", { id: "newSessionFastToggle", type: "checkbox" });
    const fastField = el("div", { class: "field compactToggleField", id: "newSessionFastField" }, [el("span", { class: "fieldLabel", text: "Speed" }), el("label", { class: "checkField" }, [fastToggle, el("span", { text: "Fast" })])]);
    const worktreeToggle = el("input", { id: "newSessionWorktreeToggle", type: "checkbox" });
    const worktreeInput = el("input", { id: "newSessionWorktreeBranchInput", type: "text", placeholder: "feature/my-branch", autocomplete: "off", spellcheck: "false", autocorrect: "off", autocapitalize: "off", disabled: true });
    const worktreeField = el("div", { class: "field", id: "newSessionWorktreeField" }, [el("span", { class: "fieldLabel", text: "Git worktree branch" }), el("label", { class: "checkField" }, [worktreeToggle, el("span", { text: "Create a new worktree for this session" })]), worktreeInput]);
    const startBtn = el("button", { class: "primary", id: "newSessionStartBtn", type: "button", text: "Start session", title: "Start session (Ctrl/\u2318+Enter)", "aria-keyshortcuts": "Control+Enter Meta+Enter" });
    const cancelBtn = el("button", { id: "newSessionCancelBtn", type: "button", text: "Cancel" });
    const viewer = el("div", { class: "formViewer newSessionViewer", id: "newSessionViewer", role: "dialog", "aria-modal": "true", "aria-label": "New session", tabindex: "-1" }, [
      el("div", { class: "queueHeader" }, [el("div", { class: "newSessionHeaderLead" }, [el("div", { class: "title", text: "New session" }), backendTabs, backendName]), el("div", { class: "actions" }, [closeBtn])]),
      status,
      el("div", { class: "formBody" }, [
        runtimeControl,
        el("div", { class: "field" }, [el("div", { class: "sourceWorkspaceHeading" }, [el("label", { class: "fieldLabel", for: "newSessionCwdInput", text: "Working directory" }), sourceButton]), cwdField, cwdHint, sourceContext, sourceStatus, sourceSetup]),
        el("label", { class: "field" }, [el("span", { class: "fieldLabel", text: "Session name" }), nameInput]),
        el("div", { class: "formGrid newSessionRunConfigRow" }, [el("label", { class: "field" }, [modelLabel, modelField]), reasoningControl, fastField]),
        el("label", { class: "field" }, [el("span", { class: "fieldLabel", text: "Resume conversation" }), resumeBtn]),
        el("div", { class: "formGrid newSessionOptionsRow" }, [tmuxField]),
        worktreeField,
      ]),
      el("div", { class: "formActions" }, [cancelBtn, startBtn]),
    ]);
    root.appendChild(backdrop);
    root.appendChild(viewer);
    viewer.appendChild(modelMenu);
    viewer.appendChild(reasoningMenu);
    viewer.appendChild(resumeMenu);

    function closeMenus() {
      dismissCwdPicker();
      dismissModelPicker();
      reasoningMenuOpen = false;
      resumeMenuOpen = false;
    }

    function renderReasoningMenu() {
      reasoningMenu.innerHTML = "";
      for (const value of controller.currentReasoningChoices()) {
        const label = backend === "oar" && !value ? "Runtime default" : value;
        const btn = el("button", { class: "fileMenuItem" + (reasoningEffort === value ? " active" : ""), type: "button", title: label });
        btn.appendChild(el("span", { class: "fileMenuPath", text: label }));
        btn.onclick = () => { controller.setNewSessionReasoningEffort(value); reasoningMenuOpen = false; applyDialogMenus(); };
        reasoningMenu.appendChild(btn);
      }
    }

    function modelFieldHoldsCommittedSelection() {
      return !modelQueryDirty && String(modelInput.value || "") !== "";
    }

    // Opening the list on a committed pair clears it: the displayed
    // "model · provider" string is a selection, not a query, so leaving it in
    // place reduced the menu to the current model plus its prefix siblings.
    function beginModelBrowse() {
      if (modelQueryDirty) return;
      if (browseRestoreText === null) browseRestoreText = String(modelInput.value || "");
      modelInput.value = "";
      modelMenuFocus = -1;
      controller.clearNewSessionProviderModelError();
    }

    // Restoring is conditional on the field still being empty: any edit means
    // the user took over the field and its content is theirs to keep.
    function restoreBrowseModelSelection() {
      if (browseRestoreText === null) return false;
      if (String(modelInput.value || "") === "") modelInput.value = browseRestoreText;
      browseRestoreText = null;
      modelQueryDirty = false;
      return true;
    }

    function dismissModelPicker() {
      restoreBrowseModelSelection();
      modelMenuOpen = false;
      modelMenuFocus = -1;
    }

    function chooseModel(item) {
      if (item && item.disabled_reason) return;
      browseRestoreText = null;
      modelQueryDirty = false;
      controller.selectNewSessionModel(item);
    }

    function normalizedOarSnapshot(payload, runtime, cwd) {
      const source = payload && typeof payload === "object" ? payload : {};
      const models = (Array.isArray(source.models) ? source.models : []).filter((item) => item && typeof item.id === "string").map((item) => ({
        id: item.id,
        display_name: typeof item.display_name === "string" && item.display_name ? item.display_name : item.id,
        default: item.default === true,
        effort_levels: Array.isArray(item.effort_levels) ? item.effort_levels.filter((value) => typeof value === "string") : [],
        default_effort: typeof item.default_effort === "string" ? item.default_effort : null,
        disabled_reason: typeof item.disabled_reason === "string" && item.disabled_reason ? item.disabled_reason : null,
        provider: typeof item.provider === "string" ? item.provider : null,
      }));
      return {
        runtime, cwd, loading: false,
        kind: typeof source.kind === "string" ? source.kind : "error",
        detail: typeof source.detail === "string" ? source.detail : "",
        reason: typeof source.reason === "string" ? source.reason : "",
        models,
        defaultModel: typeof source.default_model === "string" ? source.default_model : null,
        defaultEffort: typeof source.default_effort === "string" ? source.default_effort : null,
        effortLevels: Array.isArray(source.effort_levels) ? source.effort_levels.filter((value) => typeof value === "string") : [],
      };
    }

    function refreshOarModels({ force = false } = {}) {
      if (backend !== "oar") return Promise.resolve();
      const runtime = oarRuntime;
      const cwd = String(cwdInput.value || "").trim();
      const key = `${runtime}\n${cwd}`;
      if (!force && key === oarModelsKey && (oarModelsState.loading || oarModelsState.kind)) return Promise.resolve();
      const epoch = ++oarModelsEpoch;
      oarModelsKey = key;
      oarModelsState = {
        runtime, cwd, loading: true, kind: "", detail: "", reason: "", models: [],
        defaultModel: null, defaultEffort: null, effortLevels: [],
      };
      controller.setNewSessionReasoningEffort(reasoningEffort);
      syncRunConfigUi();
      renderModelMenu();
      renderReasoningMenu();
      applyDialogMenus();
      const settle = (snapshot) => {
        if (epoch !== oarModelsEpoch || backend !== "oar" || key !== `${oarRuntime}\n${String(cwdInput.value || "").trim()}`) return;
        oarModelsState = snapshot;
        controller.setNewSessionReasoningEffort(reasoningEffort);
        syncRunConfigUi();
        renderModelMenu();
        renderReasoningMenu();
        applyDialogMenus();
      };
      return Promise.resolve().then(() => fetchOarModels(runtime, cwd)).then(
        (payload) => settle(normalizedOarSnapshot(payload, runtime, cwd)),
        (error) => settle({
          runtime, cwd, loading: false, kind: "error",
          detail: String(error && error.message || "Model list unavailable"), reason: "", models: [],
          defaultModel: null, defaultEffort: null, effortLevels: [],
        }),
      );
    }

    // The cwd field is a picker for a required path. Opening the list clears a
    // committed path so the whole history is reachable, but typing still edits
    // the path in place: a path prefix is a meaningful query ("/src" drills
    // into the shown directory), so unlike the model pair there is no
    // replace-on-first-edit here.
    function beginCwdBrowse() {
      if (cwdQueryDirty) return;
      const current = String(cwdInput.value || "");
      if (current.trim() === "") return;
      if (cwdBrowseRestore === null) cwdBrowseRestore = current;
      cwdInput.value = "";
      cwdMenuFocus = -1;
      controller.setNewSessionCwdError("");
    }

    // Tab wrote a value into the cwd field: run the same refresh the typed-input
    // path performs (name placeholder, resume candidates, suggestion listing) and
    // keep the menu open, so a completed directory immediately shows its children
    // and the next Tab can drill into one of them.
    function applyCwdCompletionValue(value, { fromRow = false } = {}) {
      cwdEditSeq += 1;
      const text = String(value == null ? "" : value);
      // Rows and completions write the path itself. The trailing "/" is the
      // user's own marker for "go inside", so taking an entry never adds it —
      // otherwise the next Tab would drill into that directory's first child.
      cwdInput.value = text;
      cwdTabSeq += 1;
      cwdMenuFocusMoved = false;
      cwdQueryDirty = true;
      cwdBrowseRestore = null;
      cwdMenuFocus = -1;
      cwdMenuOpen = true;
      controller.setNewSessionCwdError("");
      controller.syncNewSessionNamePlaceholder();
      controller.renderRecentCwdMenu();
      controller.scheduleNewSessionResumeLoad();
      applyDialogMenus();
      const end = String(cwdInput.value || "").length;
      try { cwdInput.setSelectionRange(end, end); } catch (_) {}
    }

    function restoreBrowseCwdSelection() {
      if (cwdBrowseRestore === null) return false;
      if (String(cwdInput.value || "").trim() === "") cwdInput.value = cwdBrowseRestore;
      cwdBrowseRestore = null;
      cwdQueryDirty = false;
      return true;
    }

    function dismissCwdPicker() {
      restoreBrowseCwdSelection();
      cwdMenuOpen = false;
      cwdMenuFocus = -1;
      cwdMenuFocusMoved = false;
      controller.setCwdArrowPending(false);
      cwdTabSeq += 1;
    }

    // applyNewSessionCwdSuggestion writes the field and then closes the menu
    // through this hook, so a chosen path is a committed value, not a query.
    function commitCwdSelection() {
      cwdEditSeq += 1;
      cwdBrowseRestore = null;
      cwdQueryDirty = false;
      dismissCwdPicker();
    }

    function oarModelMenuStatus() {
      if (oarModelsState.loading && !oarModelsState.models.length) return "Loading models…";
      if (oarModelsState.kind === "unauthenticated") {
        return `Sign in to ${CodoxearLaunch.oarRuntimeDisplayName(oarRuntime, defaultsSource()) || oarRuntime} to list models`;
      }
      if (["unavailable", "unsupported", "error"].includes(oarModelsState.kind)) {
        return oarModelsState.detail || oarModelsState.reason || "Model list unavailable";
      }
      return "";
    }

    function renderOarModelMenu() {
      modelMenu.innerHTML = "";
      const statusText = oarModelMenuStatus();
      if (statusText) {
        modelMenuFocus = -1;
        modelMenu.appendChild(el("div", { class: "pickerEmpty", text: statusText }));
        modelInput.removeAttribute("aria-activedescendant");
        return [];
      }
      const query = String(modelInput.value || "").trim().toLowerCase();
      const matches = oarModelsState.models.filter((item) => !query
        || item.id.toLowerCase().includes(query) || item.display_name.toLowerCase().includes(query));
      const items = [{
        id: "", model: "", displayText: "Runtime default", display_name: "Runtime default",
        defaultModel: oarModelsState.defaultModel, runtimeDefault: true,
      }, ...matches.map((item) => ({ ...item, model: item.id, displayText: item.display_name }))];
      const raw = String(modelInput.value || "").trim();
      if (modelMenuFocus < 0) {
        const selected = raw || browseRestoreText || "";
        const index = selected ? items.findIndex((item) => item.id === selected) : -1;
        if (index >= 0) modelMenuFocus = index;
      }
      if (modelMenuFocus >= items.length) modelMenuFocus = items.length - 1;
      if (items[modelMenuFocus] && items[modelMenuFocus].disabled_reason) modelMenuFocus = -1;
      for (const [index, item] of items.entries()) {
        const title = item.runtimeDefault
          ? `Runtime default${item.defaultModel ? ` (${item.defaultModel})` : ""}`
          : `${item.display_name}${item.id !== item.display_name ? ` (${item.id})` : ""}`;
        const active = modelMenuFocus === index || (modelMenuFocus < 0 && raw === item.id);
        const disabled = Boolean(item.disabled_reason);
        const btn = el("button", {
          id: `newSessionModelOption-${index}`,
          class: "fileMenuItem" + (active ? " active" : "") + (disabled ? " disabled" : ""),
          type: "button", role: "option", "aria-selected": active ? "true" : "false",
          "aria-label": title, "aria-disabled": disabled ? "true" : "false",
          title: disabled ? item.disabled_reason : title,
        });
        btn.disabled = disabled;
        btn.appendChild(el("span", { class: "fileMenuPath", text: item.display_name }));
        if (item.runtimeDefault && item.defaultModel) btn.appendChild(el("span", { class: "fileMenuHint", text: item.defaultModel }));
        if (!item.runtimeDefault && item.id !== item.display_name) btn.appendChild(el("span", { class: "fileMenuHint", text: item.id }));
        if (!item.runtimeDefault && item.default) btn.appendChild(el("span", { class: "fileMenuHint", text: "default" }));
        if (disabled) btn.appendChild(el("span", { class: "fileMenuHint", text: item.disabled_reason }));
        btn.onmousedown = (event) => event.preventDefault();
        btn.onclick = () => chooseModel(item);
        modelMenu.appendChild(btn);
      }
      if (modelMenuFocus >= 0) modelInput.setAttribute("aria-activedescendant", `newSessionModelOption-${modelMenuFocus}`);
      else modelInput.removeAttribute("aria-activedescendant");
      return items;
    }

    function renderModelMenu() {
      modelMenu.innerHTML = "";
      if (backend === "oar") return renderOarModelMenu();
      const items = controller.filteredNewSessionModelOptions();
      const raw = String(modelInput.value || "").trim();
      const configured = String(CodoxearLaunch.defaultsForAgentBackend(backend, defaultsSource()).model || "").trim();
      if (modelMenuFocus < 0) {
        const selected = raw || browseRestoreText || configured;
        const index = selected ? items.findIndex((item) => item.displayText === selected || item.model === selected) : -1;
        if (index >= 0) modelMenuFocus = index;
      }
      if (modelMenuFocus >= items.length) modelMenuFocus = items.length ? items.length - 1 : -1;
      if (!items.length) { modelMenu.appendChild(el("div", { class: "pickerEmpty", text: "No matching models" })); modelInput.removeAttribute("aria-activedescendant"); return items; }
      let groupLabel = "";
      for (const [index, item] of items.entries()) {
        const title = item.displayText || controller.newSessionProviderModelDisplay(item.model, item.providerChoice);
        const label = item.groupLabel || "";
        if (label && label !== groupLabel) {
          modelMenu.appendChild(el("div", { class: "modelMenuGroup", role: "presentation", text: label }));
          groupLabel = label;
        }
        const active = modelMenuFocus === index || (modelMenuFocus < 0 && (raw === title || raw === item.model));
        const btn = el("button", { id: `newSessionModelOption-${index}`, class: "fileMenuItem" + (active ? " active" : ""), type: "button", role: "option", "aria-selected": active ? "true" : "false", "aria-label": title, title });
        btn.appendChild(el("span", { class: "fileMenuPath", text: item.model }));
        if (item.providerChoice) btn.appendChild(el("span", { class: "fileMenuHint", text: item.providerChoice }));
        btn.onmousedown = (event) => event.preventDefault();
        btn.onclick = () => chooseModel(item);
        modelMenu.appendChild(btn);
      }
      if (modelMenuFocus >= 0) modelInput.setAttribute("aria-activedescendant", `newSessionModelOption-${modelMenuFocus}`); else modelInput.removeAttribute("aria-activedescendant");
      return items;
    }

    const controller = createNewSessionController({
      backend: () => backend, provider: () => provider, reasoningEffort: () => reasoningEffort,
      literalModelInputValue: () => literalModelInputValue, launchPresetProviderAbsent: () => launchPresetProviderAbsent,
      sessionCatalog,
      oarRuntime: () => oarRuntime, oarModelsState: () => oarModelsState,
      cwdSettled: () => { if (backend === "oar") void refreshOarModels(); },
      assignProvider: (value) => { provider = value; }, assignReasoningEffort: (value) => { reasoningEffort = value; },
      assignLiteralModelInputValue: (value) => { literalModelInputValue = value; }, assignLaunchPresetProviderAbsent: (value) => { launchPresetProviderAbsent = Boolean(value); },
      modelInput, modelField, status, reasoningBtn, setPickerButtonContent, renderReasoningMenu, renderModelMenu,
      setFast: (value) => { fast = !!value; fastToggle.checked = fast; }, setBackend: (value, opts) => setBackend(value, opts), setTmuxChecked: (value) => { tmuxToggle.checked = value; }, applyDialogMenus,
      closeModelMenu: dismissModelPicker, cwdInput, cwdMenu, cwdField, cwdHint, nameInput,
      cwdMenuFocus: () => cwdMenuFocus, assignCwdMenuFocus: (value) => { cwdMenuFocus = value; }, cwdMenuFocusMoved: () => cwdMenuFocusMoved,
      cwdMenuOpen: () => cwdMenuOpen, closeCwdMenu: commitCwdSelection, cwdBrowseAnchor: () => (String(cwdInput.value || "").trim() === "" ? cwdBrowseRestore : null), el,
      resumeMenu, resumeBtn, closeResumeMenu: () => { resumeMenuOpen = false; }, fetchResumeCandidates,
      tmuxToggle, tmuxField, worktreeToggle, worktreeInput, worktreeField, startBtn,
    });

    let renderedBackendMetadata = "";
    function renderBackendTabs() {
      renderedBackendMetadata = JSON.stringify(CodoxearLaunch.backendMetadata(defaultsSource()));
      backendTabs.innerHTML = "";
      for (const item of CodoxearLaunch.backendMetadata(defaultsSource())) {
        const value = item.name;
        const active = backend === value;
        const label = CodoxearLaunch.agentBackendDisplayName(value, defaultsSource());
        const btn = el("button", { class: `agentBackendTab${active ? " active" : ""}`, type: "button", title: label, "aria-label": label }, [el("img", { class: "agentBackendTabLogo", src: CodoxearLaunch.agentBackendLogoPath(value, defaultsSource()), alt: `${label} logo`, width: "20", height: "20" })]);
        btn.onclick = () => setBackend(value, { resetSelections: true });
        backendTabs.appendChild(btn);
      }
      backendName.textContent = CodoxearLaunch.agentBackendDisplayName(backend, defaultsSource());
    }

    function syncRunConfigUi() {
      const defaults = CodoxearLaunch.defaultsForAgentBackend(backend, defaultsSource());
      const hasProviders = controller.newSessionHasProviderChoices() || controller.newSessionAllowsCustomProvider();
      modelLabel.textContent = hasProviders ? "Provider / model" : "Model";
      const isOar = backend === "oar";
      modelInput.placeholder = hasProviders ? "provider/model or model"
        : isOar && oarModelsState.loading && !oarModelsState.models.length ? "Loading models…"
        : isOar ? "Runtime default" : "Model";
      runtimeControl.style.display = isOar ? "" : "none";
      if (isOar) {
        runtimeSelect.innerHTML = "";
        for (const item of CodoxearLaunch.oarRuntimeChoices(defaultsSource())) {
          runtimeSelect.appendChild(el("option", { value: item.id, text: `${item.label}${item.available ? "" : " (not installed)"}` }));
        }
        runtimeSelect.value = oarRuntime;
      }
      reasoningControl.style.display = !isOar || controller.currentReasoningChoices().length ? "" : "none";
      modelChevron.style.display = "";
      for (const className of ["comboboxField", "cwdComboboxField"]) modelField.classList.toggle(className, true);
      for (const [key, value] of Object.entries({ role: "combobox", "aria-autocomplete": "list", "aria-controls": "newSessionModelMenu" })) {
        modelInput.setAttribute(key, value);
      }
      modelInput.setAttribute("aria-expanded", modelMenuOpen ? "true" : "false");
      controller.syncNewSessionTmuxUi();
      fastField.style.display = defaults.supports_fast ? "" : "none";
      if (!defaults.supports_fast) { fast = false; fastToggle.checked = false; }
    }

    function setBackend(value, { resetSelections = false } = {}) {
      const next = CodoxearLaunch.normalizeAgentBackendName(value, defaultsSource());
      const previous = backend;
      backend = next;
      if (next !== "oar") { oarModelsEpoch += 1; oarModelsKey = ""; }
      if (next === "oar" && (resetSelections || previous !== next)) oarRuntime = CodoxearLaunch.loadRememberedOarRuntime(defaultsSource());
      CodoxearLaunch.rememberBackendChoice(next, defaultsSource());
      const defaults = CodoxearLaunch.defaultsForAgentBackend(next, defaultsSource());
      const providers = CodoxearLaunch.providerChoicesForBackend(next, defaultsSource());
      const defaultProvider = String(defaults.provider_choice || "").trim();
      const rememberedProvider = CodoxearLaunch.loadRememberedProviderChoice(next, defaultsSource());
      controller.setNewSessionProvider((resetSelections || previous !== next || !providers.includes(provider)) ? ((rememberedProvider && providers.includes(rememberedProvider) ? rememberedProvider : "") || defaultProvider || providers[0] || "") : provider);
      const modelDefault = String(defaults.model || "").trim();
      if (resetSelections || previous !== next) {
        const remembered = controller.rememberedNewSessionProviderModelChoice();
        const pair = remembered || controller.parseNewSessionProviderModelInput(controller.newSessionProviderModelDisplay(modelDefault || "default", provider));
        if (pair.providerChoice && (providers.includes(pair.providerChoice) || controller.newSessionAllowsCustomProvider())) controller.setNewSessionProvider(pair.providerChoice);
        modelInput.value = next === "oar" ? remembered?.model || modelDefault : controller.newSessionProviderModelDisplay(pair.model || modelDefault || "default", pair.providerAbsent ? "" : pair.providerChoice || provider);
        literalModelInputValue = pair.providerAbsent ? modelInput.value : "";
        launchPresetProviderAbsent = Boolean(pair.providerAbsent);
        browseRestoreText = null;
        modelQueryDirty = false;
        controller.clearNewSessionProviderModelError();
      }
      const choices = controller.currentReasoningChoices();
      const defaultEffort = String(defaults.reasoning_effort || "").trim().toLowerCase();
      controller.setNewSessionReasoningEffort((resetSelections || previous !== next || !choices.includes(reasoningEffort)) ? defaultEffort || choices[0] || (next === "oar" ? "" : "high") : reasoningEffort);
      if (resetSelections || previous !== next) { fast = String(defaults.service_tier || "").trim().toLowerCase() === "fast"; fastToggle.checked = fast; }
      syncRunConfigUi(); renderBackendTabs(); renderReasoningMenu(); renderModelMenu(); controller.scheduleNewSessionResumeLoad();
      if (next === "oar") void refreshOarModels({ force: resetSelections || previous !== next });
    }

    function applyMenus() {
      syncSourceContext();
      cwdMenu.classList.toggle("open", cwdMenuOpen); cwdField.classList.toggle("active", cwdMenuOpen); modelMenu.classList.toggle("open", modelMenuOpen); reasoningMenu.classList.toggle("open", reasoningMenuOpen); resumeMenu.classList.toggle("open", resumeMenuOpen);
      cwdInput.setAttribute("aria-expanded", cwdMenuOpen ? "true" : "false"); if (!cwdMenuOpen && cwdMenuFocus < 0) cwdInput.removeAttribute("aria-activedescendant");
      modelInput.setAttribute("aria-expanded", modelMenuOpen ? "true" : "false");
      if (!modelMenuOpen && modelMenuFocus < 0) modelInput.removeAttribute("aria-activedescendant");
      reasoningBtn.setAttribute("aria-expanded", reasoningMenuOpen ? "true" : "false"); resumeBtn.setAttribute("aria-expanded", resumeMenuOpen ? "true" : "false");
      if (cwdMenuOpen) positionDialogMenu(cwdMenu, cwdInput); if (modelMenuOpen) positionDialogMenu(modelMenu, modelInput); if (reasoningMenuOpen) positionDialogMenu(reasoningMenu, reasoningBtn); if (resumeMenuOpen) positionDialogMenu(resumeMenu, resumeBtn);
    }

    function close() {
      sourceSeq += 1;
      oarModelsEpoch += 1;
      oarModelsKey = "";
      const wasOpen = isModalTargetOpen(viewer);
      controller.disposeResumeLoadTimer(); status.textContent = ""; closeMenus(); applyDialogMenus(); backdrop.style.display = "none"; viewer.style.display = "none"; afterModalVisibilityChanged();
      const target = returnFocusEl; returnFocusEl = null;
      if (wasOpen && target && target.isConnected && typeof target.focus === "function" && !target.disabled) win.requestAnimationFrame(() => { if (!isModalTargetOpen(viewer)) target.focus({ preventScroll: true }); });
    }

    function open({ cwd = null, statusText = "", likeSession = null, launchPreset = null, sourceWorkspace: useSource = false, returnFocusEl: opener = null } = {}) {
      sourceSeq += 1; sourcePath = ""; sourceContext.style.display = "none"; sourceStatus.textContent = ""; sourceSetup.style.display = "none"; sourceSetup.disabled = false; sourceButton.disabled = false;
      const active = sessionState.get("selected");
      const current = active ? sessionForId(active) : null;
      const like = likeSession && typeof likeSession === "object" ? likeSession : null;
      returnFocusEl = opener instanceof HTMLElement ? opener : doc.activeElement instanceof HTMLElement ? doc.activeElement : null;
      prepareModalOpen();
      const initialCwd = typeof cwd === "string" && cwd.trim() ? cwd.trim() : like && like.cwd && like.cwd !== "?" ? like.cwd : current && current.cwd && current.cwd !== "?" ? current.cwd : "";
      const initialBackend = (launchPreset ? launchPreset.backend : "") || (like ? CodoxearLaunch.sessionAgentBackend(like, defaultsSource()) : current ? CodoxearLaunch.sessionAgentBackend(current, defaultsSource()) : "") || CodoxearLaunch.loadRememberedBackendChoice(defaultsSource()) || CodoxearLaunch.normalizeAgentBackendName(defaultsSource().default_backend, defaultsSource());
      status.textContent = String(statusText || controller.newSessionDefaultsWarningText() || ""); cwdInput.value = initialCwd; nameInput.value = ""; modelInput.value = ""; literalModelInputValue = ""; launchPresetProviderAbsent = false; browseRestoreText = null; modelQueryDirty = false; cwdBrowseRestore = null; cwdQueryDirty = false;
      controller.syncNewSessionNamePlaceholder(); controller.clearNewSessionResumeCandidates(); controller.setNewSessionResumeSelection(null); controller.setNewSessionCwdError(""); controller.clearNewSessionCwdInfo();
      tmuxToggle.checked = tmuxAvailable(); worktreeToggle.checked = false; worktreeInput.value = ""; worktreeInput.disabled = true; worktreeInput.style.display = "none"; worktreeField.style.display = "none"; closeMenus(); controller.renderRecentCwdMenu(); setBackend(initialBackend, { resetSelections: true }); if (like) controller.applyNewSessionLaunchPreset(like); controller.renderNewSessionResumeMenu();
      if (backend === "oar") {
        oarRuntime = CodoxearLaunch.resolveOarRuntime(launchPreset?.oarRuntime || like?.oar_runtime || oarRuntime, defaultsSource());
        syncRunConfigUi();
      }
      if (launchPreset) {
        controller.setNewSessionProvider(launchPreset.providerAbsent ? "" : launchPreset.providerChoice);
        modelInput.value = backend === "oar" ? launchPreset.model : controller.newSessionProviderModelDisplay(launchPreset.model, launchPreset.providerAbsent ? "" : launchPreset.providerChoice);
        literalModelInputValue = launchPreset.providerAbsent ? modelInput.value : "";
        launchPresetProviderAbsent = !!launchPreset.providerAbsent;
        controller.setNewSessionReasoningEffort(launchPreset.reasoningEffort);
        fast = !!launchPreset.fast; fastToggle.checked = fast;
        tmuxToggle.checked = !!launchPreset.tmux;
        syncRunConfigUi(); renderReasoningMenu(); renderModelMenu();
      }
      backdrop.style.display = "block"; viewer.style.display = "flex"; afterModalVisibilityChanged(); controller.scheduleNewSessionResumeLoad(); controller.syncNewSessionTmuxUi(); controller.syncNewSessionWorktreeUi();
      if (backend === "oar") void refreshOarModels();
      if (useSource) chooseSourceWorkspace();
      win.requestAnimationFrame(() => { if (!isModalTargetOpen(viewer)) return; const target = isMobile() ? viewer : cwdInput; target.focus({ preventScroll: true }); if (target === cwdInput) { const end = cwdInput.value.length; try { cwdInput.setSelectionRange(end, end); } catch (_) {} } });
    }

    function syncSourceContext() {
      sourceContext.style.display = sourcePath && cwdInput.value.trim() === sourcePath ? "" : "none";
    }

    async function chooseSourceWorkspace(setup = false) {
      const seq = ++sourceSeq;
      const originalCwdEditSeq = cwdEditSeq;
      sourceButton.disabled = true;
      sourceSetup.disabled = true;
      sourceStatus.textContent = setup ? "Setting up source workspace…" : "Finding source workspace…";
      try {
        const result = await sourceWorkspace(setup);
        if (seq !== sourceSeq) return;
        if (result.available && typeof result.path === "string" && result.path) {
          sourcePath = result.path;
          sourceSetup.style.display = "none";
          sourceStatus.textContent = "";
          if (cwdEditSeq === originalCwdEditSeq) controller.applyNewSessionCwdSuggestion(sourcePath);
          syncSourceContext();
        } else {
          sourcePath = "";
          syncSourceContext();
          sourceStatus.textContent = result.reason || "Source workspace is unavailable.";
          sourceSetup.style.display = result.can_setup ? "" : "none";
        }
      } catch (error) {
        if (seq !== sourceSeq) return;
        sourceStatus.textContent = String(error && error.message || "Could not access the source workspace.");
      } finally {
        if (seq === sourceSeq) { sourceButton.disabled = false; sourceSetup.disabled = false; }
      }
    }
    sourceButton.onclick = () => chooseSourceWorkspace();
    sourceSetup.onclick = () => chooseSourceWorkspace(true);

    function start() {
      if (startBusy) return;
      // A browse-only empty is a UI state, not a choice: start in the directory
      // the field was showing before the list was opened.
      restoreBrowseCwdSelection();
      const cwd = String(cwdInput.value || "").trim(); const agentBackend = backend; controller.setNewSessionCwdError("");
      if (!cwd) { status.textContent = ""; controller.setNewSessionCwdError("Working directory is required."); return; }
      // A browse-only empty is a UI state, not a choice: launch the pair the
      // field was showing before the list was opened.
      restoreBrowseModelSelection();
      const parsed = controller.syncNewSessionProviderFromModelInput();
      if (parsed.providerError) { status.textContent = parsed.providerError; return; }
      const providerChoice = String(parsed.providerAbsent ? "" : parsed.providerChoice || provider || "").trim(); const model = parsed.model;
      CodoxearLaunch.rememberProviderModelChoice(agentBackend, providerChoice, model, { providerAbsent: Boolean(parsed.providerAbsent), defaultsSource: defaultsSource() });
      if (agentBackend === "oar") CodoxearLaunch.rememberOarModel(oarRuntime, model);
      const resumeSessionId = (controller.currentResumeSelection() || {}).session_id || null; const createInTmux = !tmuxToggle.disabled && !!tmuxToggle.checked; const worktreeBranch = !resumeSessionId && worktreeToggle.checked ? String(worktreeInput.value || "").trim() : null;
      if (worktreeToggle.checked && !worktreeBranch) { status.textContent = "Branch name is required."; return; }
      const launchRecord = { backend: agentBackend, providerChoice, model, providerAbsent: Boolean(parsed.providerAbsent), reasoningEffort, fast, tmux: createInTmux, ...(agentBackend === "oar" ? { oarRuntime } : {}) };
      status.textContent = resumeSessionId ? "Resuming..." : worktreeBranch ? "Creating worktree..." : createInTmux ? "Starting in tmux..." : "Starting...";
      let cwdStartError = false; let startErrorText = ""; startBusy = true; startBtn.disabled = true;
      Promise.resolve(spawnSession(cwd, resumeSessionId, worktreeBranch, String(nameInput.value || "").trim(), providerChoice, model, reasoningEffort, fast, createInTmux, (error) => { if (error && error.obj && error.obj.field === "cwd") { cwdStartError = true; status.textContent = ""; controller.setNewSessionCwdError(error.message); return; } const launchId = error && error.obj && error.obj.launch_id ? String(error.obj.launch_id) : ""; startErrorText = launchId ? `${error.message} (${launchId})` : error && error.message ? error.message : "Start failed."; }, agentBackend, undefined, oarRuntime)).then((brokerPid) => { if (brokerPid) { CodoxearLaunch.rememberLastLaunch(launchRecord); close(); } else if (!cwdStartError) status.textContent = startErrorText || "Start failed."; }).finally(() => { startBusy = false; startBtn.disabled = false; });
    }

    closeBtn.onclick = close; cancelBtn.onclick = close; backdrop.onclick = close; viewer.onclick = (event) => event.stopPropagation();
    // Ctrl/Cmd+Enter is the app's submit gesture (the composer sends the same
    // way), so the dialog carries it on its own surface: it starts the session
    // from whichever field holds the caret — the name field, the worktree
    // branch, or a picker — instead of only from the Start button. Menus close
    // first so a keyboard submission leaves the state a Start click would, and
    // an open picker never eats the gesture: the cwd and model fields accept a
    // row only on an unmodified Enter.
    viewer.onkeydown = (event) => {
      if (event.key !== "Enter" || event.isComposing || !(event.ctrlKey || event.metaKey)) return;
      event.preventDefault();
      closeMenus();
      applyDialogMenus();
      start();
    };
    resumeBtn.onclick = (event) => { event.preventDefault(); event.stopPropagation(); controller.renderNewSessionResumeMenu(); dismissModelPicker(); dismissCwdPicker(); resumeMenuOpen = !resumeMenuOpen; reasoningMenuOpen = false; applyDialogMenus(); };
    cwdInput.onclick = () => { beginCwdBrowse(); controller.renderRecentCwdMenu(); cwdMenuOpen = true; dismissModelPicker(); resumeMenuOpen = false; applyDialogMenus(); };
    cwdInput.oninput = () => { cwdEditSeq += 1; syncSourceContext(); cwdTabSeq += 1; cwdMenuFocusMoved = false; controller.setCwdArrowPending(false); cwdQueryDirty = true; cwdBrowseRestore = null; cwdMenuFocus = -1; controller.setNewSessionCwdError(""); controller.syncNewSessionNamePlaceholder(); controller.renderRecentCwdMenu(); cwdMenuOpen = true; dismissModelPicker(); controller.scheduleNewSessionResumeLoad(); applyDialogMenus(); };
    cwdInput.onblur = () => { cwdTabSeq += 1; win.requestAnimationFrame(() => { if (!cwdField.contains(doc.activeElement)) { dismissCwdPicker(); applyDialogMenus(); } }); };
    cwdInput.onkeydown = (event) => { const arrow = event.key === "ArrowDown" || event.key === "ArrowUp"; if (arrow && !cwdMenuOpen) beginCwdBrowse(); const items = controller.renderRecentCwdMenu(); if (event.key === "Tab" && !event.shiftKey && !event.ctrlKey && !event.altKey && !event.metaKey && !event.isComposing) { event.preventDefault(); const typedRaw = String(cwdInput.value || ""); const typed = typedRaw.trim(); const seq = ++cwdTabSeq; const stillCurrent = () => seq === cwdTabSeq && String(cwdInput.value || "") === typedRaw; const advance = () => { if (!stillCurrent() || doc.activeElement !== cwdInput) return; if (cwdMenuOpen) { dismissCwdPicker(); applyDialogMenus(); } try { nameInput.focus(); } catch (_) { CodoxearPathCompletion.focusNextControl(cwdInput, { container: root }); } }; const applyPlan = (plan) => { if (!stillCurrent()) return; if (plan && typeof plan.apply === "string") { try { applyCwdCompletionValue(plan.apply, { fromRow: Boolean(plan.fromRow) }); return; } catch (_) {} } advance(); }; void controller.resolveCwdTab(typed).then(applyPlan, advance); return; } if (arrow) { if (!items.length) { controller.setCwdArrowPending(true); cwdMenuFocusMoved = true; cwdMenuOpen = true; controller.flushFilesystemCwdLoad(); applyDialogMenus(); return; } event.preventDefault(); cwdTabSeq += 1; cwdMenuFocusMoved = true; cwdMenuOpen = true; dismissModelPicker(); resumeMenuOpen = false; const delta = event.key === "ArrowDown" ? 1 : -1; cwdMenuFocus = cwdMenuFocus < 0 ? (delta > 0 ? 0 : items.length - 1) : (cwdMenuFocus + delta + items.length) % items.length; controller.renderRecentCwdMenu(); applyDialogMenus(); const active = doc.getElementById(`newSessionCwdOption-${cwdMenuFocus}`); if (active && typeof active.scrollIntoView === "function") active.scrollIntoView({ block: "nearest" }); return; } if (event.key === "Enter" && !event.ctrlKey && !event.metaKey && cwdMenuOpen && cwdMenuFocus >= 0 && items[cwdMenuFocus]) { event.preventDefault(); controller.applyNewSessionCwdSuggestion(items[cwdMenuFocus].cwd); return; } if (event.key === "Escape" && cwdMenuOpen) { event.preventDefault(); event.stopPropagation(); dismissCwdPicker(); applyDialogMenus(); } };
    modelInput.onclick = () => { beginModelBrowse(); renderModelMenu(); modelMenuOpen = true; dismissCwdPicker(); reasoningMenuOpen = false; resumeMenuOpen = false; applyDialogMenus(); };
    // The first edit of a committed pair replaces it: clearing here means the
    // typed character or paste lands in an empty field instead of appending to
    // "model · provider" (which parsed to a garbage model id).
    modelInput.onbeforeinput = (event) => {
      const inputType = String(event && event.inputType || "");
      if (!inputType.startsWith("insert") && !inputType.startsWith("delete")) return;
      if (modelFieldHoldsCommittedSelection()) modelInput.value = "";
      browseRestoreText = null;
      modelQueryDirty = true;
    };
    modelInput.oninput = () => { modelQueryDirty = true; browseRestoreText = null; literalModelInputValue = ""; launchPresetProviderAbsent = false; modelMenuFocus = -1; controller.syncNewSessionProviderFromModelInput(); renderModelMenu(); controller.setNewSessionReasoningEffort(reasoningEffort); renderReasoningMenu(); modelMenuOpen = true; reasoningMenuOpen = false; applyDialogMenus(); };
    modelInput.onblur = () => win.requestAnimationFrame(() => { if (!modelField.contains(doc.activeElement)) { dismissModelPicker(); applyDialogMenus(); } });
    modelInput.onkeydown = (event) => {
      const arrow = event.key === "ArrowDown" || event.key === "ArrowUp";
      if (arrow && !modelMenuOpen) beginModelBrowse();
      const items = renderModelMenu();
      if (arrow) {
        event.preventDefault();
        modelMenuOpen = true;
        dismissCwdPicker(); reasoningMenuOpen = false; resumeMenuOpen = false;
        if (!items.length) { applyDialogMenus(); return; }
        const delta = event.key === "ArrowDown" ? 1 : -1;
        let next = modelMenuFocus;
        for (let count = 0; count < items.length; count += 1) {
          next = next < 0 ? (delta > 0 ? 0 : items.length - 1) : (next + delta + items.length) % items.length;
          if (!items[next].disabled_reason) break;
        }
        modelMenuFocus = items[next] && !items[next].disabled_reason ? next : -1;
        renderModelMenu(); applyDialogMenus();
        const active = doc.getElementById(`newSessionModelOption-${modelMenuFocus}`);
        if (active && typeof active.scrollIntoView === "function") active.scrollIntoView({ block: "nearest" });
        return;
      }
      if (event.key === "Enter" && !event.ctrlKey && !event.metaKey && modelMenuOpen && modelMenuFocus >= 0 && items[modelMenuFocus]) { event.preventDefault(); chooseModel(items[modelMenuFocus]); return; }
      if (event.key === "Escape" && modelMenuOpen) { event.preventDefault(); event.stopPropagation(); dismissModelPicker(); applyDialogMenus(); }
      else if (event.key === "Tab" && modelMenuOpen) { dismissModelPicker(); applyDialogMenus(); }
    };
    worktreeToggle.onchange = () => { controller.syncNewSessionWorktreeUi(); if (worktreeToggle.checked) worktreeInput.focus(); }; worktreeInput.oninput = () => controller.syncNewSessionWorktreeUi(); fastToggle.onchange = () => { fast = !!fastToggle.checked; };
    reasoningBtn.onclick = (event) => { event.preventDefault(); event.stopPropagation(); dismissModelPicker(); dismissCwdPicker(); renderReasoningMenu(); reasoningMenuOpen = !reasoningMenuOpen; resumeMenuOpen = false; applyDialogMenus(); };
    // Hint mode calls click(); unlike a pointer click, select.click() does not focus.
    runtimeSelect.onclick = () => runtimeSelect.focus();
    runtimeSelect.onchange = () => {
      dismissModelPicker();
      const literalOverride = modelQueryDirty && Boolean(String(modelInput.value || "").trim());
      oarRuntime = CodoxearLaunch.resolveOarRuntime(runtimeSelect.value, defaultsSource());
      CodoxearLaunch.rememberOarRuntime(oarRuntime);
      if (!literalOverride) {
        modelInput.value = CodoxearLaunch.loadRememberedOarModel(oarRuntime);
        modelQueryDirty = false;
        browseRestoreText = null;
        literalModelInputValue = "";
        launchPresetProviderAbsent = false;
      }
      controller.clearNewSessionProviderModelError();
      syncRunConfigUi();
      renderModelMenu();
      renderReasoningMenu();
      void refreshOarModels({ force: true });
    };
    startBtn.onclick = start;
    addEvent(doc, "mousedown", (event) => { if (!(cwdMenuOpen || modelMenuOpen || reasoningMenuOpen || resumeMenuOpen)) return; const target = event.target; const anchors = [modelField, reasoningBtn, resumeBtn, cwdInput]; if (anchors.some((node) => node.contains(target)) || [modelMenu, reasoningMenu, resumeMenu, cwdMenu].some((node) => node.contains(target))) return; event.preventDefault(); event.stopPropagation(); closeMenus(); applyDialogMenus(); }, true);
    // A full model list is the first menu here whose tail a keyboard opening
    // after the tap can push out of the visual viewport; positionDialogMenu
    // only runs from applyDialogMenus.
    if (win.visualViewport) {
      addEvent(win.visualViewport, "resize", () => {
        if (modelMenuOpen || cwdMenuOpen || reasoningMenuOpen || resumeMenuOpen) applyDialogMenus();
      });
    }

    function refreshDefaults() {
      if (!isModalTargetOpen(viewer)) return;
      const text = String(status.textContent || "").trim();
      if (JSON.stringify(CodoxearLaunch.backendMetadata(defaultsSource())) !== renderedBackendMetadata) renderBackendTabs();
      renderModelMenu();
      renderReasoningMenu();
      syncRunConfigUi();
      if (!text || text.startsWith("Launch defaults degraded for ")) status.textContent = controller.newSessionDefaultsWarningText();
    }

    const catalogUnsubscribers = [
      sessionCatalog.subscribe("newSessionDefaults", refreshDefaults),
      sessionCatalog.subscribe("tmuxAvailable", refreshDefaults),
      sessionCatalog.subscribe("recentCwds", () => { if (isModalTargetOpen(viewer)) controller.renderRecentCwdMenu(); }),
      sessionCatalog.subscribe("latestSessions", () => { if (isModalTargetOpen(viewer)) renderModelMenu(); }),
    ];

    return Object.freeze({
      viewer,
      open,
      close,
      isOpen: () => isModalTargetOpen(viewer),
      closeMenus,
      applyMenus,
      refreshDefaults,
      dispose() {
        controller.disposeResumeLoadTimer();
        while (catalogUnsubscribers.length) catalogUnsubscribers.pop()();
      },
    });
  }

export { createNewSessionController, createNewSessionDialogController };
