import * as CodoxearStorage from "./app_storage.js";
import * as CodoxearUrls from "./app_application.js";



function resolveAppUrl(path) {
    return CodoxearUrls.resolveAppUrl(path);
  }
  function storageGetItem(key) {
    return CodoxearStorage.getItem(key);
  }
  function storageSetItem(key, value) {
    return CodoxearStorage.setItem(key, value);
  }
  function storageRemoveItem(key) {
    return CodoxearStorage.removeItem(key);
  }

  const LAST_BACKEND_KEY = "codoxear.newSessionBackend";
  const LAST_LAUNCH_KEY = "codoxear.lastLaunch";

  const LAST_OAR_RUNTIME_KEY = "codoxear.lastOarRuntime";
  const OAR_RUNTIME_LABELS = {
    antigravity: "Antigravity", claude: "Claude Code", codex: "Codex", codebuddy: "CodeBuddy",
    dsh: "DeepSeek Harness", grok: "Grok", kimi: "Kimi", opencode: "OpenCode", qoder: "Qoder", qwen: "Qwen",
  };

  function oarRuntimeChoices(defaultsSource = {}) {
    const rows = defaultsSource?.backends?.oar?.oar_runtimes;
    return Array.isArray(rows) && rows.length ? rows : Object.entries(OAR_RUNTIME_LABELS).map(([id, label]) => ({
      id, label: id === "antigravity" ? `${label} (agy)` : label, available: false,
    }));
  }

  function oarRuntimeDisplayName(runtime, defaultsSource = {}) {
    const label = oarRuntimeChoices(defaultsSource).find((row) => row.id === runtime)?.label;
    const fallback = Object.hasOwn(OAR_RUNTIME_LABELS, runtime) ? OAR_RUNTIME_LABELS[runtime] : "";
    return (label || fallback).replace(/\s+\(agy\)$/, "");
  }

  function resolveOarRuntime(value, defaultsSource = {}) {
    if (Object.hasOwn(OAR_RUNTIME_LABELS, value)) return value;
    const fallback = defaultsSource?.backends?.oar?.oar_runtime;
    return Object.hasOwn(OAR_RUNTIME_LABELS, fallback) ? fallback : "antigravity";
  }

  function loadRememberedOarRuntime(defaultsSource = {}) {
    return resolveOarRuntime(storageGetItem(LAST_OAR_RUNTIME_KEY), defaultsSource);
  }

  function rememberOarRuntime(runtime) {
    if (Object.hasOwn(OAR_RUNTIME_LABELS, runtime)) storageSetItem(LAST_OAR_RUNTIME_KEY, runtime);
  }

  // The dialog's successful launch is the only writer. Opening a dialog or
  // browsing backend tabs must never change the quick-start contract.
  function rememberLastLaunch(record) {
    if (record.backend === "oar") rememberOarRuntime(record.oarRuntime);
    storageSetItem(LAST_LAUNCH_KEY, JSON.stringify(record));
  }

  function loadLastLaunch(defaultsSource = {}, tmuxAvailable = false) {
    let record;
    try { record = JSON.parse(storageGetItem(LAST_LAUNCH_KEY)); } catch (_) {}
    if (record && backendMetadata(defaultsSource).some((item) => item.name === record.backend)
        && typeof record.model === "string" && typeof record.providerChoice === "string"
        && typeof record.reasoningEffort === "string"
        && typeof record.fast === "boolean" && typeof record.tmux === "boolean"
        && typeof record.providerAbsent === "boolean") {
      return { backend: record.backend, providerChoice: record.providerAbsent ? "" : record.providerChoice,
        model: record.backend === "oar" ? record.model : record.model || "default", providerAbsent: record.providerAbsent,
        reasoningEffort: record.reasoningEffort, fast: record.fast, tmux: record.tmux,
        ...(record.backend === "oar" ? { oarRuntime: resolveOarRuntime(record.oarRuntime || loadRememberedOarRuntime(defaultsSource), defaultsSource) } : {}) };
    }
    const backend = loadRememberedBackendChoice(defaultsSource) || normalizeAgentBackendName(defaultsSource.default_backend || "pi", defaultsSource);
    const defaults = defaultsForAgentBackend(backend, defaultsSource);
    const providers = providerChoicesForBackend(backend, defaultsSource);
    const rememberedProvider = loadRememberedProviderChoice(backend, defaultsSource);
    let providerChoice = (providers.includes(rememberedProvider) ? rememberedProvider : "") || String(defaults.provider_choice || "") || providers[0] || "";
    let model = String(defaults.model || (backend === "oar" ? "" : "default"));
    let providerAbsent = false;
    const remembered = loadRememberedProviderModelChoice(backend, defaultsSource);
    const absent = rememberedProviderModelAbsentChoice(remembered);
    if (absent) { model = absent.model; providerChoice = ""; providerAbsent = true; }
    else if (remembered) {
      const slash = remembered.indexOf("/");
      if (slash > 0 && (providers.length || backend === "pi")) {
        const candidate = remembered.slice(0, slash);
        if (providers.includes(candidate) || backend === "pi") {
          providerChoice = candidate; model = remembered.slice(slash + 1) || model;
        }
      } else model = remembered;
    }
    const choices = reasoningChoicesForBackend(backend, defaultsSource, { provider: providerChoice, model });
    const effort = String(defaults.reasoning_effort || "").toLowerCase();
    return { backend, providerChoice, model, providerAbsent,
      reasoningEffort: choices.includes(effort) ? effort : choices[0] ?? (backend === "oar" ? "" : "high"),
      fast: !!defaults.supports_fast && defaults.service_tier === "fast", tmux: defaults.supports_tmux !== false && !!tmuxAvailable,
      ...(backend === "oar" ? { oarRuntime: loadRememberedOarRuntime(defaultsSource) } : {}) };
  }
  const NO_PROVIDER_MODEL_PREFIX = "__codoxear_no_provider__:";

  function lastProviderKey(backend, defaultsSource = null) {
    return `codoxear.newSessionProvider.${normalizeAgentBackendName(backend, defaultsSource)}`;
  }

  function lastProviderModelKey(backend, defaultsSource = null) {
    return `codoxear.newSessionProviderModel.${normalizeAgentBackendName(backend, defaultsSource)}`;
  }

  function loadRememberedBackendChoice(defaultsSource = null) {
    const value = String(storageGetItem(LAST_BACKEND_KEY) || "").trim();
    return value ? normalizeAgentBackendName(value, defaultsSource) : "";
  }

  function rememberBackendChoice(backend, defaultsSource = null) {
    storageSetItem(LAST_BACKEND_KEY, normalizeAgentBackendName(backend, defaultsSource));
  }

  function loadRememberedProviderChoice(backend, defaultsSource = null) {
    return String(storageGetItem(lastProviderKey(backend, defaultsSource)) || "").trim();
  }

  function rememberProviderChoice(backend, provider, defaultsSource = null) {
    const value = String(provider || "").trim();
    if (value) storageSetItem(lastProviderKey(backend, defaultsSource), value);
    else storageRemoveItem(lastProviderKey(backend, defaultsSource));
  }

  function loadRememberedProviderModelChoice(backend, defaultsSource = null) {
    return String(storageGetItem(lastProviderModelKey(backend, defaultsSource)) || "").trim();
  }

  function rememberedProviderModelAbsentChoice(value) {
    const raw = String(value || "").trim();
    if (!raw.startsWith(NO_PROVIDER_MODEL_PREFIX)) return null;
    const model = raw.slice(NO_PROVIDER_MODEL_PREFIX.length).trim() || "default";
    return { providerChoice: "", model, providerError: "", providerAbsent: true };
  }

  function rememberProviderModelChoice(backend, provider, model, { providerAbsent = false, defaultsSource = null } = {}) {
    const providerValue = String(provider || "").trim();
    const modelValue = String(model || "").trim() || (backend === "oar" ? "" : "default");
    const value = providerAbsent ? `${NO_PROVIDER_MODEL_PREFIX}${modelValue}` : providerValue ? `${providerValue}/${modelValue}` : modelValue;
    if (value) storageSetItem(lastProviderModelKey(backend, defaultsSource), value);
    else storageRemoveItem(lastProviderModelKey(backend, defaultsSource));
  }

  const FALLBACK_BACKENDS = [
    { name: "pi", display_name: "Pi", logo_path: "/static/logos/pi.svg" },
    { name: "codex", display_name: "Codex", logo_path: "/static/logos/codex.svg" },
    { name: "cc", display_name: "Claude", logo_path: "/static/logos/cc.svg" },
  ];

  function backendMetadata(defaultsSource = null) {
    const metadata = defaultsSource && defaultsSource.backend_metadata;
    return Array.isArray(metadata) && metadata.length ? metadata : FALLBACK_BACKENDS;
  }

  function normalizeAgentBackendName(value, defaultsSource = null) {
    const raw = String(value || "").trim().toLowerCase();
    const canonical = raw === "claude" || raw === "claude-code" ? "cc" : raw;
    return backendMetadata(defaultsSource).some((item) => item.name === canonical) ? canonical : "codex";
  }

  function agentBackendDisplayName(value, defaultsSource = null) {
    const backend = normalizeAgentBackendName(value, defaultsSource);
    return backendMetadata(defaultsSource).find((item) => item.name === backend)?.display_name || "Codex";
  }

  function versionedStaticAssetPath(path) {
    const version = String(window.CODOXEAR_ASSET_VERSION || "").trim();
    if (!version) return path;
    const separator = String(path).includes("?") ? "&" : "?";
    return `${path}${separator}v=${encodeURIComponent(version)}`;
  }

  function agentBackendLogoPath(value, defaultsSource = null) {
    const backend = normalizeAgentBackendName(value, defaultsSource);
    const path = backendMetadata(defaultsSource).find((item) => item.name === backend)?.logo_path || `/static/logos/${backend}.svg`;
    return resolveAppUrl(versionedStaticAssetPath(path));
  }

  function sessionAgentBackend(s, defaultsSource = null) {
    if (!s || typeof s !== "object") return "codex";
    return normalizeAgentBackendName(s.agent_backend, defaultsSource);
  }

  function legacyCodexLaunchDefaults(seed = {}) {
    const raw = seed && typeof seed === "object" ? seed : {};
    const modelProviders = Array.isArray(raw.model_providers) ? raw.model_providers.slice() : ["chatgpt", "openai-api"];
    if (!modelProviders.includes("chatgpt")) modelProviders.unshift("chatgpt");
    if (!modelProviders.includes("openai-api")) modelProviders.splice(Math.min(1, modelProviders.length), 0, "openai-api");
    return {
      agent_backend: "codex",
      model_provider: typeof raw.model_provider === "string" ? raw.model_provider : "openai",
      preferred_auth_method: typeof raw.preferred_auth_method === "string" ? raw.preferred_auth_method : "chatgpt",
      provider_choice: typeof raw.provider_choice === "string" ? raw.provider_choice : "chatgpt",
      provider_choices: modelProviders,
      model: typeof raw.model === "string" ? raw.model : null,
      models: Array.isArray(raw.models) ? raw.models.slice() : [],
      model_providers: modelProviders,
      provider_models: raw.provider_models && typeof raw.provider_models === "object" ? raw.provider_models : null,
      reasoning_effort: typeof raw.reasoning_effort === "string" ? raw.reasoning_effort : "high",
      reasoning_efforts: Array.isArray(raw.reasoning_efforts) ? raw.reasoning_efforts.slice() : ["xhigh", "high", "medium", "low"],
      service_tier: typeof raw.service_tier === "string" ? raw.service_tier : "flex",
      supports_fast: raw.supports_fast !== false,
    };
  }

  function emptyPiLaunchDefaults(seed = {}) {
    const raw = seed && typeof seed === "object" ? seed : {};
    const providerChoices = Array.isArray(raw.provider_choices) ? raw.provider_choices.slice() : [];
    const modelChoices = Array.isArray(raw.models) ? raw.models.slice() : [];
    return {
      agent_backend: "pi",
      model_provider: typeof raw.model_provider === "string" ? raw.model_provider : null,
      preferred_auth_method: null,
      provider_choice: typeof raw.provider_choice === "string" ? raw.provider_choice : null,
      provider_choices: providerChoices,
      model: typeof raw.model === "string" ? raw.model : null,
      models: modelChoices,
      provider_models: raw.provider_models && typeof raw.provider_models === "object" ? raw.provider_models : null,
      reasoning_effort: typeof raw.reasoning_effort === "string" ? raw.reasoning_effort : "high",
      reasoning_efforts: Array.isArray(raw.reasoning_efforts) ? raw.reasoning_efforts.slice() : ["off", "minimal", "low", "medium", "high", "xhigh", "max"],
      reasoning_efforts_by_model: raw.reasoning_efforts_by_model && typeof raw.reasoning_efforts_by_model === "object" ? raw.reasoning_efforts_by_model : {},
      service_tier: null,
      supports_fast: false,
    };
  }

  function emptyCcLaunchDefaults(seed = {}) {
    const raw = seed && typeof seed === "object" ? seed : {};
    const modelChoices = Array.isArray(raw.models) ? raw.models.slice() : [];
    return {
      agent_backend: "cc",
      model_provider: null,
      preferred_auth_method: null,
      provider_choice: null,
      provider_choices: [],
      model: typeof raw.model === "string" ? raw.model : null,
      models: modelChoices,
      reasoning_effort: typeof raw.reasoning_effort === "string" ? raw.reasoning_effort : "medium",
      reasoning_efforts: Array.isArray(raw.reasoning_efforts) ? raw.reasoning_efforts.slice() : ["low", "medium", "high", "xhigh", "max", "auto"],
      reasoning_efforts_by_model: raw.reasoning_efforts_by_model && typeof raw.reasoning_efforts_by_model === "object" ? raw.reasoning_efforts_by_model : {},
      service_tier: null,
      supports_fast: false,
    };
  }

  function defaultsForAgentBackend(backend, defaultsSource = null) {
    const normalized = normalizeAgentBackendName(backend, defaultsSource);
    const raw = defaultsSource && typeof defaultsSource === "object" ? defaultsSource : {};
    if (raw.backends && typeof raw.backends === "object") {
      const item = raw.backends[normalized];
      if (item && typeof item === "object") {
        if (normalized === "pi") return emptyPiLaunchDefaults(item);
        if (normalized === "cc") return emptyCcLaunchDefaults(item);
        if (normalized === "codex") return legacyCodexLaunchDefaults(item);
        return item;
      }
    }
    if (normalized === "pi") return emptyPiLaunchDefaults();
    if (normalized === "cc") return emptyCcLaunchDefaults();
    return legacyCodexLaunchDefaults(raw);
  }

  function providerChoicesForBackend(backend, defaultsSource = null) {
    const defaults = defaultsForAgentBackend(backend, defaultsSource);
    const out = [];
    for (const value of Array.isArray(defaults.provider_choices) ? defaults.provider_choices : []) {
      if (typeof value !== "string") continue;
      const trimmed = value.trim();
      if (!trimmed || out.includes(trimmed)) continue;
      out.push(trimmed);
    }
    return out;
  }

  function reasoningChoicesForBackend(backend, defaultsSource = null, { provider = null, model = null } = {}) {
    const defaults = defaultsForAgentBackend(backend, defaultsSource);
    let rawChoices = Array.isArray(defaults.reasoning_efforts) ? defaults.reasoning_efforts : [];
    if (backend === "oar" && !rawChoices.length) rawChoices = ["low", "medium", "high", "xhigh"];
    const map = defaults.reasoning_efforts_by_model && typeof defaults.reasoning_efforts_by_model === "object" ? defaults.reasoning_efforts_by_model : null;
    const modelName = typeof model === "string" ? model.trim() : "";
    const providerName = typeof provider === "string" ? provider.trim() : "";
    if (map && modelName) {
      const providerKey = providerName ? `${providerName}/${modelName}` : "";
      if (providerKey && Array.isArray(map[providerKey])) rawChoices = map[providerKey];
      else if (!providerName && Array.isArray(map[modelName])) rawChoices = map[modelName];
    }
    const out = backend === "oar" ? [""] : [];
    for (const value of rawChoices) {
      if (typeof value !== "string") continue;
      const trimmed = value.trim().toLowerCase();
      if (!trimmed || out.includes(trimmed)) continue;
      out.push(trimmed);
    }
    return out;
  }

  function backendSupportsFast(backend, defaultsSource = null) {
    return !!defaultsForAgentBackend(backend, defaultsSource).supports_fast;
  }

  function providerChoiceToSettings(choice, agentBackend = "codex", defaultsSource = null) {
    const backend = normalizeAgentBackendName(agentBackend, defaultsSource);
    const rawChoice = String(choice || "").trim();
    if (backend === "pi") return { model_provider: rawChoice || null, preferred_auth_method: null };
    if (backend === "cc" || backend === "oar") return { model_provider: null, preferred_auth_method: null };
    const codexChoice = rawChoice || "chatgpt";
    if (codexChoice === "chatgpt") return { model_provider: "openai", preferred_auth_method: "chatgpt" };
    if (codexChoice === "openai-api") return { model_provider: "openai", preferred_auth_method: "apikey" };
    return { model_provider: codexChoice, preferred_auth_method: "apikey" };
  }

  function sessionProviderChoice(s, defaultsSource = null) {
    if (!s || typeof s !== "object") return "chatgpt";
    const backend = sessionAgentBackend(s, defaultsSource);
    const provider = typeof s.model_provider === "string" ? s.model_provider.trim() : "";
    if (backend === "pi") return provider;
    if (backend === "cc" || backend === "oar") return "";
    const explicit = typeof s.provider_choice === "string" ? s.provider_choice.trim() : "";
    if (explicit) return explicit;
    const auth = typeof s.preferred_auth_method === "string" ? s.preferred_auth_method.trim() : "";
    if (provider === "openai") return auth === "chatgpt" ? "chatgpt" : "openai-api";
    return provider || "chatgpt";
  }

  function modelOptionMatches(option, query) {
    const text = String(option && option.searchText ? option.searchText : option && option.model ? option.model : "").toLowerCase();
    if (!query) return true;
    return text === query || text.startsWith(query) || text.includes(query);
  }

  function providerModelDisplay(model, providerChoice = "", { hasProviderChoices = false, allowCustomProvider = false } = {}) {
    const cleanModel = String(model || "").trim() || "default";
    const cleanProvider = String(providerChoice || "").trim();
    if ((hasProviderChoices || allowCustomProvider) && cleanProvider) return `${cleanProvider}/${cleanModel}`;
    return cleanModel;
  }

  function redactedLaunchErrorText(value) {
    let text = String(value || "").trim();
    if (!text) return "";
    const sensitiveKey = "[A-Z0-9_.-]*(?:TOKEN|SECRET|KEY|PASSWORD|CREDENTIAL|AUTH)[A-Z0-9_.-]*";
    const secretValue = "(?:(?:Bearer|Basic)\\s+[A-Za-z0-9._~+/=-]+|\\\"[^\\\"]*(?:\\\"|$)|'[^']*(?:'|$)|[^\\s\\\"',;}\\[\\]]+)";
    text = text.replace(new RegExp(`\\b(${sensitiveKey})\\s*=\\s*${secretValue}`, "gi"), "$1=[redacted]");
    text = text.replace(new RegExp(`(^|[^A-Z0-9_.-])([\\\"']?${sensitiveKey}[\\\"']?\\s*:\\s*)${secretValue}`, "gi"), "$1$2[redacted]");
    text = text.replace(new RegExp(`(^|[^A-Z0-9_.-])([\\\"']?${sensitiveKey}[\\\"']?\\s*[:=]\\s*)\\[redacted\\]\\s+[A-Za-z0-9._~+/=-]{12,}(?=$|[\\s,;}\\]])`, "gi"), "$1$2[redacted]");
    text = text.replace(/\b(Bearer|Basic)\s+[A-Za-z0-9._~+\/-]+=*/gi, "$1 [redacted]");
    text = text.replace(/\b(sk-[A-Za-z0-9_-]{12,}|xox[baprs]-[A-Za-z0-9-]{12,})\b/g, "[redacted-token]");
    return text;
  }

export { oarRuntimeChoices, resolveOarRuntime, loadRememberedOarRuntime, rememberOarRuntime, oarRuntimeDisplayName, loadLastLaunch, rememberLastLaunch, lastProviderKey, lastProviderModelKey, loadRememberedBackendChoice, rememberBackendChoice, loadRememberedProviderChoice, rememberProviderChoice, loadRememberedProviderModelChoice, rememberedProviderModelAbsentChoice, rememberProviderModelChoice, backendMetadata, normalizeAgentBackendName, agentBackendDisplayName, agentBackendLogoPath, sessionAgentBackend, legacyCodexLaunchDefaults, emptyPiLaunchDefaults, emptyCcLaunchDefaults, defaultsForAgentBackend, providerChoicesForBackend, reasoningChoicesForBackend, backendSupportsFast, providerChoiceToSettings, sessionProviderChoice, modelOptionMatches, providerModelDisplay, redactedLaunchErrorText };
