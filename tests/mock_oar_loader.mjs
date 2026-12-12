// Test-only import interception. Never load the real OAR package or launch agy.
export async function resolve(specifier, context, nextResolve) {
  const ids = ['antigravity', 'claude', 'codex', 'codebuddy', 'dsh', 'grok', 'kimi', 'opencode', 'qoder', 'qwen'];
  const id = ids.find(id => specifier === `@botiverse/oar/runtimes/${id}`);
  if (id) {
    return { url: new URL(`./mock_oar_runtime.mjs?runtime=${id}`, import.meta.url).href, shortCircuit: true };
  }
  if (specifier.startsWith('@botiverse/oar')) throw new Error(`Forbidden OAR import in deterministic test: ${specifier}`);
  return nextResolve(specifier, context);
}
