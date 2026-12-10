// Test-only import interception. Never load the real OAR package or launch agy.
export async function resolve(specifier, context, nextResolve) {
  if (specifier === '@botiverse/oar/runtimes/antigravity') {
    return { url: new URL('./mock_oar_runtime.mjs', import.meta.url).href, shortCircuit: true };
  }
  if (specifier.startsWith('@botiverse/oar')) throw new Error(`Forbidden OAR import in deterministic test: ${specifier}`);
  return nextResolve(specifier, context);
}
