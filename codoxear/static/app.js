import { createApplicationController, resolveAppUrl } from "./app_application.js";
import * as CodoxearSW from "./app_sw.js";
import * as CodoxearApi from "./app_api.js";
import * as CodoxearRest from "./app_rest.js";

/* Boot is deliberately small: application composition lives in app_application.js. */
  let rest;
  const controller = createApplicationController({
    windowTarget: window,
    documentTarget: document,
    navigatorTarget: typeof navigator === "undefined" ? undefined : navigator,
    EventSource: typeof EventSource === "function" ? EventSource : null,
    AbortController: typeof AbortController === "function" ? AbortController : null,
    onAppCleanup: () => rest?.stop(),
    onAppAuthenticated: () => { void api("/api/me").then(renderAuthenticated).catch(showPostLoginBootstrapFailure); },
  });
  const { api, renderApp, renderLogin } = controller;
  rest = CodoxearRest.createRestController({
    document, api, isStale: CodoxearApi.apiResponseStale,
    cleanupApp: controller.cleanupActiveApp, renderApp,
    selectSession: controller.selectSession, resetLock: CodoxearApi.resetRestLock, claimLock: CodoxearApi.claimRestLock,
    cacheStorage: typeof caches === "undefined" ? null : caches,
  });
  CodoxearApi.setRestLockHandler((state) => rest.showRest(state));
  function renderAuthenticated(me) {
    if (CodoxearApi.apiResponseStale(me)) {
      const current = CodoxearRest.upcomingWindow(me.rest);
      if (current) { rest.showRest({ ...me.rest, current }, true); return; }
    } else if (me.rest?.phase === "closed") {
      rest.showRest(me.rest); return;
    }
    rest.showApp(me.rest);
  }

  function showPostLoginBootstrapFailure(error) {
    console.error("application bootstrap failed after login", error);
    const target = document.getElementById("root") || document.body;
    const message = error && error.message ? error.message : "unknown error";
    const panel = document.createElement("section");
    panel.setAttribute("data-codoxear-boot-error", "true");
    panel.setAttribute("role", "alert");
    panel.style.cssText = [
      "box-sizing:border-box",
      "min-height:100%",
      "display:flex",
      "align-items:center",
      "justify-content:center",
      "padding:16px",
      "background:#f6f5f1",
      "color:#2f2b26",
      "border:1px solid #2f2b26",
      "font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace",
      "white-space:pre-wrap",
    ].join(";");
    panel.textContent = `Codoxear failed to start\n\n${message}\n\nReload to retry.`;
    target.replaceChildren(panel);
  }

  (async function boot() {
    void CodoxearSW.ensureAppServiceWorker(resolveAppUrl).catch((error) => console.warn("service worker registration failed", error));
    try {
      renderAuthenticated(await api("/api/me"));
    } catch (error) {
      if (error && error.status === 401) {
        renderLogin(async () => {
          try {
            const worker = typeof navigator === "undefined" ? undefined : navigator.serviceWorker;
            if (worker && worker.ready) {
              // Registration can fail or be disabled; login must still settle.
              let timer;
              try {
                await Promise.race([
                  worker.ready,
                  new Promise((resolve) => { timer = window.setTimeout(resolve, 2000); }),
                ]);
              } catch (workerError) {
                console.warn("service worker readiness failed after login", workerError);
              } finally {
                window.clearTimeout(timer);
              }
            }
            renderAuthenticated(await api("/api/me"));
          } catch (bootstrapError) {
            showPostLoginBootstrapFailure(bootstrapError);
          }
        });
        return;
      }
      if (rest.showOfflineIfInWindow?.()) return;
      console.error("boot auth check failed", error);
      const err = document.createElement("pre");
      err.textContent = `error: unable to contact server (${error && error.message ? error.message : "unknown error"})`;
      document.body.innerHTML = "";
      document.body.appendChild(err);
    }
  })();
