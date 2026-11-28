

  function requireFunction(value, name) {
    if (typeof value !== "function") throw new TypeError(`file viewer dependency missing: ${name}`);
    return value;
  }

  function requireStatusNode(value) {
    if (!value || typeof value.replaceChildren !== "function") throw new TypeError("file viewer dependency missing: fileStatus");
    return value;
  }

  function requireEditButtonNode(value) {
    if (!value || !value.classList || typeof value.classList.toggle !== "function" || typeof value.setAttribute !== "function") {
      throw new TypeError("file viewer dependency missing: fileEditButton");
    }
    return value;
  }

  const BROWSER_SAFE_VIDEO_TYPES = new Set(["video/mp4", "video/webm", "video/ogg"]);
  const FILE_EDITOR_UNAVAILABLE_MESSAGE = "Editing is unavailable because the code editor failed to load. Read-only preview remains available.";

  function bindFileTouchPress(button, handler, options = {}) {
    if (!button || typeof button.addEventListener !== "function" || typeof handler !== "function") return false;
    const nowMs = typeof options.nowMs === "function" ? options.nowMs : () => Date.now();
    let suppressClickUntil = 0;
    let sawPointerTouchAt = 0;
    const run = (event) => {
      if (event) {
        event.preventDefault();
        event.stopPropagation();
      }
      suppressClickUntil = nowMs() + 700;
      handler();
    };
    button.addEventListener("pointerdown", (event) => {
      if (event && event.pointerType === "touch") sawPointerTouchAt = nowMs();
      run(event);
    });
    button.addEventListener(
      "touchstart",
      (event) => {
        if (nowMs() - sawPointerTouchAt < 700) {
          event.preventDefault();
          event.stopPropagation();
          return;
        }
        run(event);
      },
      { passive: false }
    );
    button.addEventListener("click", (event) => {
      if (nowMs() < suppressClickUntil) {
        event.preventDefault();
        event.stopPropagation();
        return;
      }
      run(event);
    });
    return true;
  }

  function bindFileTouchClick(button, handler) {
    if (!button || typeof button.addEventListener !== "function" || typeof handler !== "function") return false;
    button.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      handler();
    });
    return true;
  }

  function requireStyledNode(value, name) {
    if (!value || !value.style) throw new TypeError(`file viewer dependency missing: ${name}`);
    return value;
  }

  function requireRenderHostNode(value, name) {
    if (!value || !("innerHTML" in value) || typeof value.appendChild !== "function") {
      throw new TypeError(`file viewer dependency missing: ${name}`);
    }
    return value;
  }

  function requirePasteInput(value) {
    if (!value || !("value" in value)) throw new TypeError("file viewer dependency missing: filePasteInput");
    return value;
  }

  function requireVideoNode(value) {
    if (!value || !value.style || typeof value.removeAttribute !== "function" || typeof value.load !== "function") {
      throw new TypeError("file viewer dependency missing: fileVideo");
    }
    return value;
  }

  function requireImageNode(value) {
    if (!value || !value.style || typeof value.removeAttribute !== "function") {
      throw new TypeError("file viewer dependency missing: fileImage");
    }
    return value;
  }

  function requireToggleClassNode(value, name) {
    if (!value || !value.classList || typeof value.classList.toggle !== "function") {
      throw new TypeError(`file viewer dependency missing: ${name}`);
    }
    return value;
  }

  function requireModeControlButton(value, name) {
    if (
      !value ||
      !value.classList ||
      typeof value.classList.toggle !== "function" ||
      !value.style ||
      typeof value.setAttribute !== "function" ||
      !("disabled" in value)
    ) {
      throw new TypeError(`file viewer dependency missing: ${name}`);
    }
    return value;
  }

  function requireModalHostNode(value, name) {
    if (!value || typeof value.setAttribute !== "function" || typeof value.removeAttribute !== "function") {
      throw new TypeError(`file viewer dependency missing: ${name}`);
    }
    return value;
  }

  function requireTextNode(value, name) {
    if (!value || !("textContent" in value)) throw new TypeError(`file viewer dependency missing: ${name}`);
    return value;
  }

  function requireUnsavedButtonNode(value, name) {
    if (!value || !("hidden" in value) || !("disabled" in value) || !("textContent" in value)) {
      throw new TypeError(`file viewer dependency missing: ${name}`);
    }
    return value;
  }


  function createFilePdfRenderRuntime(options = {}) {
    const host = requireRenderHostNode(options.host, "filePdfHost");
    const el = requireFunction(options.el, "el");
    const ensurePdfJs = requireFunction(options.ensurePdfJs, "ensurePdfJs");
    const fetchPreview = requireFunction(options.fetchPreview, "fetchPreview");
    const retryFileOpen = requireFunction(options.retryFileOpen, "retryFileOpen");
    const handleAuthLoss = requireFunction(options.handleAuthLoss, "handleAuthLoss");
    const createCanvas = requireFunction(options.createCanvas, "createCanvas");
    const devicePixelRatio = requireFunction(options.devicePixelRatio, "devicePixelRatio");
    const disposeFileEditor = requireFunction(options.disposeFileEditor, "disposeFileEditor");
    const disposePdfRender = requireFunction(options.disposePdfRender, "disposePdfRender");
    const clearFileMedia = requireFunction(options.clearFileMedia, "clearFileMedia");
    const setFileRenderSurface = requireFunction(options.setFileRenderSurface, "setFileRenderSurface");
    const renderDownloadFallback = requireFunction(options.renderDownloadFallback, "renderDownloadFallback");
    const isCurrentFileOpenRequest = requireFunction(options.isCurrentFileOpenRequest, "isCurrentFileOpenRequest");
    const setActivePdfRenderState = requireFunction(options.setActivePdfRenderState, "setActivePdfRenderState");
    const isActivePdfRenderState = requireFunction(options.isActivePdfRenderState, "isActivePdfRenderState");
    const updateFileTouchToolbar = requireFunction(options.updateFileTouchToolbar, "updateFileTouchToolbar");
    const { IntersectionObserverCtor, onPageTextReady } = options;
    let ensureCurrentPage = () => Promise.resolve(null);

    function preparePdfSurface(rel) {
      disposeFileEditor();
      disposePdfRender();
      clearFileMedia();
      host.innerHTML = "";
      setFileRenderSurface("diff");
      host.scrollTop = 0;
      const container = el("div", { class: "filePdfPages", role: "document", "aria-label": `${rel} PDF preview` });
      host.appendChild(container);
      return container;
    }

    function renderPageIntoSlot(state, pdfjs, firstPage, fitWidth, slot) {
      const pageNumber = Number(slot.dataset.pageNumber);
      if (state.rendered.has(pageNumber)) return Promise.resolve(slot);
      if (state.rendering.has(pageNumber)) return state.rendering.get(pageNumber);
      const promise = renderPage(state, pdfjs, firstPage, fitWidth, slot, pageNumber)
        .finally(() => state.rendering.delete(pageNumber));
      state.rendering.set(pageNumber, promise);
      return promise;
    }

    async function renderPage(state, pdfjs, firstPage, fitWidth, slot, pageNumber) {
      const { pdf, request } = state;
      slot.classList.add("rendering");
      try {
        const page = pageNumber === 1 ? firstPage : await pdf.getPage(pageNumber);
        if (!isActivePdfRenderState(state) || !isCurrentFileOpenRequest(request)) return;
        const unit = page.getViewport({ scale: 1 });
        const viewport = page.getViewport({ scale: fitWidth / Math.max(1, unit.width) });
        const outputScale = devicePixelRatio() || 1;
        const canvas = createCanvas();
        const context = canvas.getContext("2d", { alpha: false });
        if (!context) throw new Error("PDF canvas unavailable");
        canvas.width = Math.floor(viewport.width * outputScale);
        canvas.height = Math.floor(viewport.height * outputScale);
        canvas.style.width = `${Math.floor(viewport.width)}px`;
        canvas.style.height = `${Math.floor(viewport.height)}px`;
        const transform = outputScale !== 1 ? [outputScale, 0, 0, outputScale, 0, 0] : null;
        const task = page.render({
          canvasContext: context,
          viewport,
          transform,
          background: "rgb(255, 255, 255)",
        });
        state.renderTasks.add(task);
        try { await task.promise; } finally { state.renderTasks.delete(task); }
        if (!isActivePdfRenderState(state) || !isCurrentFileOpenRequest(request)) return;
        slot.style.width = canvas.style.width;
        slot.style.minHeight = canvas.style.height;
        slot.replaceChildren(canvas);
        slot.classList.remove("rendering");
        // The text layer shares the page, scale, and lifecycle of the canvas;
        // the review projection never reopens the PDF or races its lazy loader.
        if (typeof pdfjs.renderTextLayer === "function" && typeof page.streamTextContent === "function") {
          const layer = el("div", { class: "filePdfTextLayer textLayer" });
          layer.style.setProperty("--scale-factor", String(viewport.scale));
          slot.appendChild(layer);
          let textTask;
          try {
            textTask = pdfjs.renderTextLayer({ textContentSource: page.streamTextContent(), container: layer, viewport });
            state.renderTasks.add(textTask);
            await textTask.promise;
          } catch (error) {
            layer.remove();
            if (isActivePdfRenderState(state) && isCurrentFileOpenRequest(request)) {
              console.warn(`PDF page ${pageNumber} text layer unavailable`, error);
            }
          } finally {
            if (textTask) state.renderTasks.delete(textTask);
          }
        }
        if (!isActivePdfRenderState(state) || !isCurrentFileOpenRequest(request)) return null;
        state.rendered.add(pageNumber);
        onPageTextReady?.();
        return slot;
      } catch (e) {
        if (e && e.name === "RenderingCancelledException") return;
        if (!isActivePdfRenderState(state) || !isCurrentFileOpenRequest(request)) return;
        slot.textContent = `Page ${pageNumber} failed to render: ${e && e.message ? e.message : "PDF renderer unavailable"}. Use Download for the original file.`;
        slot.classList.add("failed");
      }
      return null;
    }

    function documentPreviewError(stage, message) {
      const error = new Error(message);
      error.documentPreviewStage = stage;
      return error;
    }

    function documentPreviewFailure(error) {
      const message = error && error.message ? error.message : "PDF renderer unavailable";
      const stage = error && error.documentPreviewStage;
      if (stage === "transport") return Object.freeze({ title: "Preview request failed", message });
      if (stage === "conversion") return Object.freeze({ title: "Document conversion failed", message });
      if (stage === "auth") return Object.freeze({ title: "Authentication required", message });
      return Object.freeze({ title: "PDF renderer failed", message });
    }

    // Conversion is demanded only by an opened preview. A one-byte Range
    // request waits for the derivative and exposes the server's JSON failure
    // reason before PDF.js (which otherwise reports only an HTTP status).
    async function prepareDocumentPreview(url, request) {
      let response;
      try {
        response = await fetchPreview(url, { headers: { Range: "bytes=0-0" }, credentials: "same-origin", signal: request.signal });
      } catch (error) {
        if (error && error.name === "AbortError") throw error;
        throw documentPreviewError("transport", error && error.message ? error.message : "network request failed");
      }
      if (response.status === 401) {
        handleAuthLoss();
        throw documentPreviewError("auth", "authentication required");
      }
      if (!response.ok) {
        let detail = "";
        try {
          const body = await response.json();
          if (body && typeof body.error === "string") detail = body.error;
        } catch (_) {}
        throw documentPreviewError("conversion", detail || `Document preview failed (${response.status})`);
      }
      // A server ignoring Range must not make us buffer a whole PDF twice.
      if (response.body) await response.body.cancel();
    }

    async function render(rel, url, request, { downloadUrl = url, prepareDocument = false } = {}) {
      if (!isCurrentFileOpenRequest(request)) return false;
      ensureCurrentPage = () => Promise.resolve(null);
      const container = preparePdfSurface(rel);
      try {
        if (prepareDocument) container.textContent = "Preparing document preview…";
        if (!url) throw new Error("Document preview URL unavailable");
        if (typeof IntersectionObserverCtor !== "function") throw new Error("PDF lazy renderer unavailable");
        const pdfjs = await ensurePdfJs();
        if (!isCurrentFileOpenRequest(request)) return false;
        if (prepareDocument) await prepareDocumentPreview(url, request);
        if (!isCurrentFileOpenRequest(request)) return false;
        const loadingTask = pdfjs.getDocument({ url, withCredentials: true });
        const state = {
          request,
          loadingTask,
          observer: null,
          renderTasks: new Set(),
          rendered: new Set(),
          rendering: new Map(),
          pdf: null,
        };
        setActivePdfRenderState(state);
        const pdf = await loadingTask.promise;
        if (!isActivePdfRenderState(state) || !isCurrentFileOpenRequest(request)) return false;
        state.pdf = pdf;
        const firstPage = await pdf.getPage(1);
        if (!isActivePdfRenderState(state) || !isCurrentFileOpenRequest(request)) return false;
        const unitViewport = firstPage.getViewport({ scale: 1 });
        const maxWidth = Math.max(1, container.clientWidth - 32);
        const scale = maxWidth / Math.max(1, unitViewport.width);
        const pageWidth = Math.floor(unitViewport.width * scale);
        const pageHeight = Math.floor(unitViewport.height * scale);
        container.textContent = "";
        for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber += 1) {
          const slot = el("div", {
            class: "filePdfPage",
            "data-page-number": String(pageNumber),
            style: `width: ${pageWidth}px; min-height: ${pageHeight}px;`,
          }, [
            el("span", { class: "filePdfPageLabel", text: `Page ${pageNumber}` }),
          ]);
          container.appendChild(slot);
        }
        const slots = Array.from(container.querySelectorAll(".filePdfPage"));
        ensureCurrentPage = pageNumber => {
          const slot = slots[pageNumber - 1];
          if (!slot || !isActivePdfRenderState(state) || !isCurrentFileOpenRequest(request)) return Promise.resolve(null);
          return renderPageIntoSlot(state, pdfjs, firstPage, maxWidth, slot);
        };
        state.observer = new IntersectionObserverCtor(
          (entries) => {
            for (const entry of entries) {
              if (entry.isIntersecting) void renderPageIntoSlot(state, pdfjs, firstPage, maxWidth, entry.target);
            }
          },
          { root: host, rootMargin: "900px 0px" }
        );
        slots.forEach((slot) => state.observer.observe(slot));
        updateFileTouchToolbar();
        return true;
      } catch (e) {
        if (!isCurrentFileOpenRequest(request) || (e && e.name === "AbortError")) return false;
        const reason = e && e.message ? e.message : "PDF renderer unavailable";
        // The derivative URL is never a download target for an Office source.
        // This boundary also covers PDF.js loading/getPage failures, which used
        // to escape with an empty surface and reset the active file state.
        disposePdfRender();
        if (!prepareDocument) {
          renderDownloadFallback(rel, downloadUrl, reason);
          return Object.freeze({ error: reason });
        }
        const failure = documentPreviewFailure(e);
        renderDownloadFallback(rel, downloadUrl, failure.message, {
          title: failure.title,
          onRetry: async () => {
            // The old request is only a capability to retry while it still owns
            // the surface. The normal open flow mints a fresh request and
            // abort identity, so this can never resurrect a superseded file.
            if (!isCurrentFileOpenRequest(request)) return false;
            return await retryFileOpen(request);
          },
        });
        return Object.freeze({ error: `${failure.title}: ${failure.message}` });
      }
    }

    return Object.freeze({ render, ensurePage: pageNumber => ensureCurrentPage(pageNumber) });
  }

export { createFilePdfRenderRuntime };
