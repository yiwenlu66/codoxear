
  function isModalTargetOpen(node) {
    if (!node) return false;
    if (typeof HTMLDialogElement !== "undefined" && node instanceof HTMLDialogElement && node.open) return true;
    return !!(node.style && node.style.display && node.style.display !== "none");
  }

  function syncModalIsolation(app, targets) {
    const active = Array.isArray(targets) && targets.some(isModalTargetOpen);
    app.toggleAttribute("inert", active);
    if (active) app.setAttribute("aria-hidden", "true");
    else app.removeAttribute("aria-hidden");
    return active;
  }

  function restoreModalFocus(target, isStillOpen, requestFrame = requestAnimationFrame) {
    if (!target || !target.isConnected || typeof target.focus !== "function") return;
    if (typeof target.disabled === "boolean" && target.disabled) return;
    requestFrame(() => {
      if (typeof isStillOpen === "function" && isStillOpen()) return;
      try {
        target.focus({ preventScroll: true });
      } catch {}
    });
  }

  // Modal-open focus contract: an opened modal focuses either its surface
  // (the common case) or its designated default control — the confirmation
  // and unsaved-changes dialogs focus Cancel/Save so Enter resolves them.
  // Ring visibility is not decided per dialog or by the browser's
  // :focus-visible heuristic (script focus with no prior focus match painted
  // phantom rings on WebKit); it is owned by the single input-modality writer
  // below. CSS keys the ring on <html data-input-modality>, so a
  // script-focused control rings exactly when the user is interacting by
  // keyboard. Surfaces keep tabindex=-1 and the CSS no-ring rule for
  // [tabindex="-1"], so they never ring.
  function focusModalSurface(viewer, requestFrame = requestAnimationFrame) {
    requestFrame(() => {
      if (!isModalTargetOpen(viewer)) return;
      try {
        viewer.focus({ preventScroll: true });
      } catch {}
    });
  }

  function requireFunction(value, name) {
    if (typeof value !== "function") throw new TypeError(`modal dependency missing: ${name}`);
    return value;
  }

  function requireNode(value, name) {
    if (!value || typeof value !== "object" || !value.style) throw new TypeError(`modal dependency missing: ${name}`);
    return value;
  }

  // One explicit writer for the interaction modality that focus-ring CSS
  // keys on. The browser decides :focus-visible for script-driven focus from
  // an internal heuristic (prior interaction modality), which made the same
  // dialog ring or not ring depending on how it was opened — a
  // state-authority violation with two writers. This controller is the sole
  // writer of <html data-input-modality>: any capture-phase keydown records
  // "keyboard", any pointerdown records "pointer" (pointerdown covers mouse,
  // touch, and pen), and the initial value is "pointer" so nothing rings
  // until the keyboard is actually used. Listeners register through the
  // composition's cleanup-tracked addAppEvent, so the beforeunload
  // full-teardown invariant holds.
  function createInputModalityController(options = {}) {
    if (!options || typeof options !== "object") throw new TypeError("input modality dependency missing: options");
    const documentTarget = options.documentTarget;
    if (!documentTarget || typeof documentTarget !== "object") throw new TypeError("input modality dependency missing: documentTarget");
    const rootElement = requireNode(options.rootElement, "rootElement");
    const addAppEvent = requireFunction(options.addAppEvent, "addAppEvent");
    let modality = "pointer";
    function writeModality(value) {
      modality = value;
      rootElement.setAttribute("data-input-modality", value);
    }
    writeModality(modality);
    addAppEvent(documentTarget, "keydown", () => writeModality("keyboard"), { capture: true });
    addAppEvent(documentTarget, "pointerdown", () => writeModality("pointer"), { capture: true });
    return Object.freeze({ modality: () => modality });
  }

  // Named owner for cross-dialog policy and the shared picker button DOM shape.
  // Composition supplies feature-specific close capabilities; this controller
  // decides which transient surfaces close together and when app isolation syncs.
  function createModalPolicyController(options = {}) {
    if (!options || typeof options !== "object") throw new TypeError("modal dependency missing: options");
    const app = requireNode(options.app, "app");
    const modalTargets = requireFunction(options.modalTargets, "modalTargets");
    const closeUnattended = requireFunction(options.closeUnattended, "closeUnattended");
    const isUnattendedOpen = requireFunction(options.isUnattendedOpen, "isUnattendedOpen");
    const closeSearch = requireFunction(options.closeSearch, "closeSearch");
    const isSearchOpen = requireFunction(options.isSearchOpen, "isSearchOpen");
    const isSidebarOpen = requireFunction(options.isSidebarOpen, "isSidebarOpen");
    const closeSidebar = requireFunction(options.closeSidebar, "closeSidebar");
    const closeFilePicker = requireFunction(options.closeFilePicker, "closeFilePicker");
    const closeNewSessionMenus = requireFunction(options.closeNewSessionMenus, "closeNewSessionMenus");
    const closeSessionDependencyMenu = requireFunction(options.closeSessionDependencyMenu, "closeSessionDependencyMenu");
    const el = requireFunction(options.el, "el");
    const iconSvg = requireFunction(options.iconSvg, "iconSvg");

    const visibilityListeners = new Set();

    function isIsolated() {
      const targets = modalTargets();
      return Array.isArray(targets) && targets.some(isModalTargetOpen);
    }

    function subscribeVisibility(listener) {
      requireFunction(listener, "listener");
      visibilityListeners.add(listener);
      return () => visibilityListeners.delete(listener);
    }

    function closeTransientOverlays({ closeSearch: shouldCloseSearch = false } = {}) {
      if (isUnattendedOpen()) closeUnattended();
      if (shouldCloseSearch && isSearchOpen()) closeSearch();
      if (isSidebarOpen()) closeSidebar();
      closeFilePicker();
      closeNewSessionMenus();
      closeSessionDependencyMenu();
    }

    function prepareModalOpen(options = {}) {
      closeTransientOverlays(options);
    }

    function afterModalVisibilityChanged() {
      const active = syncModalIsolation(app, modalTargets());
      for (const listener of Array.from(visibilityListeners)) listener(active);
      return active;
    }

    function setPickerButtonContent(button, primaryText, secondaryText = "", placeholder = false) {
      if (!button) return;
      button.innerHTML = "";
      const textWrap = el("span", { class: `pickerButtonText${placeholder ? " placeholder" : ""}` });
      textWrap.appendChild(el("span", { class: "pickerButtonPrimary", text: String(primaryText || "") }));
      if (secondaryText) textWrap.appendChild(el("span", { class: "pickerButtonSecondary", text: String(secondaryText) }));
      button.appendChild(textWrap);
      button.appendChild(el("span", { class: "pickerButtonChevron", html: iconSvg("chevronDown") }));
    }

    return Object.freeze({
      afterModalVisibilityChanged,
      closeTransientOverlays,
      focusModalSurface,
      isIsolated,
      isModalTargetOpen,
      prepareModalOpen,
      restoreModalFocus,
      setPickerButtonContent,
      subscribeVisibility,
    });
  }

  // Confirmation belongs to the modal domain because it owns a dialog's
  // visibility, promise settlement, initial focus, return focus, and controls.
  function createConfirmationController(options = {}) {
    if (!options || typeof options !== "object") throw new TypeError("confirmation dependency missing: options");
    const backdrop = requireNode(options.backdrop, "backdrop");
    const viewer = requireNode(options.viewer, "viewer");
    const title = requireNode(options.title, "title");
    const message = requireNode(options.message, "message");
    const confirmButton = requireNode(options.confirmButton, "confirmButton");
    const cancelButton = requireNode(options.cancelButton, "cancelButton");
    // Optional third action for a three-way decision (keep something / drop it
    // / do nothing). Absent, the dialog is the two-button confirmation it has
    // always been; when present its label and visibility are written per open.
    const alternateButton = options.alternateButton || null;
    const documentTarget = options.documentTarget;
    const ElementCtor = options.ElementCtor;
    if (!documentTarget || typeof documentTarget !== "object") throw new TypeError("confirmation dependency missing: documentTarget");
    if (typeof ElementCtor !== "function") throw new TypeError("confirmation dependency missing: ElementCtor");
    const requestFrame = requireFunction(options.requestFrame, "requestFrame");
    const prepareModalOpen = requireFunction(options.prepareModalOpen, "prepareModalOpen");
    const afterModalVisibilityChanged = requireFunction(options.afterModalVisibilityChanged, "afterModalVisibilityChanged");
    const addEvent = requireFunction(options.addEvent, "addEvent");

    let pending = null;
    let returnFocusElement = null;

    function normalize(confirmOptions = {}) {
      if (typeof confirmOptions === "string") {
        return { title: "Confirm action", message: confirmOptions, confirmText: "Confirm", cancelText: "Cancel", destructive: false, alternateText: "", alternateDestructive: false };
      }
      const raw = confirmOptions && typeof confirmOptions === "object" ? confirmOptions : {};
      return {
        title: String(raw.title || "Confirm action"),
        message: String(raw.message || ""),
        confirmText: String(raw.confirmText || "Confirm"),
        cancelText: String(raw.cancelText || "Cancel"),
        destructive: Boolean(raw.destructive),
        alternateText: String(raw.alternateText || ""),
        alternateDestructive: Boolean(raw.alternateDestructive),
      };
    }

    function syncAlternate(normalized) {
      if (!alternateButton) return;
      alternateButton.textContent = normalized.alternateText;
      alternateButton.hidden = !normalized.alternateText;
      alternateButton.style.display = normalized.alternateText ? "" : "none";
      alternateButton.classList.toggle("danger", normalized.alternateText !== "" && normalized.alternateDestructive);
    }

    function focusableControls() {
      return [cancelButton, confirmButton, alternateButton].filter(
        (control) => control && !control.disabled && !control.hidden && typeof control.focus === "function",
      );
    }

    function focusInitial({ destructive = false } = {}) {
      requestFrame(() => {
        if (viewer.style.display !== "flex") return;
        const preferred = destructive ? cancelButton : confirmButton;
        const fallback = destructive ? confirmButton : cancelButton;
        const target = preferred && !preferred.disabled ? preferred : fallback && !fallback.disabled ? fallback : null;
        if (!target || typeof target.focus !== "function") return;
        try {
          target.focus({ preventScroll: true });
        } catch {}
      });
    }

    function resolve(result, { restoreFocus = true } = {}) {
      const current = pending;
      const target = returnFocusElement;
      pending = null;
      returnFocusElement = null;
      backdrop.style.display = "none";
      viewer.style.display = "none";
      afterModalVisibilityChanged();
      if (restoreFocus) restoreModalFocus(target, () => viewer.style.display === "flex", requestFrame);
      if (current && !current.settled) {
        current.settled = true;
        current.resolve(result);
      }
    }

    // `present` is the dialog itself: it settles with "confirm" | "alternate" |
    // "cancel". The public surfaces below keep their own contracts on top of it.
    function present(confirmOptions = {}) {
      if (pending) resolve(false, { restoreFocus: false });
      const normalized = normalize(confirmOptions);
      prepareModalOpen();
      title.textContent = normalized.title;
      message.textContent = normalized.message;
      confirmButton.textContent = normalized.confirmText;
      cancelButton.textContent = normalized.cancelText;
      syncAlternate(normalized);
      returnFocusElement = documentTarget.activeElement instanceof ElementCtor ? documentTarget.activeElement : null;
      backdrop.style.display = "block";
      viewer.style.display = "flex";
      afterModalVisibilityChanged();
      focusInitial(normalized);
      if (alternateButton && !alternateBound) {
        alternateBound = true;
        addEvent(alternateButton, "click", () => resolve("alternate"));
      }
      return new Promise((promiseResolve) => {
        pending = { resolve: promiseResolve, settled: false };
      });
    }

    let alternateBound = false;
    addEvent(confirmButton, "click", () => resolve("confirm"));
    addEvent(cancelButton, "click", () => resolve("cancel"));
    addEvent(backdrop, "click", () => resolve("cancel"));

    function resolveBoolean(result, options) {
      resolve(result === true || result === "confirm", options);
    }

    // `confirm` keeps its boolean contract (alternate and cancel both read as
    // false) for every existing caller; `choose` surfaces the three-way result
    // so a decision with three distinct outcomes never abuses a boolean.
    return Object.freeze({
      choose: (confirmOptions = {}) => present(confirmOptions),
      confirm: (confirmOptions = {}) => present(confirmOptions).then((result) => result === "confirm"),
      focusableControls,
      isOpen: () => viewer.style.display === "flex",
      resolve: (result, options) => resolveBoolean(result, options),
    });
  }

  function modalButtonLabel(button) {
    return [button.textContent, button.getAttribute("aria-label")]
      .map((label) => String(label || "").trim().toLowerCase())
      .find(Boolean) || "";
  }

  function modalButtonHint(label, labels) {
    for (let index = 0; index < label.length; index += 1) {
      const candidate = label[index];
      if (!/[a-z0-9]/.test(candidate)) continue;
      if (labels.filter((other) => other[index] === candidate).length === 1) return candidate;
    }
    return "";
  }

  function createModalKeyboardHandler({ modalIsolationTargets, isTextEntryElement: isTextEntry }) {
    return function activateModalButtonForKey(e) {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.isComposing) return false;
      const key = String(e.key || "").toLowerCase();
      if (key.length !== 1 || isTextEntry(e.target)) return false;
      for (const modal of modalIsolationTargets) {
        if (!isModalTargetOpen(modal)) continue;
        const buttons = [...modal.querySelectorAll("button")].filter((button) => !button.disabled && !button.hidden && button.getClientRects().length);
        const labels = buttons.map(modalButtonLabel);
        const button = buttons.find((candidate, index) => modalButtonHint(labels[index], labels) === key);
        if (!button) continue;
        e.preventDefault();
        e.stopPropagation();
        button.click();
        return true;
      }
      return false;
    };
  }

export {
  isModalTargetOpen,
  syncModalIsolation,
  restoreModalFocus,
  focusModalSurface,
  createInputModalityController,
  createModalPolicyController,
  createConfirmationController,
  createModalKeyboardHandler,
};
