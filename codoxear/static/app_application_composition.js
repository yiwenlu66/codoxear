import * as CodoxearChatInteraction from "./app_chat_interaction.js";
import * as CodoxearClipboard from "./app_file_ops.js";
import * as CodoxearConversationCopy from "./app_conversation_copy.js";
import * as CodoxearCodeCopy from "./app_code_copy.js";
import * as CodoxearReviewStore from "./app_review_comments_store.js";
import * as CodoxearReviewSelection from "./app_review_selection.js";
import * as CodoxearReviewFile from "./app_review_file.js";
import * as CodoxearReviewMargin from "./app_review_margin.js";
import * as CodoxearReviewTray from "./app_review_tray.js";
import * as CodoxearDiagnostics from "./app_diagnostics.js";
import * as CodoxearDialogMenu from "./app_dialog_menu.js";
import * as CodoxearFileEditorOps from "./app_file_editor_ops.js";
import * as CodoxearFileOps from "./app_file_ops.js";
import * as CodoxearFilePickerOps from "./app_file_picker_ops.js";
import * as CodoxearFileVim from "./app_file_vim.js";
import * as CodoxearHelp from "./app_help.js";
import * as CodoxearImageViewer from "./app_image_viewer.js";
import * as CodoxearIOSViewport from "./app_ios_viewport.js";
import * as CodoxearMessageHistory from "./app_message_history.js";
import * as CodoxearModal from "./app_modal.js";
import * as CodoxearQueue from "./app_queue.js";
import * as CodoxearQuickSession from "./app_quick_session.js";
import * as CodoxearRest from "./app_rest.js";
import * as CodoxearSendLifecycle from "./app_send_lifecycle.js";
import * as CodoxearSessionLifecycle from "./app_session_lifecycle.js";
import * as CodoxearSessionCatalog from "./app_session_catalog.js";
import * as CodoxearSessionRefresh from "./app_session_refresh.js";
import * as CodoxearSessionSnapshot from "./app_session_snapshot.js";
import * as CodoxearSessionState from "./app_session_state.js";
import * as CodoxearSessionTitle from "./app_session_title.js";
import * as CodoxearSidebarResize from "./app_sidebar_resize.js";
import * as CodoxearTranscriptRender from "./app_transcript_render.js";
import * as CodoxearUnattended from "./app_unattended.js";
import * as CodoxearUnreadAck from "./app_unread_ack.js";
import * as CodoxearUpdate from "./app_update.js";
import * as CodoxearWiring from "./app_wiring.js";


/* Application composition owns shell construction, controller assembly, boot
 * sequencing, polling ticks, and cleanup-registered application listeners. */

  function createEventBindings(options = {}) {
    const addEvent = options.addEvent;
    if (typeof addEvent !== "function") throw new TypeError("event bindings dependency missing: addEvent");

    function on(target, type, handler, listenerOptions) {
      if (!target || typeof handler !== "function") throw new TypeError(`event binding requires ${type} target and handler`);
      return addEvent(target, type, handler, listenerOptions);
    }

    function onClick(target, handler, listenerOptions) {
      return on(target, "click", handler, listenerOptions);
    }

    return Object.freeze({ on, onClick });
  }

  function createToastController(options = {}) {
    function requireToastNode(value, name) {
      if (!value || typeof value !== "object" || !("textContent" in value)) {
        throw new TypeError(`toast dependency missing: ${name}`);
      }
      return value;
    }

    if (!options || typeof options !== "object") throw new TypeError("toast dependency missing: options");
    const toast = requireToastNode(options.toast, "toast");
    const setTimeoutFn = typeof options.setTimeout === "function" ? options.setTimeout : setTimeout;
    const dismissAfterMs = Number.isFinite(options.dismissAfterMs) ? Math.max(0, options.dismissAfterMs) : 2200;

    let generation = 0;
    function show(value) {
      const seq = ++generation;
      toast.classList?.remove('pcToast');
      const text = value ? String(value) : "";
      toast.textContent = text;
      if (!text) return "";
      setTimeoutFn(() => {
        if (generation === seq) toast.textContent = "";
      }, dismissAfterMs);
      return text;
    }

    function showAction(text, label, action) {
      const seq = ++generation;
      toast.textContent = `${text} · `;
      toast.classList.add('pcToast');
      const button = toast.ownerDocument.createElement('button');
      button.type = 'button';
      button.className = 'pcToastUndo';
      button.textContent = label;
      button.onclick = () => {
        if (generation !== seq) return;
        show('');
        action();
      };
      toast.append(button);
      setTimeoutFn(() => { if (generation === seq) show(''); }, 9000);
    }

    return Object.freeze({ show, showAction });
  }

  function createApplicationComposition(deps = {}) {
    const {
      window, document, navigator, HTMLElement, EventSource, AbortController, getComputedStyle,
      requestAnimationFrame, setTimeout, clearTimeout, $, UI_VERSION, ATTACH_UPLOAD_MAX_BYTES,
      isTextEntryElement, updateAppHeightVar,
      codoxearViewport, codoxearDisplay, codoxearVoice, el, codoxearShell, codoxearSessions, codoxearComposer, codoxearComposerHistory, codoxearAttachments, codoxearTopbar,
      codoxearSettings, themeController,
      codoxearMessageFlow, codoxearInterrupt, codoxearDialogMenus,
      codoxearDraftSync, codoxearCommentaryView, codoxearRestate,
      codoxearFileEditMode, codoxearPendingUser, codoxearNavigationPulse,
      codoxearFileTouch, pushPerfSample,
      resolveAppUrl, versionedShellAssetPath, storageGetItem,
      storageSetItem, storageRemoveItem, codoxearLaunch, codoxearNewSession,
      apiResponseNotModified, apiResponseStale, clearApiCache, api, setTransportReporter, fmtTs, fmtBytes, codoxearFileHelpers,
      listFromFilesField, listFromFileRecords, baseName,
      sessionDisplayName, sidebarEffortCode, sidebarModelText, sessionIdFromHash, setSessionHash, sessionLaunchIcon, sessionLaunchFailed,
      sessionLaunchPending, sessionHasUnknownSend, sessionIsOrphanRecovery,
      sessionHasOrphanQueueRecovery, sidebarSessionEntries,
      sidebarRenderSignature, sessionSelectable, diagnosticsProviderDisplay, diagnosticsCopyText, codoxearPolling, codoxearNetwork, copyConversationFailureToast, normalizeAgentBackendName,
      agentBackendDisplayName, agentBackendLogoPath, sessionAgentBackend,
      emptyPiLaunchDefaults, redactedLaunchErrorText, sessionLaunchLabel,
      sessionIsFast, providerChoiceToSettings, sessionProviderChoice, fmtRelativeAge, sessionTitleWithId, stripPathLocationSuffix,
      isTextFileKind, isDiffableFileKind, blockedFileMessage, formatPriorityOffset,
      normalizeDraftFilePath, filePickerSectionLabel,
      duplicateFilePickerPaths, rawByteDuplicatePaths, filePickerIdentityHint, filePickerTitle,
      dataTransferHasFiles, extractFilesFromClipboardData, extractFilesFromDropData, safeAttachmentStem,
      isLikelyHeic, looksLikeImage, b64FromBytes, codoxearFilePicker, codoxearFileViewer,
      codoxearFileEditor, normalizeLineNumber, parseLocalFileRef,
      isPreviewableFilePath, isPreviewableFileKind, markdownPreviewHtml, chatMarkdownHtmlCached, iconSvg,
      cleanupActiveApp, renderLogin, setActiveAppCleanup, clearActiveAppCleanup, onAppCleanup, onAppAuthenticated
    } = deps;
    if (typeof cleanupActiveApp !== "function" || typeof setActiveAppCleanup !== "function" || typeof clearActiveAppCleanup !== "function") {
      throw new Error("Codoxear application runtime requires cleanup lifecycle dependencies");
    }

      let activeSelectSession = null;
      function selectSession(id) {
        return activeSelectSession ? activeSelectSession(id) : Promise.resolve();
      }
      function renderApp() {
            cleanupActiveApp();
	        const root = $("#root");
        const wiring = CodoxearWiring.createWiring();
        const shellDOM = codoxearShell.createShellDOM(wiring.createShellDOMOptions({
          root,
          el,
          iconSvg,
          resolveAppUrl,
          versionedShellAssetPath,
        }));
        const {
          app,
          backdrop,
          sidebarResizer,
          sessionsWrap,
          sidebarEmptyHint,
          chatEmptyState,
          chat,
          chatInner,
          olderWrap,
          olderBtn,
          olderRetryBtn,
          olderError,
          olderErrorText,
          bottomSentinel,
          jumpBtn,
          chatTimeChip,
          chatSearchInput,
          chatSearchPrevBtn,
          chatSearchNextBtn,
          chatSearchCloseBtn,
          chatSearchStatus,
          chatSearchAllHintEl,
          chatSearchBar,
          chatNavRail,
          commentaryBtn,
          restateBtn,
          titleLabel,
          topMeta,
          topActions,
          toast,
          networkStatus,
          networkStatusText,
          toggleSidebarBtn,
          unattendedBtn,
          diagBtn,
          prevUserBtn,
          nextUserBtn,
          chatSearchBtn,
          fileBtn,
          composer,
          form,
          textarea,
          msgPh,
          modelPicker,
          imgInput,
          attachBtn,
          expandBtn,
          clearBtn,
          draftUndoBtn,
          composerStrip,
          queueBtn,
          sendBtn,
        } = shellDOM.elements;
        const networkStatusController = codoxearNetwork.createNetworkStatusController(wiring.createNetworkStatusOptions({
          status: networkStatus,
          statusText: networkStatusText,
          navigatorLike: typeof navigator === "undefined" ? undefined : navigator,
        }));
        // The transport layer owns the evidence: every API response reports,
        // whichever session or feature issued it, so the indicator can never lag
        // behind a session switch by waiting for that session's next poll.
        setTransportReporter((kind) => {
          if (kind === "stale") networkStatusController.reportStale();
          else if (kind === "failed") networkStatusController.reportFailure();
          else networkStatusController.reportSuccess();
        });
        const unattendedDom = CodoxearUnattended.createUnattendedDom(wiring.createUnattendedDomOptions({ el, iconSvg, unattendedBtn }));
        const { unattendedMenu, enabledEl: unattendedEnabledEl, cooldownEl: unattendedCooldownEl, remainingEl: unattendedRemainingEl, requestEl: unattendedRequestEl } = unattendedDom;
        root.appendChild(unattendedMenu);
        const INIT_PAGE_LIMIT = 24;
        const OLDER_PAGE_LIMIT = 60;
        const CHAT_DOM_WINDOW = 260;
        const CHAT_DOM_WINDOW_WITH_HISTORY_SLACK = CHAT_DOM_WINDOW + OLDER_PAGE_LIMIT;
        const OLDER_AUTO_COOLDOWN_MS = 450;
        // Epoch is intentionally separate from polling: every async consumer
        // may compare it, while only this composition owns scheduling powers.
        const asyncEpoch = codoxearPolling.createAsyncEpoch();
        const pollingRuntime = codoxearPolling.createPollingRuntime({ setTimeout, clearTimeout });
        const sessionState = CodoxearSessionState.createSessionState({ consoleError: (...args) => console.error(...args) });
        const sessionCatalog = CodoxearSessionCatalog.createSessionCatalog({ consoleError: (...args) => console.error(...args) });
        let attachmentsController = null;
        let composerController = null;
        let composerHistoryController = null;
        let draftSyncController = null;
        let messageFlowController = null;
        let sessionLifecycleController = null;
        let quickSessionController = null;
        let sessionRefreshController = null;
        let unreadAckController = null;
        function resizeComposer() {
          if (composerController) composerController.autoGrow();
        }
        function clearComposerInput() {
          if (!composerController) return;
          composerController.clearComposer();
          // Reached from the queue flow after the composer text was drained
          // into the queue: that text has left the draft, so the server copy
          // must be cleared too.
          const sid = sessionState.get("selected");
          if (sid && draftSyncController) draftSyncController.handleSendCleared(sid);
        }
        // The send-verdict seam: an undelivered prompt goes back through the
        // same single textarea writer (`setDraftFromServer`) and is persisted
        // like a typed edit. A non-empty draft means the user already moved on;
        // never clobber it (the prompt stays recallable from the sent journal).
        function restoreUndeliveredDraft(sessionId, text) {
          if (!composerController || !sessionId) return false;
          if (sessionState.get("selected") !== sessionId) return false;
          if (String(textarea.value || "").trim() !== "") return false;
          composerController.setDraftFromServer(sessionId, text);
          if (draftSyncController) draftSyncController.noteDraftEdited(text);
          return true;
        }
        function saveSelectedComposerDraft(sessionId) {
          if (composerController) composerController.saveSessionDraft(sessionId);
        }
        function loadSelectedComposerDraft(sessionId) {
          if (composerController) composerController.loadSessionDraft(sessionId);
        }
        function closeSendChoiceDialog(options) {
          if (composerController) composerController.hideSendChoice(options);
        }
        let sessionEditController = null;
        let interruptController = null;
        let modalPolicyController = null;
              // Unattended menu state, cfg cache, number-input drafts, and the
              // per-session save timers/in-flight/pending maps live in the
              // CodoxearUnattended controller (codoxear/static/app_unattended.js).
        let appDisposed = false;
        const appEventCleanups = [];
        function addAppEvent(target, type, handler, options) {
          if (!target || typeof target.addEventListener !== "function") return handler;
          target.addEventListener(type, handler, options);
          appEventCleanups.push(() => target.removeEventListener(type, handler, options));
          return handler;
        }
        const eventBindings = CodoxearEventBindings.createEventBindings(wiring.createEventBindingsOptions({ addEvent: addAppEvent }));
        // The input-modality attribute must exist (initial "pointer") before
        // any dialog can open, and its listeners ride the same cleanup-tracked
        // addAppEvent registrations as every other document listener.
        const inputModalityController = CodoxearModal.createInputModalityController(wiring.createInputModalityOptions({
          documentTarget: document,
          rootElement: document.documentElement,
          addAppEvent,
        }));
        function stopMessagePolling() {
          sessionState.set("selected", null);
          asyncEpoch.incrementGeneration();
          if (messageFlowController) messageFlowController.stop();
          sessionState.set("turnOpen", false);
        }
        function cleanupApp() {
          if (appDisposed) return;
          appDisposed = true;
          if (typeof onAppCleanup === "function") onAppCleanup();
          activeSelectSession = null;
          pollingRuntime.disable();
          stopMessagePolling();
          if (newSessionDialogController) {
            newSessionDialogController.close();
            newSessionDialogController.dispose();
          }
          if (quickSessionController) quickSessionController.dispose();
          if (voiceController) voiceController.dispose();
          if (settingsDialogController) settingsDialogController.dispose();
          if (restSettingsController) restSettingsController.dispose();
          if (updateSectionController) updateSectionController.dispose();
          if (unattendedController) unattendedController.dispose();
          if (fileOpsController) fileOpsController.dispose();
          filePickerSearchState.dispose();
          fileReviewController?.dispose();
          reviewSelectionController?.dispose();
          reviewTrayController?.dispose();
          reviewMarginController?.dispose();
          if (iosViewportController) iosViewportController.dispose();
          if (chatSearchController) chatSearchController.dispose();
          if (sessionTitleController) sessionTitleController.dispose();
          sidebarResizeController.dispose();
          if (chatInteractionController) chatInteractionController.dispose();
          commentaryViewController.dispose();
          restateController.dispose();
          if (unreadAckController) unreadAckController.dispose();
          if (topbarController) topbarController.dispose();
          if (sessionSnapshotController) sessionSnapshotController.dispose();
          if (queueController) queueController.dispose();
          if (diagController) diagController.dispose();
          if (chatNavigationController) chatNavigationController.dispose();
          if (hintModeController) hintModeController.dispose();
          imageViewerController.dispose();
          olderLoadRuntime.invalidate();
          fileViewerController.abortPendingFileOpenTransport();
          hideUnattendedMenu();
          hideFilePasteDialog();
          fileUnsavedController.hideFileUnsavedDialog("cancel");
          closeSendChoiceDialog();
          if (composerController) composerController.dispose();
          if (composerHistoryController) composerHistoryController.dispose();
          if (draftSyncController) draftSyncController.dispose();
          sidebarController.dispose();
          while (appEventCleanups.length) {
            const cleanup = appEventCleanups.pop();
            try {
              cleanup();
            } catch (_error) {}
          }
          clearApiCache();
          shellDOM.cleanup();
          clearActiveAppCleanup(cleanupApp);
        }
        function handleAppAuthLoss() {
          if (appDisposed) return;
          cleanupApp();
          renderLogin(onAppAuthenticated || renderApp);
        }
        function sessionsPollDelayMs() {
          return codoxearPolling.networkRetryDelayMs({
            normalDelayMs: codoxearPolling.sessionsPollDelayMs(document.visibilityState),
            offline: browserOffline(),
            errorStreak: pollingRuntime.sessionsPollErrorStreak(),
          });
        }
        function secondaryPollDelayMs() {
          return codoxearPolling.networkRetryDelayMs({
            normalDelayMs: codoxearPolling.secondaryPollDelayMs(document.visibilityState),
            offline: browserOffline(),
            errorStreak: pollingRuntime.secondaryPollErrorStreak(),
          });
        }
        function browserOffline() {
          return codoxearPolling.browserOffline(typeof navigator === "undefined" ? undefined : navigator);
        }
        // Poll bookkeeping only: connection evidence is reported by the
        // transport layer for every request, including the ones a poll makes.
        function markSessionsPollSuccess() {
          pollingRuntime.markSessionsPollSuccess();
        }
        function markSessionsPollFailure() {
          pollingRuntime.markSessionsPollFailure();
        }
        function markSecondaryPollSuccess() {
          pollingRuntime.markSecondaryPollSuccess();
        }
        function markSecondaryPollFailure() {
          pollingRuntime.markSecondaryPollFailure();
        }

        async function runSessionsPollTick() {
          if (appDisposed) return;
          try {
            await refreshSessions();
            markSessionsPollSuccess();
          } catch (e2) {
            if (e2 && e2.status === 401) {
              handleAppAuthLoss();
              return;
            }
            markSessionsPollFailure();
            console.error("refreshSessions timer failed", e2);
          }
          scheduleSessionsPoll();
        }
        async function runSecondaryPollTick() {
          if (appDisposed) return;
          try {
            await refreshVoiceBackgroundState();
            markSecondaryPollSuccess();
          } catch (e2) {
            if (e2 && e2.status === 401) {
              handleAppAuthLoss();
              return;
            }
            markSecondaryPollFailure();
            console.error("secondary poll failed", e2);
          }
          scheduleSecondaryPoll();
        }
        function scheduleSessionsPoll(delayMs = sessionsPollDelayMs()) {
          if (appDisposed) return;
          pollingRuntime.scheduleSessions(delayMs, runSessionsPollTick);
        }
        function scheduleSecondaryPoll(delayMs = secondaryPollDelayMs()) {
          if (appDisposed) return;
          pollingRuntime.scheduleSecondary(delayMs, runSecondaryPollTick);
        }

        const sessionTitleController = CodoxearSessionTitle.createSessionTitleController(wiring.createSessionTitleOptions({
          titleLabel,
          sessionState,
          sessionCatalog,
          sessionTitleWithId,
          openEditSession: (sessionId) => sessionEditController.openEditSession(sessionId),
        }));

        const applicationModalDOM = codoxearShell.createApplicationModalDOM(wiring.createApplicationModalDOMOptions({
          root, el, iconSvg, windowTarget: window, codoxearVoice, voiceHost: shellDOM.elements.voiceHost,
        }));
        const {
          fileBackdrop, fileCloseBtn, fileStatus, filePickerInput, filePickerMenu, filePickerField,
      fileModeDiffBtn, fileModePreviewBtn, fileEditBtn, fileMediaPreviewBtn, fileDownloadBtn,
      fileTouchSelectBtn, fileTouchCopyBtn, fileTouchPasteBtn, fileTouchUpBtn, fileTouchLeftBtn,
      fileTouchDownBtn, fileTouchRightBtn, fileTouchDpad, fileTouchActions, fileTouchToolbar,
      fileDiff, fileImage, fileVideo, fileAudio, fileViewer, fileUnsavedBackdrop, fileUnsavedDialog,
      filePasteBackdrop, filePasteInput, filePasteDialog, fileVimModeChip, sendChoiceBackdrop, sendChoice,
      appConfirmBackdrop, appConfirmTitle, appConfirmMessage, appConfirmConfirmBtn,
      appConfirmAlternateBtn, appConfirmCancelBtn, appConfirm, queueBackdrop, queueCloseBtn, queueList, queueEmpty,
      queueViewer, helpBackdrop, helpCloseBtn, helpViewer, diagBackdrop, diagCopyConversationBtn,
      diagCopyBtn, diagCloseBtn, diagStatus, diagContent, diagViewer, editCloseBtn, editStatus,
      editNameInput, editPriorityRange, editPriorityValue, editPriorityResetBtn,
      editSnoozeModeButtons, editSnoozeButtons, editSnoozeCustomDate, editSnoozeCustomTime,
      editSnoozeCustomRow, editDependencyBtn, editDependencyMenu, editDependencyField,
      editSaveBtn, editViewer, announceBtn, liveAudio, voiceSettingsSection,
      voiceSettingsStatus, voiceBaseUrlInput, voiceApiKeyInput,
      voiceClearApiKeyToggle, commentarySettingToggle, unattendedPromptInput,
      unattendedPromptResetBtn, voiceSettingsCancelBtn, voiceSettingsSaveBtn
        } = applicationModalDOM;

        const dialogMenuController = CodoxearDialogMenu.createDialogMenuController(wiring.createDialogMenuOptions({ windowTarget: window }));

        let newSessionDialogController = null;
        let settingsDialogController = null;
        let restSettingsController = null;
        let updateSectionController = null;
        let modalIsolationTargets = null;
        modalPolicyController = CodoxearModal.createModalPolicyController(wiring.createModalPolicyOptions({
          app,
          modalTargets: () => modalIsolationTargets,
          closeUnattended: () => hideUnattendedMenu(),
          isUnattendedOpen: () => unattendedController.isOpen(),
          closeSearch: () => closeChatSearch(),
          isSearchOpen: () => chatSearchController.isOpen(),
          isSidebarOpen: () => document.body.classList.contains("sidebar-open"),
          closeSidebar: () => setSidebarOpen(false),
          closeFilePicker: () => {
            if (fileOpsController) fileOpsController.closeFilePickerMenu({ restoreInput: false });
          },
          closeNewSessionMenus: () => newSessionDialogController.closeMenus(),
          closeSessionDependencyMenu: () => sessionEditController.closeDependencyMenu(),
          el,
          iconSvg,
        }));
        const {
          afterModalVisibilityChanged,
          focusModalSurface,
          isModalTargetOpen,
          prepareModalOpen,
          restoreModalFocus,
          setPickerButtonContent,
        } = modalPolicyController;

        newSessionDialogController = codoxearNewSession.createNewSessionDialogController(wiring.createNewSessionDialogOptions({
          root,
          el,
          iconSvg,
          document,
          window,
          addEvent: addAppEvent,
          sessionCatalog,
          sessionState,
          isMobile: () => codoxearViewport.isMobile(),
          prepareModalOpen,
          afterModalVisibilityChanged,
          isModalTargetOpen,
          applyDialogMenus: () => dialogMenusController.applyDialogMenus(),
          positionDialogMenu: (menu, anchorBtn) => dialogMenuController.positionDialogMenu(menu, anchorBtn),
          setPickerButtonContent,
          sourceWorkspace: (setup) => api("/api/source-workspace", setup ? { method: "POST", body: {}, timeoutMs: 120000 } : { cache: "no-store" }),
          fetchResumeCandidates: (cwd, backend) => api(`/api/session_resume_candidates?cwd=${encodeURIComponent(cwd)}&agent_backend=${encodeURIComponent(backend)}`),
          fetchOarModels: (runtime, cwd = "") => api(`/api/oar/models?runtime=${encodeURIComponent(runtime)}&cwd=${encodeURIComponent(cwd)}`, { cache: "no-store", timeoutMs: 25000 }),
          spawnSession: (...args) => sessionLifecycleController.spawnSessionWithCwd(...args),
        }));

        // The Updates section is built before the Settings dialog, which mounts
        // it as its last section. Its badge rides the sidebar Settings control:
        // the composition creates the dot because the shell must not know about
        // updates, and the section's availability callback only toggles it.
        const settingsSideButton = $("#settingsBtnSide");
        const settingsUpdateBadge = el("span", { class: "settingsBtnBadge", "aria-hidden": "true", style: "display:none" });
        settingsSideButton.appendChild(settingsUpdateBadge);
        updateSectionController = CodoxearUpdate.createUpdateSection(wiring.createUpdateSectionOptions({
          el,
          api,
          setToast,
          copyToClipboard,
          setTimeout,
          clearTimeout,
          windowTarget: window,
          onUpdateAvailable: (available) => {
            settingsUpdateBadge.style.display = available ? "" : "none";
          },
        }));

        restSettingsController = CodoxearRest.createRestSettingsSection(wiring.createRestSettingsOptions({ el, api }));

        // One flat Settings dialog mounts each owner's section and forwards
        // visibility. The read-only rest section never changes the schedule.
        settingsDialogController = codoxearSettings.createSettingsDialogController(wiring.createSettingsDialogOptions({
          root,
          el,
          iconSvg,
          themeController,
          openButton: $("#settingsBtnSide"),
          voiceSection: voiceSettingsSection,
          activateVoiceSection: () => voiceController.activateSettingsSection(),
          deactivateVoiceSection: () => voiceController.deactivateSettingsSection(),
          restSection: restSettingsController.section,
          activateRestSection: () => { void restSettingsController.activate(); },
          deactivateRestSection: () => restSettingsController.deactivate(),
          updateSection: updateSectionController.section,
          activateUpdateSection: () => updateSectionController.activate(),
          deactivateUpdateSection: () => updateSectionController.deactivate(),
          documentTarget: document,
          ElementCtor: HTMLElement,
          prepareModalOpen,
          afterModalVisibilityChanged,
          addEvent: addAppEvent,
          setTimeout,
          clearTimeout,
          focusModalSurface,
          isModalTargetOpen,
          restoreModalFocus,
        }));

        // The image viewer is created here, ahead of every controller that
        // registers a document keydown handler: its capture listener must be
        // the first to see a key while it is open (it ends the event there),
        // and its surface leads the isolation targets because it can open on
        // top of the file viewer, where hint mode must label the surface in
        // front. Seams that do not exist yet are resolved when they are used.
        let imageDownloadName = "";
        const imageDownloadRuntime = codoxearFileViewer.createFileDownloadRuntime(wiring.createFileDownloadOptions({
          resolveAppUrl,
          document,
          resolveDownloadFileName: () => imageDownloadName,
          fetchFn: (url, init) => window.fetch(url, init),
          createObjectUrl: (blob) => window.URL.createObjectURL(blob),
          revokeObjectUrl: (url) => window.URL.revokeObjectURL(url),
          BlobCtor: (parts, blobOptions) => new window.Blob(parts, blobOptions),
          shouldBufferDownload: () => iosViewportController.isIOS(),
          setTimeoutFn: (callback, delay) => setTimeout(callback, delay),
          onError: (message) => imageViewerController.notify(message),
        }));
        const imageViewerController = CodoxearImageViewer.createImageViewerController(wiring.createImageViewerOptions({
          documentTarget: document,
          windowTarget: window,
          root,
          el,
          iconSvg,
          addAppEvent,
          transcript: chatInner,
          fileViewer,
          sessionState,
          prepareModalOpen,
          afterModalVisibilityChanged,
          prefersReducedMotion: () => codoxearViewport.prefersReducedMotion(),
          enterHintMode: () => hintModeController.enter(),
          exitHintMode: () => hintModeController.exit(),
          hintModeActive: () => hintModeController.isActive(),
          handleHintKeydown: (event) => hintModeController.handleKeydown(event),
          // The image's own reference is what the file viewer resolves (it
          // owns session-relative, absolute, and picker paths alike).
          openFile: (path) => void fileOpsController.fileReferenceRuntime.openReference({ path, literal: true }),
          downloadImage: (url, name) => {
            // The page owns the download name (see createFileDownloadRuntime);
            // it is read back synchronously inside downloadActive.
            imageDownloadName = name;
            void imageDownloadRuntime.downloadActive(url);
          },
        }));

        modalIsolationTargets = [
          imageViewerController.element,
          settingsDialogController.viewer,
          fileUnsavedDialog,
          filePasteDialog,
          fileViewer,
          sendChoice,
          appConfirm,
          queueViewer,
          helpViewer,
          diagViewer,
          editViewer,
          newSessionDialogController.viewer,
        ];

        const confirmationController = CodoxearModal.createConfirmationController(wiring.createConfirmationOptions({
          backdrop: appConfirmBackdrop,
          viewer: appConfirm,
          title: appConfirmTitle,
          message: appConfirmMessage,
          confirmButton: appConfirmConfirmBtn,
          cancelButton: appConfirmCancelBtn,
          alternateButton: appConfirmAlternateBtn,
          documentTarget: document,
          ElementCtor: HTMLElement,
          requestFrame: requestAnimationFrame,
          prepareModalOpen,
          afterModalVisibilityChanged,
          addEvent: addAppEvent,
        }));
        const {
          confirm: confirmApp,
          choose: chooseApp,
          focusableControls: appConfirmFocusableControls,
          resolve: resolveAppConfirm,
        } = confirmationController;

        const toastController = createToastController({ toast, setTimeout });
        function setToast(text) {
          return toastController.show(text);
        }

        // Review comments store
        const reviewCommentsStore = CodoxearReviewStore.createReviewCommentsStore(wiring.createReviewStoreOptions({
          storageGetItem,
          storageSetItem,
          storageRemoveItem,
          api,
          sessionCatalog,
          sessionState,
          now: Date.now,
        }));
        // Staged restate blocks: created before the send paths because both the
        // direct send and the enqueue compose them; the button/chip controller
        // is created later with the rest of the reading affordances.
        const restateStore = codoxearRestate.createRestateStore();
        let fileReviewController = null;
        let reviewMarginController = null;
        let reviewTrayController = null;
        let reviewSelectionController = null;

        const topbarController = codoxearTopbar.createTopbarController(wiring.createTopbarOptions({
          el,
          iconSvg,
          setToast,
          onInterrupt: () => interruptController && interruptController.interruptSelectedSession(),
          sessionState,
          topMeta,
          topActions,
          eventBindings,
        }));

        // The restore row is created before the chat-interaction controller so
        // it is already in the DOM when hint mode snapshots shell controls.
        const sessionSnapshotController = CodoxearSessionSnapshot.createSessionSnapshotController(wiring.createSessionSnapshotOptions({
          el,
          iconSvg,
          api,
          setToast,
          handleAppAuthLoss,
          refreshSessions: () => sessionRefreshController.refreshSessions(),
          isAppDisposed: () => appDisposed,
          sessionCatalog,
          sessionsWrap,
          eventBindings,
          now: Date.now,
          consoleError: (...args) => console.error(...args),
        }));

        async function copyToClipboard(text) {
          return CodoxearClipboard.copyToClipboard(text);
        }

        const codeBlockCopyRuntime = CodoxearCodeCopy.createCodeBlockCopyRuntime(wiring.createCodeBlockCopyOptions({
          copyToClipboard,
          setToast,
          setTimeout,
          clearTimeout,
        }));

        const conversationCopyController = CodoxearConversationCopy.createConversationCopyController(wiring.createConversationCopyOptions({
          sessionState,
          api,
          copyToClipboard,
          setToast,
          copyConversationFailureToast,
        }));
        const { copyConversation } = conversationCopyController;

        let fileOpsController = null;

        const chatInteractionController = CodoxearChatInteraction.createChatInteractionController(wiring.createChatInteractionOptions({
          chooseApp,
          currentGeneration: asyncEpoch.currentGeneration,
          sessionCatalog,
          getSessionLifecycleController: () => sessionLifecycleController,
          getSessionRefreshController: () => sessionRefreshController,
          sessionState,
          getSessionEditController: () => sessionEditController,
          getQueueController: () => queueController,
          codoxearTranscriptRender: CodoxearTranscriptRender,
          codoxearMessageHistory: CodoxearMessageHistory,
          codoxearSendLifecycle: CodoxearSendLifecycle,
          wiring: wiring,
          document: document,
          storageSetItem: storageSetItem,
          storageRemoveItem: storageRemoveItem,
          codoxearViewport: codoxearViewport,
          codoxearSessions: codoxearSessions,
          sessionsWrap: sessionsWrap,
          sidebarEmptyHint: sidebarEmptyHint,
          el: el,
          iconSvg: iconSvg,
          sidebarRenderSignature: sidebarRenderSignature,
          sidebarSessionEntries: sidebarSessionEntries,
          sessionDisplayName: sessionDisplayName,
          sessionLaunchFailed: sessionLaunchFailed,
          sessionLaunchPending: sessionLaunchPending,
          redactedLaunchErrorText: redactedLaunchErrorText,
          fmtRelativeAge: fmtRelativeAge,
          sidebarEffortCode: sidebarEffortCode,
          sidebarModelText: sidebarModelText,
          baseName: baseName,
          sessionIsFast: sessionIsFast,
          agentBackendLogoPath: (value) => agentBackendLogoPath(value, sessionCatalog.get("newSessionDefaults")),
          agentBackendDisplayName: (value) => agentBackendDisplayName(value, sessionCatalog.get("newSessionDefaults")),
          sessionAgentBackend: (value) => sessionAgentBackend(value, sessionCatalog.get("newSessionDefaults")),
          sessionLaunchIcon: sessionLaunchIcon,
          sessionLaunchLabel: sessionLaunchLabel,
          confirmApp: confirmApp,
          api: api,
          apiResponseStale: apiResponseStale,
          setToast: setToast,
          sessionProviderChoice: (value) => sessionProviderChoice(value, sessionCatalog.get("newSessionDefaults")),
          queueViewer: queueViewer,
          refreshQueueViewer: refreshQueueViewer,
          restoreUndeliveredDraft: restoreUndeliveredDraft,
          reviewCommentsStore,
          restateStage: restateStore,
          isAppDisposed: () => appDisposed,
          isFileViewerOpen: () => fileOpsController?.isFileViewerOpen() || false,
          upgradeCandidateFileRefs: (...args) => fileOpsController.fileReferenceRuntime.upgradeCandidateRefs(...args),
          $: $,
          ATTACH_UPLOAD_MAX_BYTES: ATTACH_UPLOAD_MAX_BYTES,
          AbortController: AbortController,
          CHAT_DOM_WINDOW: CHAT_DOM_WINDOW,
          CHAT_DOM_WINDOW_WITH_HISTORY_SLACK: CHAT_DOM_WINDOW_WITH_HISTORY_SLACK,
          EventSource: EventSource,
          INIT_PAGE_LIMIT: INIT_PAGE_LIMIT,
          Node: window.Node,
          OLDER_AUTO_COOLDOWN_MS: OLDER_AUTO_COOLDOWN_MS,
          OLDER_PAGE_LIMIT: OLDER_PAGE_LIMIT,
          addAppEvent: addAppEvent,
          appConfirm: appConfirm,
          attachBtn: attachBtn,
          b64FromBytes: b64FromBytes,
          bottomSentinel: bottomSentinel,
          chat: chat,
          chatInner: chatInner,
          chatNavRail,
          chatEmptyState,
          chatMarkdownHtmlCached: chatMarkdownHtmlCached,
          chatSearchAllHintEl: chatSearchAllHintEl,
          chatSearchBar: chatSearchBar,
          chatSearchBtn: chatSearchBtn,
          chatSearchCloseBtn: chatSearchCloseBtn,
          chatSearchInput: chatSearchInput,
          chatSearchNextBtn: chatSearchNextBtn,
          chatSearchPrevBtn: chatSearchPrevBtn,
          chatSearchStatus: chatSearchStatus,
          chatTimeChip: chatTimeChip,
          codeBlockCopyRuntime: codeBlockCopyRuntime,
          codoxearAttachments: codoxearAttachments,
          codoxearCodeCopy: CodoxearCodeCopy,
          codoxearDisplay: codoxearDisplay,
          codoxearMessageFlow: codoxearMessageFlow,
          codoxearModal: CodoxearModal,
          codoxearNavigationPulse: codoxearNavigationPulse,
          codoxearPendingUser: codoxearPendingUser,
          composer: composer,
          copyToClipboard: copyToClipboard,
          dataTransferHasFiles: dataTransferHasFiles,
          diagViewer: diagViewer,
          editViewer: editViewer,
          extractFilesFromClipboardData: extractFilesFromClipboardData,
          extractFilesFromDropData: extractFilesFromDropData,
          fmtBytes: fmtBytes,
          handleAppAuthLoss: handleAppAuthLoss,
          helpViewer: helpViewer,
          imgInput: imgInput,
          isLikelyHeic: isLikelyHeic,
          isModalTargetOpen: isModalTargetOpen,
          isTextEntryElement: isTextEntryElement,
          jumpBtn: jumpBtn,
          looksLikeImage: looksLikeImage,
          modalIsolationTargets: modalIsolationTargets,
          navigator: navigator,
          networkStatus: networkStatusController,
          newSessionDialogController: newSessionDialogController,
          nextUserBtn: nextUserBtn,
          olderBtn: olderBtn,
          olderError: olderError,
          olderErrorText: olderErrorText,
          olderWrap: olderWrap,
          performance: performance,
          prevUserBtn: prevUserBtn,
          pushPerfSample: pushPerfSample,
          requestAnimationFrame: requestAnimationFrame,
          resizeComposer: resizeComposer,
          resolveAppUrl: resolveAppUrl,
          safeAttachmentStem: safeAttachmentStem,
          sendChoice: sendChoice,
          sessionHasOrphanQueueRecovery: sessionHasOrphanQueueRecovery,
          sessionHasUnknownSend: sessionHasUnknownSend,
          sessionIdFromHash: sessionIdFromHash,
          sessionIsOrphanRecovery: sessionIsOrphanRecovery,
          sessionSelectable: sessionSelectable,
          setTimeout: setTimeout,
          textarea: textarea,
          window: window,
        }));
        ({ attachmentsController, messageFlowController } = chatInteractionController);
        const {
          chatSearchController, chatNavigationController, hintModeController, sidebarController, transcriptSlotRuntime, subscribeTranscriptCommit,
          transcriptScrollRuntime, transcriptPositionController, transcriptView, markClickLoad, olderLoadRuntime,
          saveTranscriptPosition, restoreTranscriptPosition, clearTranscriptPosition,
          resetChatRenderState, clearOlderLoadError,
          clearRenderedTranscriptRange, dropPendingUserRows,
          updateSessionTranscriptSlot, tailCacheMatchesSession, applySessionListTranscriptIdentity,
          updateTypingStatsFromSession, messagePollDelayMs, kickPoll,
          setPollFastUntilMs, openMessageEventSource, isMobile, useDesktopSessionActions,
          useTouchFileEditorControls, setSidebarOpen, subscribeSidebarOpen, setSidebarCollapsed, subscribeSidebarCollapsed,
          clearCommitUnknownSend,
          refreshSessions, loadOlderMessages, applySessionRuntimeFromTail, renderSessionTail,
          recoveryDetailsText, renderPendingTranscriptSlot,
          renderTranscriptLoading, renderTranscriptLoadError, applyCachedTail, jumpToLatest,
          rememberPendingHashSession, maybeSelectPendingHashSession,
        } = chatInteractionController;
        unreadAckController = CodoxearUnreadAck.createUnreadAckController(wiring.createUnreadAckOptions({
          sessionState,
          sessionCatalog,
          transcriptView,
          transcriptScrollRuntime,
          transcriptPositionController,
          activeTranscriptSnapshot: () => transcriptSlotRuntime.activeSnapshot(),
          modalPolicyController,
          subscribeSidebarOpen,
          isSidebarCoveringTranscript: () => Boolean(isMobile() && document.body.classList.contains("sidebar-open")),
          documentTarget: document,
          windowTarget: window,
          addAppEvent,
          browserOffline,
          isAppDisposed: () => appDisposed,
          api,
          refreshSessions,
          handleAuthLoss: handleAppAuthLoss,
          scheduleMicrotask: (callback) => {
            if (typeof queueMicrotask === "function") queueMicrotask(callback);
            else Promise.resolve().then(callback);
          },
          setTimeout,
          clearTimeout,
          consoleWarn: (...args) => console.warn(...args),
        }));
        const commentaryViewController = codoxearCommentaryView.createCommentaryViewController(wiring.createCommentaryViewOptions({
          root: chatInner,
          documentTarget: document,
          sessionState,
          button: commentaryBtn,
          time24: (date) => codoxearDisplay.time24(date),
          storageGetItem,
          storageSetItem,
          subscribeTranscriptCommit,
          addAppEvent,
          isModalOpen: () => modalIsolationTargets.some(isModalTargetOpen),
        }));
        const restateController = codoxearRestate.createRestateController(wiring.createRestateOptions({
          button: restateBtn,
          store: restateStore,
          sessionState,
          documentTarget: document,
          stagedTray: composer.querySelector(".stagedAttachments"),
          api,
          setToast,
          showToastAction: toastController.showAction,
          focusComposer: () => textarea.focus(),
          addAppEvent,
          isModalOpen: () => modalIsolationTargets.some(isModalTargetOpen),
          handleAppAuthLoss,
          iconHtml: codoxearDisplay.iconSvg("restate"),
        }));
        const unattendedController = (function instantiateUnattendedController() {
          return CodoxearUnattended.createUnattendedController(wiring.createUnattendedOptions({
            unattendedBtn,
            unattendedMenu,
            enabledEl: unattendedEnabledEl,
            cooldownEl: unattendedCooldownEl,
            remainingEl: unattendedRemainingEl,
            requestEl: unattendedRequestEl,
            sessionState,
            sessionCatalog,
            getSessionInfo: (sid) => sessionCatalog.get("sessionIndex").get(sid),
            isAppDisposed: () => appDisposed,
            api,
            refreshSessions,
            handleAppAuthLoss,
            setToast,
            addAppEvent,
            documentTarget: document,
            windowTarget: window,
            requestFrame: requestAnimationFrame,
            setTimeout,
            clearTimeout,
            storageGetItem,
            storageSetItem,
            storageRemoveItem,
          }));
        })();

        function hideUnattendedMenu(opts) {
          return unattendedController.hide(opts);
        }

        // Voice settings coordinate the combined server snapshot; notification
        // state, transport, DOM construction, widget rendering, and handlers
        // stay behind the notification runtime hosted by the shell's voice slot.
        const notificationOptions = wiring.createNotificationOptions({
          voiceHost: shellDOM.elements.voiceHost,
          el,
          iconSvg,
          isAppDisposed: () => appDisposed,
          api,
          setToast,
          handleAppAuthLoss,
          resolveAppUrl,
          storageGetItem,
          storageSetItem,
          storageRemoveItem,
          eventBindings,
          focusSessionFromNotification: (sid) => {
            if (sessionIdFromHash() !== sid) setSessionHash(sid);
            void sessionLifecycleController.selectSessionFromHash({ refreshIfMissing: true, deferIfMissing: true }).catch((e) => {
              if (e && e.status === 401) handleAppAuthLoss();
              else console.error("desktop notification session select failed", e);
            });
          },
          windowTarget: window,
          navigatorTarget: navigator,
          Notification: window.Notification,
          AudioContext: window.AudioContext || window.webkitAudioContext,
          clearTimeout,
        });
        let voiceController;
        function instantiateVoiceController() {
          return codoxearVoice.createVoiceController(wiring.createVoiceOptions({
            announceBtn,
            liveAudio,
            voiceSettingsStatus,
            voiceBaseUrlInput,
            voiceApiKeyInput,
            voiceClearApiKeyToggle,
            commentarySettingToggle,
            unattendedPromptInput,
            unattendedPromptResetBtn,
            voiceSettingsCancelBtn,
            voiceSettingsSaveBtn,
            notificationOptions,
            eventBindings,
            isAppDisposed: () => appDisposed,
            api,
            apiResponseStale,
            setToast,
            handleAppAuthLoss,
            openSettings: () => settingsDialogController.show(),
            closeSettings: () => settingsDialogController.hide(),
            resolveAppUrl,
            storageGetItem,
            storageSetItem,
            storageRemoveItem,
          }));
        }
        voiceController = instantiateVoiceController();
        function refreshVoiceBackgroundState(options) {
          return voiceController.refreshBackgroundState(options);
        }
        function resumeAnnouncementRuntime(opts) {
          return voiceController.resumeAnnouncementRuntime(opts);
        }
        fileOpsController = CodoxearFileOps.createFileOpsController(wiring.createFileOpsOptions({
          wiring, document, window, HTMLElement, requestAnimationFrame, setTimeout,
          $, el, iconSvg, resolveAppUrl, api, setToast, confirmApp, addAppEvent,
          // The installed-app download flow is the one platform surface that
          // cannot name a streamed file, so the page buffers the bytes there and
          // hands over a blob whose name and type it owns. Resolved per click
          // because the iOS viewport controller is created later in this scope.
          shouldBufferDownload: () => iosViewportController.isIOS(),
          subscribeTheme: (subscriber) => themeController.subscribe(subscriber),
          sessionLaunchFailed, normalizeLineNumber, markdownPreviewHtml,
          blockedFileMessage, listFromFilesField, listFromFileRecords, baseName,
          codoxearFilePicker, codoxearFilePickerOps: CodoxearFilePickerOps,
          codoxearFileViewer, codoxearFileEditor, codoxearFileEditorOps: CodoxearFileEditorOps,
          codoxearFileEditMode,
          codoxearFileVim: CodoxearFileVim,
          hintModeController,
          codoxearFileTouch, codoxearDialogMenus,
          prepareModalOpen, afterModalVisibilityChanged, focusModalSurface, restoreModalFocus,
          isModalTargetOpen, newSessionDialogController, eventBindings,
          codoxearFileHelpers, copyToClipboard, dialogMenuController, duplicateFilePickerPaths,
          editCloseBtn, editDependencyBtn, editDependencyMenu, editNameInput, editPriorityRange,
          editPriorityResetBtn, editPriorityValue, editSaveBtn, editSnoozeCustomDate,
          editSnoozeCustomRow, editSnoozeCustomTime, editSnoozeModeButtons, editStatus, editViewer,
          fileBtn, filePickerIdentityHint, filePickerSectionLabel, filePickerTitle, fmtBytes,
          formatPriorityOffset, handleAppAuthLoss, isDiffableFileKind, isPreviewableFilePath, isPreviewableFileKind,
          isTextEntryElement, isTextFileKind, modalIsolationTargets, normalizeDraftFilePath,
          parseLocalFileRef, rawByteDuplicatePaths, refreshSessions: () => sessionRefreshController.refreshSessions(), selectedSessionLaunchFailed,
          sessionDisplayName, setPickerButtonContent, storageGetItem,
          storageSetItem, stripPathLocationSuffix,
          useTouchFileEditorControls: () => codoxearViewport.useTouchFileEditorControls(),
          filePickerField, filePickerMenu, filePickerInput, fileStatus, fileDiff, fileImage,
          fileVideo, fileAudio, fileMediaPreviewBtn, fileTouchToolbar, fileTouchActions, fileTouchDpad,
          fileTouchCopyBtn, fileTouchPasteBtn, fileTouchSelectBtn, fileTouchUpBtn, fileTouchLeftBtn,
          fileTouchDownBtn, fileTouchRightBtn, fileModeDiffBtn, fileModePreviewBtn, fileDownloadBtn,
          fileBackdrop, fileViewer, fileCloseBtn, fileUnsavedBackdrop, fileUnsavedDialog,
          filePasteBackdrop, filePasteDialog, filePasteInput, fileEditBtn, fileVimModeChip, chatInner,
          codeBlockCopyRuntime, appConfirm, appConfirmFocusableControls, resolveAppConfirm,
          sendChoice, closeSendChoiceDialog, queueViewer, hideQueueViewer, helpViewer,
          hideHelpViewer, diagViewer, hideDiagViewer,
          sessionState,
          sessionCatalog,
          getSessionLifecycleController: () => sessionLifecycleController,
        }));
        const {
          dialogMenusController, sessionEditController: fileOpsSessionEditController,
          filePickerSearchState, fileViewerController, fileUnsavedController, fileReferenceRuntime,
          hideFilePasteDialog, currentFileViewerSessionId, ensureCurrentFileViewerSession,
          currentFileDirty, isFileViewerOpen, handleFileViewerSessionUnavailable, refreshFileCandidates,
        } = fileOpsController;
        sessionEditController = fileOpsSessionEditController;
        const queueController = (function instantiateQueueController() {
          return CodoxearQueue.createQueueController(wiring.createQueueOptions({
            queueBackdrop,
            queueCloseBtn,
            queueList,
            queueEmpty,
            queueViewer,
            queueBtn: $("#queueBtn"),
            sessionState,
            sessionCatalog,
            isAppDisposed: () => appDisposed,
            api,
            setToast,
            clearCommitUnknownSend,
            refreshSessions,
            getComposerText: () => (textarea ? textarea.value : ""),
            reviewCommentsStore,
            restateStage: restateStore,
            clearComposerInput,
            kickPoll,
            setPollFastUntilMs,
            handleAppAuthLoss,
            prepareModalOpen,
            afterModalVisibilityChanged,
            el,
            iconSvg,
            confirmAction: (options) => confirmApp(options),
            recoveryPanelFocusFallback: () => null,
          }));
        })();

        function selectedSessionLaunchFailed() {
          return sessionLaunchFailed(sessionState.get("selected") ? sessionCatalog.get("sessionIndex").get(sessionState.get("selected")) : null);
        }

        async function enqueueComposerText(raw, opts) {
          const sid = (opts && opts.sid) || sessionState.get("selected");
          const ok = await queueController.enqueueComposerText(raw, opts);
          // The queued text has left the composer, so its server draft must go too.
          if (ok && sid && draftSyncController) draftSyncController.handleSendCleared(sid);
          return ok;
        }

        async function refreshQueueViewer() {
          return queueController.refreshQueueViewer();
        }

        function hideQueueViewer() {
          return queueController.hideQueueViewer();
        }

        const helpController = CodoxearHelp.createHelpController(wiring.createHelpOptions({
          backdrop: helpBackdrop,
          viewer: helpViewer,
          closeButton: helpCloseBtn,
          openButton: $("#helpBtnSide"),
          sourceButton: $("#helpSourceBtn"),
          openSource: (opener) => newSessionDialogController.open({ sourceWorkspace: true, returnFocusEl: opener }),
          documentTarget: document,
          ElementCtor: HTMLElement,
          prepareModalOpen,
          afterModalVisibilityChanged,
          addEvent: addAppEvent,
          focusModalSurface,
          isModalTargetOpen,
          restoreModalFocus,
        }));
        function hideHelpViewer() {
          return helpController.hide();
        }

        // app_diagnostics.js owns diagnostics availability, modal state,
        // rendering, and copy actions. Composition supplies its DOM and shared
        // services, then wires shell events to the controller.
        const diagController = (function instantiateDiagnosticsController() {
          return CodoxearDiagnostics.createDiagnosticsController(wiring.createDiagnosticsOptions({
            diagBackdrop,
            diagViewer,
            diagContent,
            diagStatus,
            diagCloseBtn,
            diagBtn,
            diagCopyConversationBtn,
            diagCopyBtn,
            sessionState,
            getSessionInfo: (sid) => sessionCatalog.get("sessionIndex").get(sid),
            api,
            setToast,
            copyToClipboard,
            copyConversation,
            recoveryDetailsText,
            redactedLaunchErrorText,
            sessionLaunchLabel,
            agentBackendDisplayName,
            diagnosticsProviderDisplay,
            diagnosticsCopyText,
            fmtTs,
            fmtRelativeAge,
            formatPriorityOffset,
            prepareModalOpen,
            afterModalVisibilityChanged,
            el,
            uiVersion: UI_VERSION,
          }));
        })();

        eventBindings.on(diagCopyConversationBtn, 'click', (e) => void diagController.onCopyConversationClick(e));
        eventBindings.on(diagCopyBtn, 'click', (e) => diagController.onCopyClick(e));

        async function showDiagViewer(opts) {
          return diagController.show(opts);
        }

        function hideDiagViewer(opts) {
          return diagController.hide(opts);
        }

        sessionLifecycleController = CodoxearSessionLifecycle.createSessionLifecycleController(wiring.createSessionLifecycleOptions({
          asyncEpoch,
          prepareSessionOpen: () => messageFlowController.prepareSessionOpen(),
          sessionState,
          saveComposerDraft: saveSelectedComposerDraft,
          loadComposerDraft: loadSelectedComposerDraft,
          closeUnattendedForOtherSession: (sessionId) => {
            if (unattendedController.isOpen() && unattendedController.menuSessionId() !== sessionId) hideUnattendedMenu();
          },
          persistSelected: (sessionId) => storageSetItem("codexweb.selected", sessionId),
          removePersistedSelected: () => storageRemoveItem("codexweb.selected"),
          setSessionHash,
          resetTranscriptForSession: () => {
            transcriptSlotRuntime.setActivePending();
            clearRenderedTranscriptRange();
            sessionState.set("turnOpen", false);
          },
          clearTranscriptForRemovedSession: clearRenderedTranscriptRange,
          syncAttachments: () => attachmentsController.syncStagedAttachmentsFromSelectedSession(),
          clearAttachments: () => attachmentsController.setStagedAttachments([]),
          resetChatRenderState,
          getSession: (sessionId) => sessionCatalog.get("sessionIndex").get(sessionId),
          isCurrent: (sessionId, generation) => sessionState.get("selected") === sessionId && asyncEpoch.currentGeneration() === generation,
          markClickLoad,
          updateTypingStats: updateTypingStatsFromSession,
          beginFileViewerSync: () => {
            const started = Boolean(isFileViewerOpen() && !currentFileDirty());
            if (started) void ensureCurrentFileViewerSession().catch((error) => console.error("file viewer session sync failed after selection", error));
            return started;
          },
          finishFileViewerSync: (sessionId, started, refreshCandidates) => {
            if (isFileViewerOpen() && !currentFileDirty() && !started) void ensureCurrentFileViewerSession();
            else if (isFileViewerOpen() && !currentFileDirty() && currentFileViewerSessionId() === sessionId) {
              void refreshCandidates({ sessionId }).catch((error) => console.error("file candidates refresh failed after transcript load", error));
            }
          },
          handleFileViewerSessionUnavailable,
          getTailCache: (sessionId) => transcriptSlotRuntime.getTailCache(sessionId),
          tailCacheMatchesSession,
          applyCachedTail,
          renderTranscriptLoading,
          renderTranscriptLoadError,
          messageFlow: () => messageFlowController,
          api,
          apiResponseStale,
          initPageLimit: () => INIT_PAGE_LIMIT,
          handleAuthLoss: handleAppAuthLoss,
          refreshSessions,
          isDisposed: () => appDisposed,
          kickPoll,
          messagePollDelayMs,
          updateTranscriptSlot: updateSessionTranscriptSlot,
          invalidateOlderLoad: () => olderLoadRuntime.invalidate(),
          renderPendingTranscriptSlot,
          applySessionRuntimeFromTail,
          renderSessionTail,
          replaceWith: (events, options) => transcriptView().replaceWith(events, options),
          appendEvents: (events, options) => transcriptView().appendEvents(events, options),
          openMessageEventSource,
          isMobile,
          closeSidebar: () => setSidebarOpen(false),
          refreshFileCandidates,
          isUnattendedOpen: () => unattendedController.isOpen(),
          hideUnattendedMenu,
          saveTranscriptPosition: (sessionId) => saveTranscriptPosition(sessionId),
          restoreTranscriptPosition: (sessionId) => restoreTranscriptPosition(sessionId),
          clearTranscriptPosition: (sessionId) => clearTranscriptPosition(sessionId),
          setActiveTranscriptPending: () => transcriptSlotRuntime.setActivePending(),
          deleteTranscriptSession: (sessionId) => {
            transcriptSlotRuntime.deleteSession(sessionId);
            reviewCommentsStore.clear(sessionId);
          },
          dropPendingUserRows: (sessionId) => dropPendingUserRows(sessionId, () => true),
          sessionIdFromHash,
          rememberPendingHashSession,
          sessionSelectable,
          normalizeAgentBackendName,
          providerChoiceToSettings,
          sessionCatalog,
          backendSupportsFastForDefaults: (backend, defaults) => codoxearLaunch.backendSupportsFast(backend, defaults),
          setToast,
          confirmAction: (options) => confirmApp(options),
          sleep: (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
          consoleError: (...args) => console.error(...args),
        }));

        quickSessionController = CodoxearQuickSession.createQuickSessionController(wiring.createQuickSessionOptions({
          el, iconSvg,
          sidebarHeaderActions: $("#newBtn").parentElement,
          emptyActions: chatEmptyState.querySelector(".chatEmptyActions"),
          emptyCopy: chatEmptyState.querySelector(".chatEmptyCopy"),
          textarea, sessionState, sessionCatalog, eventBindings, document,
          deselectSession: () => sessionLifecycleController.deselectSession(),
          selectSession: (id) => sessionLifecycleController.selectSession(id),
          spawnSession: (...args) => sessionLifecycleController.spawnSessionWithCwd(...args),
          reserveQuickSession: () => api("/api/quick-sessions", { method: "POST", body: {} }),
          restoreDraft: restoreUndeliveredDraft,
          openDialog: (options) => newSessionDialogController.open(options),
          closeSidebar: () => { if (isMobile()) setSidebarOpen(false); },
          shortcutBlocked: () => isTextEntryElement(document.activeElement)
            || modalIsolationTargets.some(isModalTargetOpen) || hintModeController.isActive(),
        }));

        sessionRefreshController = CodoxearSessionRefresh.createSessionRefreshController(wiring.createSessionRefreshOptions({
          api,
          isDisposed: () => appDisposed,
          apiResponseNotModified,
          apiResponseStale,
          sessionCatalog,
          emptyDefaults: () => ({
            default_backend: "pi",
            backends: { pi: emptyPiLaunchDefaults(), oar: {} },
          }),
          clearFileDiscoveryCaches: () => fileReferenceRuntime.clearDiscoveryCaches(),
          useDesktopSessionActions,
          sessionState,
          clearSelectedSessionAfterRemoval: (...args) => sessionLifecycleController.clearSelectedSessionAfterRemoval(...args),
          applySessionListTranscriptIdentity,
          syncAttachments: () => attachmentsController.syncStagedAttachmentsFromSelectedSession(),
          clearAttachments: () => attachmentsController.setStagedAttachments([]),
          renderSessions: (sessions, options) => sidebarController.renderSessions(sessions, options),
          hasDeferredRefresh: () => sidebarController.hasDeferredRefresh(),
          updateTypingStats: updateTypingStatsFromSession,
          maybeSelectPendingHashSession,
        }));

        eventBindings.on(diagBtn, 'click', (e) => {
          e.preventDefault();
          e.stopPropagation();
          void showDiagViewer({ opener: e.currentTarget });
        });
        eventBindings.on(diagCloseBtn, 'click', (e) => {
          e.preventDefault();
          e.stopPropagation();
          hideDiagViewer();
        });
        eventBindings.on(diagBackdrop, 'click', () => hideDiagViewer());
        eventBindings.on($("#newBtn"), 'click', async () => {
          newSessionDialogController.open();
        });
        eventBindings.on($("#chatEmptyNewBtn"), 'click', async () => {
          newSessionDialogController.open();
        });
        interruptController = codoxearInterrupt.createInterruptController(wiring.createInterruptOptions({
          sessionState,
          setToast,
          api,
          now: Date.now,
          setPollFastUntilMs,
          kickPoll,
        }));

        eventBindings.on($("#logoutBtnSide"), 'click', async () => {
          try {
            await api("/api/logout", { method: "POST" });
          } catch (e) {
            console.error("logout failed", e);
          } finally {
            if (appDisposed) return;
            cleanupApp();
            renderLogin(onAppAuthenticated || renderApp);
          }
        });

        eventBindings.on(toggleSidebarBtn, 'click', () => {
          if (isMobile()) {
            setSidebarOpen(!document.body.classList.contains("sidebar-open"));
            return;
          }
          setSidebarCollapsed(!document.body.classList.contains("sidebar-collapsed"));
        });
	        eventBindings.on(backdrop, 'click', () => setSidebarOpen(false));

        eventBindings.on(chat, "scroll", () => {
          transcriptView().observeScroll("handleScroll");
        });
        eventBindings.on(
          chat,
          "wheel",
          (e) => {
            transcriptView().observeScroll("handleWheel", e);
          },
          { passive: true }
        );
        eventBindings.on(
          chat,
          "touchstart",
          (e) => {
            transcriptView().observeScroll("handleTouchStart", e);
          },
          { passive: true }
        );
        eventBindings.on(
          chat,
          "touchmove",
          (e) => {
            // Finger moves down -> content scrolls up.
            transcriptView().observeScroll("handleTouchMove", e);
          },
          { passive: true }
        );
        // A scrollbar grab (or a drag inside the transcript that scrolls it)
        // begins before any scroll event, so it is the only evidence that the
        // movement a following scroll event reports belongs to the reader.
        eventBindings.on(
          chat,
          "pointerdown",
          () => {
            transcriptView().noteUserScroll();
          },
          { passive: true }
        );
        eventBindings.on(jumpBtn, 'click', () => {
          void jumpToLatest();
        });
        eventBindings.on(olderBtn, 'click', () => {
          void loadOlderMessages({ auto: false });
        });
        eventBindings.on(olderRetryBtn, 'click', () => {
          clearOlderLoadError();
          void loadOlderMessages({ auto: false });
        });

        const iosViewportController = CodoxearIOSViewport.createIOSViewportController(wiring.createIOSViewportOptions({
          windowTarget: window,
          documentTarget: document,
          navigatorTarget: navigator,
          textarea,
          isTextEntryElement,
          updateAppHeightVar,
          transcriptScrollRuntime,
          addAppEvent,
          requestAnimationFrame,
          setTimeout,
          clearTimeout,
        }));
        // Server draft sync. Created before the composer so the composer's
        // onDraftEdited seam can address it; its composer calls run only from
        // async reconciliations, well after both controllers exist.
        draftSyncController = codoxearDraftSync.createDraftSyncController(wiring.createDraftSyncOptions({
          sessionState,
          sessionCatalog,
          api,
          storageGetItem,
          storageSetItem,
          storageRemoveItem,
          getComposerText: () => (textarea ? textarea.value : ""),
          applyServerDraft: (sessionId, text) => {
            if (composerController) composerController.setDraftFromServer(sessionId, text);
          },
          resolveAppUrl,
          windowTarget: window,
          setTimeout,
          clearTimeout,
          consoleError: (...args) => console.error(...args),
        }));

        composerHistoryController = codoxearComposerHistory.createComposerHistoryController(wiring.createComposerHistoryOptions({
          textarea,
          sessionState,
          api,
        }));
        composerController = codoxearComposer.createComposerController(wiring.createComposerOptions({
          form,
          textarea,
          msgPh,
          modelPicker,
          composer,
          expandBtn,
          clearBtn,
          draftUndoBtn,
          composerStrip,
          sendBtn,
          sendChoice,
          sendChoiceBackdrop,
          sendChoiceNowBtn: $("#sendChoiceNow"),
          sendChoiceLaterBtn: $("#sendChoiceLater"),
          sendChoiceCancelBtn: $("#sendChoiceCancel"),
          sessionState,
          sessionCatalog,
          sessionLaunchFailed,
          quickSession: quickSessionController,
          getStagedAttachments: () => attachmentsController.getStagedAttachments(),
          isModalOpen: () => modalIsolationTargets.some(isModalTargetOpen),
          api,
          setToast,
          setPollFastUntilMs,
          kickPoll,
          sendText: async (raw, options) => {
            const sid = (options && options.sid) || sessionState.get("selected");
            const ok = await messageFlowController.sendText(raw, options);
            // Send success consumed the draft: clear the server-side copy.
            if (ok && sid && draftSyncController) draftSyncController.handleSendCleared(sid);
            return ok;
          },
          enqueueComposerText,
          prepareModalOpen,
          afterModalVisibilityChanged,
          restoreModalFocus,
          storageGetItem,
          storageSetItem,
          storageRemoveItem,
          onDraftEdited: (text) => {
            if (draftSyncController) draftSyncController.noteDraftEdited(text);
          },
          onAutoGrow: () => {
            if (transcriptScrollRuntime.snapshot().autoScroll) transcriptScrollRuntime.scheduleScrollToBottom();
          },
          requestFrame: (callback) => requestAnimationFrame(callback),
          getComputedStyle: (node) => getComputedStyle(node),
          activeElement: () => document.activeElement,
          isHTMLElement: (value) => value instanceof HTMLElement,
          now: () => Date.now(),
          consoleError: (...args) => console.error(...args),
          windowTarget: window,
          historyController: composerHistoryController,
          reviewCommentsStore,
          restateStore,
        }));

        const documentTarget = document;
        const windowTarget = window;
        const store = reviewCommentsStore;
        const { subscribeFileReviewSurface } = fileOpsController;
        const hintActive = () => hintModeController.isActive();
        // The image viewer can sit on top of the file viewer, where the file
        // viewer's own "nothing is blocking me" answer would be wrong.
        const selectionBlocked = () => hintActive() || imageViewerController.isOpen() || (isFileViewerOpen()
          ? fileOpsController.hasBlockingFileEditorModal() : modalIsolationTargets.some(isModalTargetOpen));
        function reviewShortcutBlocked(target) {
          if (selectionBlocked()) return true;
          if (target?.ownerDocument !== document) return Boolean(target?.closest?.('textarea, input, [contenteditable]'));
          if (isFileViewerOpen() && target?.closest?.('.monaco-editor')) return !fileOpsController.fileReviewEditorAvailable();
          return isTextEntryElement(target);
        }
        const readTranscriptSelection = CodoxearReviewSelection.createTranscriptReviewCapture(wiring.createTranscriptReviewCaptureOptions({ chatInner, documentTarget, sessionState }));
        reviewSelectionController = CodoxearReviewSelection.createReviewSelectionController(wiring.createReviewSelectionOptions({
          documentTarget, windowTarget, addAppEvent, store, sessionState,
          readSelection: () => isFileViewerOpen() ? fileReviewController?.readSelection() : readTranscriptSelection(),
          shortcutBlocked: reviewShortcutBlocked,
          selectionBlocked, hintActive,
          isSheet: () => window.matchMedia('(max-width: 700px), (pointer: coarse)').matches,
          viewportSnapshot: iosViewportController.viewportSnapshot,
          coarsePointer: () => window.matchMedia('(pointer: coarse)').matches,
          selectionDock: source => source === 'file'
            ? fileViewer.querySelector('.fileViewerHeader .actions')
            : composer.querySelector('.composerCtlStack'),
          subscribeViewport: iosViewportController.subscribeViewport,
        }));
        reviewMarginController = CodoxearReviewMargin.createReviewMarginController(wiring.createReviewMarginOptions({
          chat, chatInner, jumpBtn, store, sessionState, isFileViewerOpen, requestAnimationFrame, documentTarget, windowTarget, addAppEvent,
          subscribeTranscriptCommit, subscribeFileReviewSurface,
        }));
        reviewTrayController = CodoxearReviewTray.createReviewTrayController(wiring.createReviewTrayOptions({
          stagedTray: composer.querySelector('.stagedAttachments'),
          showToastAction: toastController.showAction,
          store, sessionState, documentTarget, windowTarget, addAppEvent,
          setComposerDraft: (sessionId, text) => {
            composerController.setDraftFromServer(sessionId, text);
            draftSyncController.noteDraftEdited(text);
          },
          insertComposerText: (sessionId, text) => {
            const value = composerController.insertComposerText(sessionId, text);
            if (value !== null) draftSyncController.noteDraftEdited(value);
            return value;
          },
          getComposerText: () => textarea.value,
          focusComposer: () => textarea.focus(),
          setToast, confirmAction: confirmApp,
          prepareInsert: async () => !isFileViewerOpen() || (await fileOpsController.requestHideFileViewer()),
          jumpToItem: async item => {
            if (item.source === 'file') return fileReviewController.jump(item);
            if (isFileViewerOpen() && !(await fileOpsController.requestHideFileViewer())) return false;
            const anchor = item.anchor.passages?.[0] || { ...item.anchor, exact: item.quote };
            if (!(await chatNavigationController.jumpToTranscriptAnchor(anchor, reviewMarginController.passageRect))) return false;
            reviewMarginController.flash(item.id);
            return true;
          },
        }));
        function handleReviewKey(event) {
          if (event.defaultPrevented || event.isComposing || selectionBlocked()) return;
          if (!(reviewSelectionController.handleKey(event) || (event.key === 'Escape' &&
            (reviewTrayController.handleEscape() || fileReviewController?.handleEscape())))) return;
          event.preventDefault();
          event.stopPropagation();
        }
        fileReviewController = CodoxearReviewFile.createFileReviewController(wiring.createFileReviewOptions({
          documentTarget, windowTarget, viewer: fileViewer, host: fileDiff, addAppEvent, sessionState, store,
          currentSurface: fileOpsController.currentFileReviewSurface,
          subscribeFileReviewSurface,
          openFile: fileOpsController.showFileViewer,
          canSelectEditor: fileOpsController.fileReviewEditorAvailable,
          refreshSelection: reviewSelectionController.refreshSelection,
          editComment: reviewSelectionController.edit,
          openComment: reviewSelectionController.open,
          resetSelection: reviewSelectionController.reset,
          openReview: reviewTrayController.open,
          closeReview: reviewTrayController.close,
          subscribeTheme: callback => themeController.subscribe(callback),
          handleReviewKey, selectionBlocked,
        }));
        addAppEvent(window, 'keydown', handleReviewKey, true);

        if (storageGetItem("codexweb.sidebarCollapsed") === "1") setSidebarCollapsed(true);
        if (storageGetItem("codexweb.sidebarOpen") === "1") setSidebarOpen(true);
        const sidebarResizeController = CodoxearSidebarResize.createSidebarResizeController(wiring.createSidebarResizeOptions({
          sidebarResizer,
          documentTarget: document,
          windowTarget: window,
          subscribeSidebarCollapsed,
          storageGetItem,
          storageSetItem,
          storageRemoveItem,
          onWidthChange: resizeComposer,
        }));
        activeSelectSession = (id) => sessionLifecycleController.selectSession(id);
        setActiveAppCleanup(cleanupApp);
        if (typeof window.__codoxearMarkBootstrapped === "function") window.__codoxearMarkBootstrapped();

	        (async () => {
	          try {
          const sessions = await refreshSessions();
          const hashed = sessionIdFromHash();
	            const remembered = storageGetItem("codexweb.selected");
	            const first = sessions && sessions.length ? (sessions.find(sessionSelectable) || {}).session_id || null : null;
	            const pick =
	              hashed && sessionSelectable(sessionCatalog.get("sessionIndex").get(hashed))
	                ? hashed
	                : remembered && sessionSelectable(sessionCatalog.get("sessionIndex").get(remembered))
	                  ? remembered
	                  : first;
	            if (pick) await sessionLifecycleController.selectSession(pick);
              void (async () => {
                try {
                  await refreshVoiceBackgroundState({ force: true, primeNotifications: true });
                } catch (e) {
                  if (e && e.status === 401) handleAppAuthLoss();
                  else console.error("initial voice and notification sync failed", e);
                }
              })();
          } catch (e) {
	            if (e && e.status === 401) {
              handleAppAuthLoss();
	              return;
	            }
	            console.error("initial refreshSessions failed", e);
	            setToast(`sessions error: ${e && e.message ? e.message : "unknown error"}`);
	          } finally {
              if (appDisposed) return;
	            resizeComposer();
              void updateSectionController.pageLoadCheck();

	            scheduleSessionsPoll();
            scheduleSecondaryPoll();
              addAppEvent(window, "hashchange", async () => {
                await sessionLifecycleController.selectSessionFromHash({ refreshIfMissing: true, deferIfMissing: true });
              });
              addAppEvent(window, "beforeunload", () => {
                cleanupApp();
              });
              addAppEvent(document, "visibilitychange", () => {
                if (appDisposed) return;
                if (document.visibilityState === "visible") {
                  networkStatusController.sync();
                  if (sessionState.get("selected")) messageFlowController.resumeLiveDelivery();
                  scheduleSessionsPoll(0);
                  scheduleSecondaryPoll(0);
                  return;
                }
                if (sessionState.get("selected")) kickPoll(messagePollDelayMs());
                scheduleSessionsPoll(sessionsPollDelayMs());
                scheduleSecondaryPoll(secondaryPollDelayMs());
              });
              addAppEvent(window, "online", () => {
                if (appDisposed) return;
                networkStatusController.reportSuccess();
                messageFlowController.resetMessagePollBackoff();
                pollingRuntime.resetStreaks();
                if (sessionState.get("selected")) {
                  messageFlowController.resumeLiveDelivery();
                  kickPoll(0);
                }
                scheduleSessionsPoll(0);
                scheduleSecondaryPoll(0);
              });
              addAppEvent(window, "offline", () => {
                if (appDisposed) return;
                networkStatusController.sync();
                messageFlowController.closeMessageEventSource();
                if (sessionState.get("selected")) kickPoll(messagePollDelayMs());
                scheduleSessionsPoll(sessionsPollDelayMs());
                scheduleSecondaryPoll(secondaryPollDelayMs());
              });
              addAppEvent(window, "pageshow", () => {
                if (!appDisposed) resumeAnnouncementRuntime({ resetSource: false });
              });
              addAppEvent(window, "online", () => {
                if (!appDisposed) resumeAnnouncementRuntime({ resetSource: true });
              });
              addAppEvent(window, "focus", () => {
                if (!appDisposed) resumeAnnouncementRuntime({ resetSource: false });
              });
	          }
	        })();
      }

    return Object.freeze({ renderApp, selectSession });
  }

const CodoxearEventBindings = { createEventBindings, createToastController, createApplicationComposition };

export { createEventBindings, createToastController, createApplicationComposition };
