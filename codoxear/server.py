#!/usr/bin/env python3
from __future__ import annotations

import base64
import errno
import hashlib
import hmac
import http.server
import os
import posixpath
import signal
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

from .agent_backend import normalize_agent_backend
from .auth import CookieAuthSettings
from .auth import load_or_create_hmac_secret as _load_or_create_hmac_secret_impl
from .auth import require_auth as _require_auth_impl
from .auth import set_auth_cookie as _set_auth_cookie_impl
from .auth import sign_cookie as _sign_cookie_impl
from .auth import verify_cookie as _verify_cookie_impl
from .client_file_paths import describe_session_cwd as _describe_session_cwd_impl
from .client_file_paths import list_session_relative_files as _list_session_relative_files_impl
from .client_file_paths import list_session_relative_file_entries as _list_session_relative_file_entries_impl
from .client_file_paths import resolve_client_file_path as _resolve_client_file_path_impl
from .client_file_paths import resolve_git_client_file_view as _resolve_git_client_file_view_impl
from .client_file_paths import resolve_git_existing_regular_file as _resolve_git_existing_regular_file_impl
from .client_file_paths import resolve_unique_bare_filename as _resolve_unique_bare_filename_impl
from . import rollout_log as _rollout_log
from .control_socket import ControlSocketCallError
from .control_socket import call_control_socket as _call_control_socket_impl
from .file_response import send_attachment_file_response as _send_attachment_file_response
from .file_complete import complete_session_path as _complete_session_path_impl
from .file_lock_runtime import file_write_lock as _file_write_lock_impl
from .file_response import send_inline_file_response as _send_inline_file_response_impl
from .file_response import single_byte_range as _single_byte_range
from .file_search import FILE_LIST_IGNORED_DIRS
from .file_search import FILE_SEARCH_LIMIT
from .file_search import file_search_score as _file_search_score
from .file_search import search_session_relative_files as _search_session_relative_files_impl
from .file_text import FILE_READ_MAX_BYTES
from .file_text import read_regular_file_prefix_no_symlink as _read_regular_file_prefix_no_symlink
from .file_text import read_text_file_strict as _read_text_file_strict
from .image_dimensions import read_image_dimensions as _read_image_dimensions
from .file_types import file_kind as _file_kind
from .file_upload import stage_uploaded_file as _stage_uploaded_file_impl
from . import git_ops as _git_ops
from .launch_config import LaunchConfigPaths
from .launch_config import LaunchRequestValidationError
from .launch_config import NewSessionLaunchRequest
from .launch_config import SUPPORTED_CC_REASONING_EFFORTS
from .launch_config import SUPPORTED_PI_REASONING_EFFORTS
from .launch_config import SUPPORTED_REASONING_EFFORTS
from .launch_config import display_pi_reasoning_effort as _launch_display_pi_reasoning_effort
from .launch_config import display_reasoning_effort as _launch_display_reasoning_effort
from .launch_config import fallback_codex_launch_defaults as _launch_fallback_codex_launch_defaults
from .launch_config import fallback_pi_launch_defaults as _launch_fallback_pi_launch_defaults
from .launch_config import normalize_requested_cc_reasoning_effort as _launch_normalize_requested_cc_reasoning_effort
from .launch_config import normalize_requested_model_provider as _launch_normalize_requested_model_provider
from .launch_config import normalize_requested_pi_reasoning_effort as _launch_normalize_requested_pi_reasoning_effort
from .launch_config import normalize_requested_preferred_auth_method as _launch_normalize_requested_preferred_auth_method
from .launch_config import normalize_requested_service_tier as _launch_normalize_requested_service_tier
from .launch_config import parse_new_session_launch_request as _launch_parse_new_session_launch_request
from .launch_config import provider_choice_for_settings as _launch_provider_choice_for_settings
from .launch_config import read_cc_launch_defaults as _launch_read_cc_launch_defaults
from .launch_config import read_codex_launch_defaults as _launch_read_codex_launch_defaults
from .launch_config import read_new_session_defaults as _launch_read_new_session_defaults
from .launch_config import read_pi_launch_defaults as _launch_read_pi_launch_defaults
from .launch_config import read_pi_reasoning_efforts_by_model as _launch_read_pi_reasoning_efforts_by_model
from .launch_ledger import launch_attempt_row as _launch_attempt_row_impl
from .launch_ledger import launch_attempt_transcript_for_session_id as _launch_attempt_transcript_for_session_id_impl
from .launch_ledger import launch_attempt_transcript_payload as _launch_attempt_transcript_payload_impl
from .launch_ledger import launch_failure_tail as _launch_failure_tail_impl
from .launch_ledger import latest_launch_attempt as _latest_launch_attempt_impl
from .launch_ledger import record_launch_attempt as _record_launch_attempt_impl
from .launch_ledger import submitted_user_messages as _submitted_user_messages_impl
from .launch_path_runtime import codex_trust_override_for_path as _codex_trust_override_for_path_impl
from .launch_path_runtime import load_env_file as _load_env_file_impl
from .launch_path_runtime import resolve_dir_target as _resolve_dir_target_impl
from .launch_defaults_runtime import launch_defaults_for_request as _launch_defaults_for_request_impl
from .launch_defaults_runtime import read_new_session_defaults_cached as _read_new_session_defaults_cached_impl
from .file_view import ClientFileView
from .file_view import download_disposition as _download_disposition
from .file_view import inspect_client_path as _inspect_client_path
from .file_view import inspect_downloadable_file as _inspect_downloadable_file
from .file_view import inspect_openable_file as _inspect_openable_file
from .file_view import read_client_file_view as _read_client_file_view
from .file_view import read_text_or_image as _read_text_or_image
from .media_preview import ensure_media_preview as _ensure_media_preview_impl
from .office_preview import ensure_office_preview as _ensure_office_preview_impl
from .cc_log import cc_user_text as _cc_user_text
from .cc_log import read_cc_run_settings as _read_cc_run_settings
from .message_cursor import MessageCursorError
from .message_cursor import attach_history_cursors as _attach_history_cursors_impl
from .message_cursor import decode_message_cursor as _decode_message_cursor_impl
from .message_cursor import decode_message_cursor_target as _decode_message_cursor_target_impl
from .message_cursor import encode_message_cursor as _encode_message_cursor_impl
from .transcript_search import TRANSCRIPT_SEARCH_MAX_LINE_BYTES
from .transcript_search import clip_search_match_text as _clip_search_match_text
from .transcript_search import search_chat_log_bounded as _search_chat_log_bounded
from .path_runtime import expanduser_path as _expanduser_path_impl
from .path_runtime import require_existing_file as _require_existing_file_impl
from .path_runtime import resolve_existing_absolute_file as _resolve_existing_absolute_file_impl
from .path_runtime import resolve_existing_session_file as _resolve_existing_session_file_impl
from .path_runtime import resolve_session_cwd as _resolve_session_cwd_impl
from .path_runtime import resolve_session_path as _resolve_session_path_impl
from .path_runtime import resolve_under as _resolve_under_impl
from .pi_log import pi_user_text as _pi_user_text
from .pi_log import read_pi_run_settings as _read_pi_run_settings
from . import quick_workspace
from .process_runtime import terminate_process as _terminate_process_impl
from .process_runtime import terminate_process_group as _terminate_process_group_impl
from .session_cleaners import clean_alias as _clean_alias_impl
from .session_cleaners import clean_dependency_session_id as _clean_dependency_session_id_impl
from .session_cleaners import clean_optional_text as _clean_optional_text_impl
from .session_cleaners import clean_priority_offset as _clean_priority_offset_impl
from .session_cleaners import clean_recent_cwd as _clean_recent_cwd_impl
from .session_cleaners import clean_snooze_until as _clean_snooze_until_impl
from .session_discovery import DiscoveryResult
from .session_discovery import discover_sessions as _discover_sessions
from .session_errors import SessionCommitUnknownError
from .session_errors import SessionInjectionError
from .session_errors import SessionLaunchError
from .session_errors import SessionNotReadyError
from .session_errors import SessionTextRequiredError
from .session_launcher import drain_stream as _drain_stream_impl
from .session_launcher import wait_for_spawned_broker_meta as _wait_for_spawned_broker_meta_impl
from .session_launcher import wait_or_raise as _wait_or_raise_impl
from .session_log_metadata import find_new_session_log as _find_new_session_log_metadata_impl
from .session_log_metadata import find_session_log_for_session_id as _find_session_log_for_session_id_metadata_impl
from .session_log_metadata import iter_session_logs_for_backend as _iter_session_logs_for_backend_impl
from .session_log_metadata import read_run_settings_from_log as _read_run_settings_from_log_impl
from .session_log_metadata import read_session_meta as _read_session_meta_impl
from .session_log_metadata import read_session_meta_or_none as _read_session_meta_or_none_impl
from .session_log_metadata import sessions_dir_for_backend as _sessions_dir_for_backend_impl
from .session_log_metadata import turn_context_run_settings as _turn_context_run_settings_impl
from .session_log_projection import LogDerivedSessionObservation
from .session_resume import coerce_main_thread_log as _coerce_main_thread_log_impl
from .session_resume import first_user_message_preview_from_log as _first_user_message_preview_from_log_impl
from .session_resume import list_resume_candidates_for_cwd as _list_resume_candidates_for_cwd_impl
from .session_refresh import broker_tail_has_session_detach_marker as _broker_tail_has_session_detach_marker
from .session_resume import resume_candidate_from_log as _resume_candidate_from_log_impl
from .session_listing import clip01 as _listing_clip01
from .session_listing import sidebar_time_priority_from_elapsed_seconds as _listing_sidebar_time_priority_from_elapsed_seconds
from .session_manager_bootstrap import create_voice_push_coordinator as _create_voice_push_coordinator_impl
from .session_manager_bootstrap import input_lock_for_session as _input_lock_for_session_impl
from .session_manager_bootstrap import load_manager_persistent_state as _load_manager_persistent_state_impl
from .session_manager_bootstrap import broker_watchdog_loop as _broker_watchdog_loop_impl
from .session_manager_bootstrap import queue_loop as _queue_loop_impl
from .session_manager_bootstrap import seed_manager_in_memory_state as _seed_manager_in_memory_state_impl
from .session_manager_bootstrap import start_manager_worker_threads as _start_manager_worker_threads_impl
from .session_manager_bootstrap import unattended_loop as _unattended_loop_impl
from .session_manager_bootstrap import voice_push_scan_loop as _voice_push_scan_loop_impl
from .session_manager_discovery import discover_existing_for_manager as _discover_existing_for_manager_impl
from .session_manager_discovery import discover_existing_if_stale_for_manager as _discover_existing_if_stale_for_manager_impl
from . import session_manager_core_methods as _core_methods
from . import session_manager_factories as _factories
from .session_manager_factories import build_session_manager_coordinator_graph as _build_session_manager_coordinator_graph
from .session_manager_factories import session_manager_coordinator_deps as _session_manager_coordinator_deps
from .session_manager_store import create_session_store as _create_session_store_impl
from .session_manager_store_attrs import load_store_attr as _load_store_attr
from .session_manager_store_attrs import save_dict_store_attr as _save_dict_store_attr
from .session_manager_store_attrs import save_pending_attachment_ids_attr as _save_pending_attachment_ids_attr
from .session_manager_store_attrs import save_set_store_attr as _save_set_store_attr
from .session_manager_store_attrs import store_backed_attr as _store_backed_attr
from .session_manager_store import session_store_for_manager as _session_store_for_manager_impl
from .session_manager_store import session_store_paths as _session_store_paths_impl
from .session_model import Session
from .session_registry import registry_backed_attr as _registry_backed_attr
from .session_registry import session_coordinator_lazy_init_lock as _session_coordinator_lazy_init_lock
from .session_registry import session_registry_for_manager as _session_registry_for_manager
from .session_runtime import RuntimeStatus
from .session_runtime import clear_session_confirmed_send_boundary as _clear_session_confirmed_send_boundary
from .session_runtime import consume_session_confirmed_send_boundary as _consume_session_confirmed_send_boundary
from .session_runtime import log_path_size_or_none as _log_path_size_or_none
from .session_runtime import reset_session_log_caches as _reset_session_log_caches_impl
from .session_runtime import session_run_settings_from_meta as _session_run_settings_from_meta_impl
from .session_runtime import session_transport_from_meta as _session_transport_from_meta_impl
from .session_runtime import broker_busy_queue as _runtime_broker_busy_queue
from .session_runtime import broker_interrupted_idle as _runtime_broker_interrupted_idle
from .session_runtime import broker_runtime_state as _runtime_broker_state
from .session_runtime import resolve_runtime_status as _resolve_runtime_status
from .session_runtime import select_runtime_token as _select_runtime_token
from .rest_mode import RestMode
from .server_handler import make_server_handler
from .server_http import BadRequestError
from .server_http import RequestPayloadTooLargeError
from .server_http import handle_route_exception as _handle_route_exception_impl
from .server_http import is_client_disconnect as _is_client_disconnect_impl
from .server_http import json_response as _json_response_impl
from .server_http import json_response_with_etag as _json_response_with_etag_impl
from .server_http import read_body as _read_body_impl
from .server_main import ThreadingHTTPServer
from .server_main import ThreadingHTTPServerV6
from .server_main import run_main as _run_server_main
from .server_metrics import metrics_snapshot as _metrics_snapshot_impl
from .server_metrics import record_metric as _record_metric_impl
from .server_route_deps import ServerRouteDepsFactory
from .server_config import build_server_config as _build_server_config
from .server_config import export_server_config as _export_server_config
from .server_routing import match_session_route as _match_session_route_impl
from .server_routing import normalize_url_prefix as _normalize_url_prefix_impl
from .server_routing import strip_url_prefix as _strip_url_prefix_impl
from .static_routes import CONTENT_SECURITY_POLICY
from .static_routes import FRONTEND_ASSET_FILES
from .static_routes import STATIC_ASSET_VERSION_FILES
from .static_routes import STATIC_ASSET_VERSION_PLACEHOLDER
from .static_routes import STATIC_ATTACH_MAX_BYTES_PLACEHOLDER
from .static_routes import STATIC_DIR
from .static_routes import TOP_LEVEL_STATIC_ASSETS
from .static_routes import read_static_bytes as _read_static_bytes_impl
from .static_routes import static_asset_version as _static_asset_version
from .static_routes import static_cache_control_headers as _static_cache_control_headers_impl
from .system_dependencies import resolve_executable
from .tmux_order_sync import TmuxOrderSync as _TmuxOrderSync
from .tmux_runtime import tmux_available as _tmux_available_impl
from .tmux_runtime import tmux_pane_snapshot as _tmux_pane_snapshot_impl
from .util import append_launch_attempt as _append_launch_attempt
from .util import find_new_session_log as _find_new_session_log_impl
from .util import find_session_log_for_session_id as _find_session_log_for_session_id_impl
from .util import is_subagent_session_meta as _is_subagent_session_meta
from .util import iter_session_logs as _iter_session_logs_impl
from .util import now as _now
from .sidecar_metadata import log_invalid as _log_invalid_sidecar_metadata
from .sidecar_metadata import read_metadata as _read_sidecar_metadata
from .session_snapshot_restore import SnapshotRestoreDeps
from .session_snapshot_restore import SnapshotRestoreRequest
from .session_snapshot_restore import restore_snapshot as _restore_snapshot_impl
from .session_snapshot_routes import public_snapshot as _public_snapshot
from .util import pid_alive as _pid_alive
from .util import process_group_alive as _process_group_alive
from .util import proc_find_open_rollout_log as _proc_find_open_rollout_log
from .util import read_launch_attempts as _read_launch_attempts
from .util import redact_launch_failure_text as _redact_launch_failure_text
from .util import redacted_launch_attempt_persist_record as _redacted_launch_attempt_persist_record
from .util import read_jsonl_from_offset as _read_jsonl_from_offset_impl
from .util import read_session_meta_payload as _read_session_meta_payload_impl
from .util import session_id_from_rollout_path as _session_id_from_rollout_path
from .util import subagent_parent_thread_id as _subagent_parent_thread_id
from .unattended import UNATTENDED_PROMPT_PREFIX as _UNATTENDED_PROMPT_PREFIX
from .unattended import UnattendedStore
from .unattended import load_unattended_prompt as _load_unattended_prompt
from .unattended import save_unattended_prompt as _save_unattended_prompt
from .unattended import clean_unattended_cooldown_minutes as _clean_unattended_cooldown_minutes_impl
from .unattended import clean_unattended_remaining_injections as _clean_unattended_remaining_injections_impl
from .voice_push import VoicePushCoordinator


_load_env_file = _load_env_file_impl
_normalize_url_prefix = _normalize_url_prefix_impl
_match_session_route = _match_session_route_impl
_strip_url_prefix = _strip_url_prefix_impl


_SERVER_CONFIG = _build_server_config()
_export_server_config(globals(), _SERVER_CONFIG)

def _static_cache_control_headers(*, versioned: bool, is_html: bool) -> dict[str, str]:
    return _static_cache_control_headers_impl(versioned=versioned, is_html=is_html)


UNATTENDED_PROMPT_PREFIX = _UNATTENDED_PROMPT_PREFIX


def _clean_unattended_cooldown_minutes(raw: Any) -> int:
    return _clean_unattended_cooldown_minutes_impl(raw, default_idle_minutes=UNATTENDED_DEFAULT_IDLE_MINUTES)


def _clean_unattended_remaining_injections(raw: Any, *, allow_zero: bool) -> int:
    return _clean_unattended_remaining_injections_impl(
        raw,
        default_max_injections=UNATTENDED_DEFAULT_MAX_INJECTIONS,
        allow_zero=allow_zero,
    )

_METRICS_LOCK = threading.Lock()
_METRICS: dict[str, list[float]] = {}
_FILE_WRITE_LOCKS_LOCK = threading.Lock()
_FILE_WRITE_LOCKS: dict[str, tuple[threading.Lock, int]] = {}
_TMUX_AVAILABLE_CACHE: tuple[float, bool] | None = None
_TMUX_AVAILABLE_CACHE_LOCK = threading.Lock()
_TMUX_ORDER_SYNC_LOCK = threading.Lock()
_TMUX_ORDER_SYNC: Any = None
_LAUNCH_DEFAULTS_CACHE: tuple[tuple[tuple[str, bool, int | None, int | None], ...], dict[str, Any]] | None = None
_LAUNCH_DEFAULTS_CACHE_LOCK = threading.Lock()


def _file_write_lock(path: Path) -> Any:
    return _file_write_lock_impl(path, locks_lock=_FILE_WRITE_LOCKS_LOCK, locks=_FILE_WRITE_LOCKS)


def _record_metric(name: str, value_ms: float) -> None:
    return _record_metric_impl(
        name,
        value_ms,
        metrics_lock=_METRICS_LOCK,
        metrics=_METRICS,
        metrics_window=METRICS_WINDOW,
    )


def _metrics_snapshot() -> dict[str, dict[str, float | int]]:
    return _metrics_snapshot_impl(metrics_lock=_METRICS_LOCK, metrics=_METRICS)


def _wait_or_raise(proc: subprocess.Popen[bytes], *, label: str, timeout_s: float = 1.5) -> None:
    return _wait_or_raise_impl(proc, label=label, timeout_s=timeout_s)


_drain_stream = _drain_stream_impl


def _tmux_available() -> bool:
    global _TMUX_AVAILABLE_CACHE

    def _set_cache(value: tuple[float, bool]) -> None:
        global _TMUX_AVAILABLE_CACHE
        _TMUX_AVAILABLE_CACHE = value

    return _tmux_available_impl(
        ttl_seconds=TMUX_AVAILABLE_TTL_SECONDS,
        cache_lock=_TMUX_AVAILABLE_CACHE_LOCK,
        get_cache=lambda: _TMUX_AVAILABLE_CACHE,
        set_cache=_set_cache,
        which=resolve_executable,
        now=time.time,
    )


def _wait_for_spawned_broker_meta(spawn_nonce: str, *, timeout_s: float = TMUX_META_WAIT_SECONDS) -> dict[str, Any]:
    return _wait_for_spawned_broker_meta_impl(spawn_nonce, sock_dir=SOCK_DIR, timeout_s=timeout_s)


def _tmux_pane_snapshot(tmux_bin: str, *, pane_id: str | None = None, window: str | None = None) -> dict[str, Any]:
    return _tmux_pane_snapshot_impl(
        tmux_bin,
        tmux_session_name=TMUX_SESSION_NAME,
        pane_id=pane_id,
        window=window,
        run=subprocess.run,
    )


def _tmux_order_log(message: str) -> None:
    try:
        sys.stderr.write(message + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def _tmux_order_sync() -> Any:
    global _TMUX_ORDER_SYNC
    with _TMUX_ORDER_SYNC_LOCK:
        if _TMUX_ORDER_SYNC is None:
            _TMUX_ORDER_SYNC = _TmuxOrderSync(
                default_session=TMUX_SESSION_NAME,
                tmux_available=_tmux_available,
                which_tmux=resolve_executable,
                run=subprocess.run,
                log=_tmux_order_log,
            )
        return _TMUX_ORDER_SYNC


def _note_tmux_order_generation(rows: list[dict[str, Any]]) -> None:
    """Hand one session-listing generation to the tmux order mirror.

    Called from the listing route with the exact array the browser will render,
    so tmux follows what the sidebar shows rather than a second opinion about
    priority. Never raises into the request path.
    """
    try:
        _tmux_order_sync().note_generation(rows)
    except Exception as exc:
        _tmux_order_log(f"tmux-order: generation rejected: {type(exc).__name__}: {exc}")


def _record_launch_attempt(record: dict[str, Any]) -> dict[str, Any]:
    return _record_launch_attempt_impl(record, path=LAUNCH_ATTEMPTS_PATH, stderr=sys.stderr)


def _latest_launch_attempt(launch_id: str) -> dict[str, Any] | None:
    return _latest_launch_attempt_impl(launch_id, path=LAUNCH_ATTEMPTS_PATH)


_submitted_user_messages = _submitted_user_messages_impl
_launch_failure_tail = _launch_failure_tail_impl
_launch_attempt_transcript_payload = _launch_attempt_transcript_payload_impl


def _launch_attempt_transcript_for_session_id(session_id: str, *, max_bytes: int | None = None) -> dict[str, Any] | None:
    return _launch_attempt_transcript_for_session_id_impl(
        session_id,
        path=LAUNCH_ATTEMPTS_PATH,
        default_agent_backend=DEFAULT_AGENT_BACKEND,
        unattended_default_idle_minutes=UNATTENDED_DEFAULT_IDLE_MINUTES,
        unattended_default_max_injections=UNATTENDED_DEFAULT_MAX_INJECTIONS,
        max_bytes=max_bytes,
    )


def _launch_attempt_row(record: dict[str, Any]) -> dict[str, Any] | None:
    return _launch_attempt_row_impl(
        record,
        default_agent_backend=DEFAULT_AGENT_BACKEND,
        unattended_default_idle_minutes=UNATTENDED_DEFAULT_IDLE_MINUTES,
        unattended_default_max_injections=UNATTENDED_DEFAULT_MAX_INJECTIONS,
        quick_root=QUICK_DIR,
    )


def _terminate_process_group(root_pid: int, *, wait_seconds: float = 1.0) -> bool:
    return _terminate_process_group_impl(
        root_pid,
        process_group_alive=_process_group_alive,
        now=_now,
        sleep=time.sleep,
        wait_seconds=wait_seconds,
    )


def _terminate_process(pid: int, *, wait_seconds: float = 1.0) -> bool:
    return _terminate_process_impl(
        pid,
        pid_alive=_pid_alive,
        now=_now,
        sleep=time.sleep,
        wait_seconds=wait_seconds,
    )


def _unlink_quiet(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return


def _sock_error_definitely_stale(exc: BaseException) -> bool:
    if isinstance(exc, (FileNotFoundError, ConnectionRefusedError)):
        return True
    if isinstance(exc, OSError):
        return exc.errno in (errno.ENOENT, errno.ECONNREFUSED, errno.ENOTSOCK)
    return False


def _ensure_media_preview(path: Path, kind: str) -> Path:
    return _ensure_media_preview_impl(path, kind=kind, preview_dir=MEDIA_PREVIEW_DIR)


def _ensure_office_preview(path: Path) -> Path:
    return _ensure_office_preview_impl(path, preview_dir=OFFICE_PREVIEW_DIR)


_is_client_disconnect = _is_client_disconnect_impl


def _handle_route_exception(handler: http.server.BaseHTTPRequestHandler, exc: BaseException) -> None:
    return _handle_route_exception_impl(handler, exc, json_response=_json_response)


def _json_response(handler: http.server.BaseHTTPRequestHandler, status: int, obj: Any) -> None:
    return _json_response_impl(handler, status, obj, set_auth_cookie=_set_auth_cookie)


def _json_response_with_etag(handler: http.server.BaseHTTPRequestHandler, obj: Any) -> None:
    return _json_response_with_etag_impl(handler, obj, sha256_hex=_sha256_hex, set_auth_cookie=_set_auth_cookie)


_read_body = _read_body_impl


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_or_create_hmac_secret() -> bytes:
    return _load_or_create_hmac_secret_impl(app_dir=APP_DIR, secret_path=HMAC_SECRET_PATH)




def _cookie_auth_settings() -> CookieAuthSettings:
    return CookieAuthSettings(
        cookie_name=COOKIE_NAME,
        cookie_path=COOKIE_PATH,
        cookie_expires=COOKIE_EXPIRES,
        cookie_secure=COOKIE_SECURE,
        secret=HMAC_SECRET,
    )


def _sign_cookie(payload: dict[str, Any]) -> str:
    return _sign_cookie_impl(payload, secret=HMAC_SECRET)


def _verify_cookie(value: str) -> dict[str, Any] | None:
    return _verify_cookie_impl(value, secret=HMAC_SECRET)




def _encode_message_cursor(*, kind: str, session: "Session", pos: int) -> str:
    return _encode_message_cursor_impl(kind=kind, session=session, pos=pos, secret=HMAC_SECRET)


def _decode_live_cursor(token: str, session: "Session") -> int:
    """Resolve this transcript's own live cursor to a committed position.

    Used by read acknowledgement: the cursor is signed for one transcript, so a
    replacement transcript (Pi ``/new``) or another session's cursor cannot
    acknowledge this one's content.
    """
    return _decode_message_cursor_impl(token, kind="live", session=session, secret=HMAC_SECRET)


def _decode_message_cursor(token: str, *, kind: str, session: "Session") -> int:
    return _decode_message_cursor_impl(token, kind=kind, session=session, secret=HMAC_SECRET)


def _decode_message_cursor_target(token: str, *, kind: str, session: "Session") -> tuple[Path, int]:
    from .transcript_search import session_log_paths_for_search

    paths = session_log_paths_for_search(
        session.log_path,
        agent_backend=getattr(session, "agent_backend", None),
        session_id=session.thread_id,
    ) if session.log_path else []
    return _decode_message_cursor_target_impl(
        token,
        kind=kind,
        session=session,
        allowed_log_paths=paths,
        secret=HMAC_SECRET,
    )

def _require_auth(handler: http.server.BaseHTTPRequestHandler) -> bool:
    return _require_auth_impl(handler, settings=_cookie_auth_settings(), verify=_verify_cookie)


def _set_auth_cookie(handler: http.server.BaseHTTPRequestHandler) -> None:
    _set_auth_cookie_impl(handler, settings=_cookie_auth_settings())

_PASSWORD_CACHE: str | None = None


def _require_password() -> str:
    global _PASSWORD_CACHE
    if _PASSWORD_CACHE is not None:
        return _PASSWORD_CACHE
    pw_raw = os.environ.get("CODEX_WEB_PASSWORD")
    pw = str(pw_raw).strip() if pw_raw is not None else ""
    if not pw:
        raise RuntimeError("CODEX_WEB_PASSWORD is required (set it in .env)")
    _PASSWORD_CACHE = pw
    return pw


def _password_hash() -> str:
    return _sha256_hex(_require_password().encode("utf-8"))


def _is_same_password(pw: str) -> bool:
    return hmac.compare_digest(_sha256_hex(pw.encode("utf-8")), _password_hash())


def _is_immutable_upload(path: Path) -> bool:
    try:
        path.resolve().relative_to(UPLOAD_DIR.resolve())
    except (OSError, ValueError):
        return False
    return True


def _send_inline_file_response(
    handler: http.server.BaseHTTPRequestHandler,
    path: Path,
    content_type: str,
    *,
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    _send_inline_file_response_impl(
        handler,
        path,
        content_type,
        immutable=_is_immutable_upload(path),
        extra_headers=extra_headers,
    )


_resolve_under = _resolve_under_impl
_expanduser_path = _expanduser_path_impl
_resolve_session_cwd = _resolve_session_cwd_impl
_resolve_session_path = _resolve_session_path_impl
_require_existing_file = _require_existing_file_impl
_resolve_existing_session_file = _resolve_existing_session_file_impl
_resolve_existing_absolute_file = _resolve_existing_absolute_file_impl


def _resolve_git_path(cwd: Path, raw_path: str) -> tuple[Path, Path, str]:
    return _git_ops.resolve_git_path(cwd, raw_path, run_git_func=_run_git, timeout_s=GIT_DIFF_TIMEOUT_SECONDS)


def _git_head_blob_oid(cwd: Path, rel: str) -> str | None:
    return _git_ops.git_head_blob_oid(cwd, rel, run_git_func=_run_git, timeout_s=GIT_DIFF_TIMEOUT_SECONDS)

_resolve_unique_bare_filename = _resolve_unique_bare_filename_impl


def _list_session_relative_files(base: Path) -> list[str]:
    return _list_session_relative_files_impl(base, expanduser_path=_expanduser_path)


def _list_session_relative_file_entries(base: Path) -> list[dict[str, Any]]:
    return _list_session_relative_file_entries_impl(base, expanduser_path=_expanduser_path)


def _run_git(
    cwd: Path,
    args: list[str],
    *,
    timeout_s: float,
    max_bytes: int,
    literal_pathspecs: bool = False,
    decode_errors: str = "replace",
) -> str:
    return _git_ops.run_git(
        cwd,
        args,
        timeout_s=timeout_s,
        max_bytes=max_bytes,
        literal_pathspecs=literal_pathspecs,
        decode_errors=decode_errors,
    )


_resolve_dir_target = _resolve_dir_target_impl
_codex_trust_override_for_path = _codex_trust_override_for_path_impl


def _require_git_repo(cwd: Path) -> None:
    _git_ops.require_git_repo(cwd, run_git_func=_run_git, timeout_s=GIT_DIFF_TIMEOUT_SECONDS)

def _git_repo_root(cwd: Path) -> Path | None:
    return _git_ops.git_repo_root(cwd, run_git_func=_run_git, timeout_s=GIT_DIFF_TIMEOUT_SECONDS)

def _search_session_relative_files(base: Path, *, query: str, limit: int = FILE_SEARCH_LIMIT) -> dict[str, Any]:
    return _search_session_relative_files_impl(base, query=query, limit=limit, git_root_func=_git_repo_root)


def _complete_session_path(base: Path, *, token: str, limit: int, prefix_only: bool = False):
    return _complete_session_path_impl(base, token=token, limit=limit, prefix_only=prefix_only)


def _describe_session_cwd(cwd: Path) -> dict[str, Any]:
    return _describe_session_cwd_impl(cwd, git_repo_root=_git_repo_root, current_git_branch=_current_git_branch)


_default_worktree_path = _git_ops.default_worktree_path

def _create_git_worktree(source_cwd: Path, worktree_branch: str) -> Path:
    return _git_ops.create_git_worktree(source_cwd, worktree_branch, git_repo_root_func=_git_repo_root, timeout_s=GIT_WORKTREE_TIMEOUT_SECONDS)

_split_git_nul_paths = _git_ops.split_git_nul_paths
_parse_git_numstat = _git_ops.parse_git_numstat

def _stage_uploaded_file(session_id: str, filename: str, raw: bytes, *, max_bytes: int = ATTACH_UPLOAD_MAX_BYTES) -> Path:
    return _stage_uploaded_file_impl(
        session_id,
        filename,
        raw,
        upload_dir=UPLOAD_DIR,
        now_fn=_now,
        max_bytes=max_bytes,
    )


_clean_alias = _clean_alias_impl
_clean_recent_cwd = _clean_recent_cwd_impl
_clip01 = _listing_clip01
_clean_priority_offset = _clean_priority_offset_impl
_clean_snooze_until = _clean_snooze_until_impl
_clean_dependency_session_id = _clean_dependency_session_id_impl
_clean_optional_text = _clean_optional_text_impl


def _launch_config_paths() -> LaunchConfigPaths:
    return LaunchConfigPaths(
        codex_config_path=CODEX_CONFIG_PATH,
        models_cache_path=MODELS_CACHE_PATH,
        pi_settings_path=PI_SETTINGS_PATH,
        pi_models_path=PI_MODELS_PATH,
        pi_auth_path=PI_AUTH_PATH,
        cc_settings_path=CC_SETTINGS_PATH,
    )


_display_reasoning_effort = _launch_display_reasoning_effort
_display_pi_reasoning_effort = _launch_display_pi_reasoning_effort


def _read_pi_reasoning_efforts_by_model() -> dict[str, list[str]]:
    return _launch_read_pi_reasoning_efforts_by_model(_launch_config_paths())


def _normalize_requested_pi_reasoning_effort(
    value: Any,
    *,
    model_provider: str | None = None,
    model: str | None = None,
    reasoning_efforts_by_model: Mapping[str, list[str]] | None = None,
) -> str | None:
    return _launch_normalize_requested_pi_reasoning_effort(
        value,
        model_provider=model_provider,
        model=model,
        reasoning_efforts_by_model=reasoning_efforts_by_model,
        paths=_launch_config_paths(),
    )


_normalize_requested_cc_reasoning_effort = _launch_normalize_requested_cc_reasoning_effort
_normalize_requested_model_provider = _launch_normalize_requested_model_provider
_normalize_requested_service_tier = _launch_normalize_requested_service_tier
_normalize_requested_preferred_auth_method = _launch_normalize_requested_preferred_auth_method
_provider_choice_for_settings = _launch_provider_choice_for_settings


def _sidebar_time_priority_from_elapsed_seconds(elapsed_s: float) -> float:
    return _listing_sidebar_time_priority_from_elapsed_seconds(
        elapsed_s,
        half_life_seconds=SIDEBAR_PRIORITY_HALF_LIFE_SECONDS,
        bucket_seconds=SIDEBAR_PRIORITY_BUCKET_SECONDS,
    )


# Branch names change on checkout, which is a human-scale event; a listing
# asks once per session on every poll, and one git subprocess per session per
# poll is pure process-spawn overhead. A short TTL keeps the sidebar honest
# while collapsing a burst of polls (and the several callers inside one
# listing) onto one spawn.
_GIT_BRANCH_CACHE_TTL_SECONDS = 2.0
_git_branch_cache: dict[str, tuple[float, str | None]] = {}
_git_branch_cache_lock = threading.Lock()


def _current_git_branch(cwd: Path) -> str | None:
    key = str(cwd)
    now_ts = time.monotonic()
    with _git_branch_cache_lock:
        cached = _git_branch_cache.get(key)
        if cached is not None and (now_ts - cached[0]) < _GIT_BRANCH_CACHE_TTL_SECONDS:
            return cached[1]
    branch = _git_ops.current_git_branch(cwd, run_git_func=_run_git, timeout_s=GIT_DIFF_TIMEOUT_SECONDS)
    with _git_branch_cache_lock:
        if len(_git_branch_cache) > 256:
            _git_branch_cache.clear()
        _git_branch_cache[key] = (now_ts, branch)
    return branch


def _resolve_git_client_file_view(*, session_id: str, raw_path: str) -> tuple[Path, str, ClientFileView]:
    return _resolve_git_client_file_view_impl(
        session_id=session_id,
        raw_path=raw_path,
        refresh_session_meta=MANAGER.refresh_session_meta,
        get_session=MANAGER.get_session,
        resolve_session_cwd=_resolve_session_cwd,
        resolve_git_path=_resolve_git_path,
        read_client_file_view=_read_client_file_view,
    )


def _resolve_git_existing_regular_file(*, session_id: str, raw_path: str) -> tuple[Path, str]:
    return _resolve_git_existing_regular_file_impl(
        session_id=session_id,
        raw_path=raw_path,
        refresh_session_meta=MANAGER.refresh_session_meta,
        get_session=MANAGER.get_session,
        resolve_session_cwd=_resolve_session_cwd,
        resolve_git_path=_resolve_git_path,
        require_existing_file=_require_existing_file,
    )


def _resolve_client_file_path(*, session_id: str, raw_path: str) -> Path:
    return _resolve_client_file_path_impl(
        session_id=session_id,
        raw_path=raw_path,
        refresh_session_meta=MANAGER.refresh_session_meta,
        get_session=MANAGER.get_session,
        files_get=lambda tracked_session_id: MANAGER.files_get(tracked_session_id),
        expanduser_path=_expanduser_path,
        resolve_session_cwd=_resolve_session_cwd,
        run_git=_run_git,
        git_timeout_s=GIT_DIFF_TIMEOUT_SECONDS,
    )


def _sessions_dir_for_backend(agent_backend: str) -> Path:
    return _sessions_dir_for_backend_impl(
        agent_backend,
        codex_sessions_dir=CODEX_SESSIONS_DIR,
        pi_sessions_dir=PI_SESSIONS_DIR,
        cc_sessions_dir=CC_SESSIONS_DIR,
        oar_sessions_dir=APP_DIR / "sessions" / "oar",
    )


def _iter_session_logs(*, agent_backend: str = "codex") -> list[Path]:
    return _iter_session_logs_for_backend_impl(
        agent_backend=agent_backend,
        sessions_dir_for_backend_func=_sessions_dir_for_backend,
        iter_session_logs=_iter_session_logs_impl,
    )


def _find_session_log_for_session_id(session_id: str, *, agent_backend: str = "codex") -> Path | None:
    return _find_session_log_for_session_id_metadata_impl(
        session_id,
        agent_backend=agent_backend,
        sessions_dir_for_backend_func=_sessions_dir_for_backend,
        find_session_log_for_session_id_func=_find_session_log_for_session_id_impl,
    )


def _find_new_session_log(
    *,
    agent_backend: str = "codex",
    after_ts: float,
    preexisting: set[Path],
    timeout_s: float = 15.0,
) -> tuple[str, Path] | None:
    return _find_new_session_log_metadata_impl(
        agent_backend=agent_backend,
        after_ts=after_ts,
        preexisting=preexisting,
        timeout_s=timeout_s,
        sessions_dir_for_backend_func=_sessions_dir_for_backend,
        find_new_session_log_func=_find_new_session_log_impl,
    )


def _read_jsonl_from_offset(path: Path, offset: int, max_bytes: int = 2 * 1024 * 1024) -> tuple[list[dict[str, Any]], int]:
    return _read_jsonl_from_offset_impl(path, offset, max_bytes=max_bytes)


def _read_session_meta(log_path: Path, *, agent_backend: str | None = None) -> dict[str, Any]:
    return _read_session_meta_impl(
        log_path,
        agent_backend=agent_backend,
        pi_sessions_dir=PI_SESSIONS_DIR,
        cc_sessions_dir=CC_SESSIONS_DIR,
        oar_sessions_dir=APP_DIR / "sessions" / "oar",
        read_session_meta_payload=_read_session_meta_payload_impl,
    )


_INVALID_SESSION_META_WARNINGS: set[tuple[str, str]] = set()


def _read_session_meta_or_none(log_path: Path, *, agent_backend: str | None = None, context: str) -> dict[str, Any] | None:
    return _read_session_meta_or_none_impl(
        log_path,
        agent_backend=agent_backend,
        context=context,
        read_session_meta_func=_read_session_meta,
        invalid_warnings=_INVALID_SESSION_META_WARNINGS,
        stderr=sys.stderr,
    )


def _turn_context_run_settings(payload: Any) -> tuple[str | None, str | None]:
    return _turn_context_run_settings_impl(
        payload,
        clean_optional_text=_clean_optional_text,
        display_reasoning_effort=_display_reasoning_effort,
    )


def _read_run_settings_from_log(log_path: Path, *, agent_backend: str = "codex") -> tuple[str | None, str | None, str | None]:
    return _read_run_settings_from_log_impl(
        log_path,
        agent_backend=agent_backend,
        read_pi_run_settings=_read_pi_run_settings,
        read_cc_run_settings=_read_cc_run_settings,
        read_session_meta_or_none_func=_read_session_meta_or_none,
        clean_optional_text=_clean_optional_text,
        display_reasoning_effort=_display_reasoning_effort,
        find_latest_turn_context=_rollout_log._find_latest_turn_context,
    )


_fallback_codex_launch_defaults = _launch_fallback_codex_launch_defaults
_fallback_pi_launch_defaults = _launch_fallback_pi_launch_defaults


def _read_codex_launch_defaults() -> dict[str, Any]:
    return _launch_read_codex_launch_defaults(_launch_config_paths())


def _read_pi_launch_defaults() -> dict[str, Any]:
    return _launch_read_pi_launch_defaults(_launch_config_paths())


def _read_cc_launch_defaults() -> dict[str, Any]:
    return _launch_read_cc_launch_defaults(_launch_config_paths())


def _read_new_session_defaults() -> dict[str, Any]:
    global _LAUNCH_DEFAULTS_CACHE

    def _set_cache(value: tuple[tuple[tuple[Any, ...], ...], dict[str, Any]] | None) -> None:
        global _LAUNCH_DEFAULTS_CACHE
        _LAUNCH_DEFAULTS_CACHE = value

    return _read_new_session_defaults_cached_impl(
        paths_provider=_launch_config_paths,
        defaults_reader=_launch_read_new_session_defaults,
        default_agent_backend=DEFAULT_AGENT_BACKEND,
        cache_lock=_LAUNCH_DEFAULTS_CACHE_LOCK,
        get_cache=lambda: _LAUNCH_DEFAULTS_CACHE,
        set_cache=_set_cache,
    )


def _codex_launch_defaults_for_request() -> dict[str, Any]:
    return _launch_defaults_for_request_impl(read_defaults=_read_codex_launch_defaults, fallback_defaults=_fallback_codex_launch_defaults)


def _pi_launch_defaults_for_request() -> dict[str, Any]:
    return _launch_defaults_for_request_impl(read_defaults=_read_pi_launch_defaults, fallback_defaults=_fallback_pi_launch_defaults)


def _snapshot_run_settings_from_meta(*, meta: dict[str, Any], log_path: Path | None, agent_backend: str) -> tuple[str | None, str | None, str | None, str | None]:
    """Raw launch settings for the session snapshot.

    Same precedence as the sidebar's ``_session_run_settings_from_meta`` (live
    bridge values > sidecar launch values > log replay) but without the
    display normalization: the snapshot stores what the backend reported so
    ``_parse_new_session_launch_request`` owns request-form validation at
    restore time.
    """
    return _session_run_settings_from_meta_impl(
        meta=meta,
        log_path=log_path,
        agent_backend=agent_backend,
        clean_optional_text=_clean_optional_text,
        normalize_requested_preferred_auth_method=_clean_optional_text,
        display_reasoning_effort=_clean_optional_text,
        display_pi_reasoning_effort=_clean_optional_text,
        normalize_requested_cc_reasoning_effort=_clean_optional_text,
        read_run_settings_from_log=_read_run_settings_from_log,
    )


def _parse_new_session_launch_request(obj: dict[str, Any]) -> NewSessionLaunchRequest:
    return _launch_parse_new_session_launch_request(
        obj,
        default_agent_backend=DEFAULT_AGENT_BACKEND,
        codex_launch_defaults_provider=_codex_launch_defaults_for_request,
        pi_launch_defaults_provider=_pi_launch_defaults_for_request,
    )

def _resume_candidate_from_log(log_path: Path, *, agent_backend: str = "codex") -> dict[str, Any] | None:
    return _resume_candidate_from_log_impl(
        log_path,
        agent_backend=agent_backend,
        read_session_meta=_read_session_meta,
        is_subagent_session_meta=_is_subagent_session_meta,
    )


def _list_resume_candidates_for_cwd(cwd: str, *, agent_backend: str = "codex", limit: int = 12) -> list[dict[str, Any]]:
    return _list_resume_candidates_for_cwd_impl(
        cwd,
        agent_backend=agent_backend,
        limit=limit,
        iter_session_logs=_iter_session_logs,
        resume_candidate_from_log_func=_resume_candidate_from_log,
    )


def _first_user_message_preview_from_log(log_path: Path, *, max_scan_bytes: int = 256 * 1024) -> str:
    return _first_user_message_preview_from_log_impl(
        log_path,
        pi_user_text=_pi_user_text,
        cc_user_text=_cc_user_text,
        max_scan_bytes=max_scan_bytes,
    )


def _coerce_main_thread_log(*, thread_id: str, log_path: Path) -> tuple[str, Path]:
    return _coerce_main_thread_log_impl(
        thread_id=thread_id,
        log_path=log_path,
        read_session_meta_or_none=_read_session_meta_or_none,
        is_subagent_session_meta=_is_subagent_session_meta,
        subagent_parent_thread_id=_subagent_parent_thread_id,
        find_session_log_for_session_id=lambda parent: _find_session_log_for_session_id_impl(CODEX_SESSIONS_DIR, parent),
    )


_extract_chat_events = _rollout_log._extract_chat_events
_extract_delivery_messages = _rollout_log._extract_delivery_messages
_event_ts = _rollout_log._event_ts
_has_assistant_output_text = _rollout_log._has_assistant_output_text
_analyze_log_chunk = _rollout_log._analyze_log_chunk
_last_conversation_ts_from_tail = _rollout_log._last_conversation_ts_from_tail
_compute_idle_from_log = _rollout_log._compute_idle_from_log
_last_chat_role_ts_from_tail = _rollout_log._last_chat_role_ts_from_tail


def _read_jsonl_records_from_offset(
    path: Path,
    offset: int,
    *,
    max_bytes: int = 2 * 1024 * 1024,
) -> tuple[list[Any], int]:
    return _rollout_log._read_jsonl_records_from_offset(path, offset, max_bytes=max_bytes)


_broker_busy_queue_from_state = _runtime_broker_busy_queue
_broker_interrupted_idle_from_state = _runtime_broker_interrupted_idle




class SessionManager:
    _lock = _registry_backed_attr("lock")
    _sessions = _registry_backed_attr("sessions")
    _stop = _registry_backed_attr("stop_event")
    _last_discover_ts = _registry_backed_attr("last_discover_ts")
    _input_locks = _registry_backed_attr("input_locks")
    _store = _registry_backed_attr("store")
    _unattended = _store_backed_attr("unattended")
    _aliases = _store_backed_attr("aliases")
    _session_names = _store_backed_attr("session_names")
    _sidebar_meta = _store_backed_attr("sidebar_meta")
    _hidden_sessions = _store_backed_attr("hidden_sessions")
    _files = _store_backed_attr("files")
    _queues = _store_backed_attr("queues")
    _drafts = _store_backed_attr("drafts")
    _review_comments = _store_backed_attr("review_comments")
    _pending_attachment_ids = _store_backed_attr("pending_attachment_ids")
    _staged_attachments = _store_backed_attr("staged_attachments")
    _commit_unknown_sends = _store_backed_attr("commit_unknown_sends")
    _recent_cwds = _store_backed_attr("recent_cwds")
    _load_unattended = _load_store_attr("_unattended", "load_unattended")
    _save_unattended = _save_dict_store_attr("_unattended", "save_unattended")
    _load_aliases = _load_store_attr("_aliases", "load_aliases")
    _save_aliases = _save_dict_store_attr("_aliases", "save_aliases")
    _load_session_names = _load_store_attr("_session_names", "load_session_names")
    _save_session_names = _save_dict_store_attr("_session_names", "save_session_names")
    _load_sidebar_meta = _load_store_attr("_sidebar_meta", "load_sidebar_meta")
    _save_sidebar_meta = _save_dict_store_attr("_sidebar_meta", "save_sidebar_meta")
    _load_hidden_sessions = _load_store_attr("_hidden_sessions", "load_hidden_sessions")
    _save_hidden_sessions = _save_set_store_attr("_hidden_sessions", "save_hidden_sessions")
    _load_files = _load_store_attr("_files", "load_files")
    _save_files = _save_dict_store_attr("_files", "save_files")
    _load_queues = _load_store_attr("_queues", "load_queues")
    _save_queues = _save_dict_store_attr("_queues", "save_queues")
    _load_review_comments = _load_store_attr("_review_comments", "load_review_comments")
    _save_review_comments = _save_dict_store_attr("_review_comments", "save_review_comments")
    _load_drafts = _load_store_attr("_drafts", "load_drafts")
    _save_drafts = _save_dict_store_attr("_drafts", "save_drafts")
    _load_pending_attachments = _load_store_attr("_pending_attachment_ids", "load_pending_attachments")
    _save_pending_attachments = _save_pending_attachment_ids_attr("_pending_attachment_ids", "save_pending_attachments")
    _load_staged_attachments = _load_store_attr("_staged_attachments", "load_staged_attachments")
    def _save_staged_attachments(self) -> None:
        with self._lock:
            self._session_store_for_manager().save_staged_attachments()

    _load_commit_unknown_sends = _load_store_attr("_commit_unknown_sends", "load_commit_unknown_sends")
    _save_commit_unknown_sends = _save_dict_store_attr("_commit_unknown_sends", "save_commit_unknown_sends")
    _load_recent_cwds = _load_store_attr("_recent_cwds", "load_recent_cwds")
    _save_recent_cwds = _save_dict_store_attr("_recent_cwds", "save_recent_cwds")

    # These explicit composition methods keep SessionManager's public API visible to readers and tooling.
    # Implementations live in focused modules; this class owns their dependency wiring.

    def __init__(self, *, coordinator_deps: Any = None) -> None:
        return _core_methods.init_for_manager(self, sys.modules[__name__], coordinator_deps=coordinator_deps)

    def stop(self) -> None:
        return _core_methods.stop_for_manager(self, sys.modules[__name__])

    def _reset_log_caches(self, session: Session, *, meta_log_off: int) -> None:
        return _core_methods.reset_log_caches_for_manager(self, sys.modules[__name__], session, meta_log_off=meta_log_off)

    def _session_run_settings(self, *, meta: dict[str, Any], log_path: Path | None, agent_backend: str) -> tuple[str | None, str | None, str | None, str | None]:
        return _core_methods.session_run_settings_for_manager(self, sys.modules[__name__], meta=meta, log_path=log_path, agent_backend=agent_backend)

    def _session_transport(self, *, meta: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
        return _core_methods.session_transport_for_manager(self, sys.modules[__name__], meta=meta)

    def _discover_existing_if_stale(self, *, force: bool = False) -> None:
        return _core_methods.discover_existing_if_stale_for_manager(self, sys.modules[__name__], force=force)

    def _new_session_store_for_manager(self, paths: Any) -> Any:
        return _core_methods.new_session_store_for_manager(self, sys.modules[__name__], paths)

    def _session_store_for_manager(self) -> Any:
        return _core_methods.session_store_for_manager(self, sys.modules[__name__])

    def _queue_store_for_manager(self) -> Any:
        return _core_methods.queue_store_for_manager(self, sys.modules[__name__])

    def _review_comment_store_for_manager(self) -> Any:
        return _core_methods.review_comment_store_for_manager(self, sys.modules[__name__])

    def _draft_store_for_manager(self) -> Any:
        return _core_methods.draft_store_for_manager(self, sys.modules[__name__])

    def _input_lock_for_session(self, session_id: str) -> Any:
        return _core_methods.input_lock_for_session(self, sys.modules[__name__], session_id)

    def _broker_busy_queue_from_state(self, state: dict[str, Any]) -> tuple[bool, int]:
        return _core_methods.broker_busy_queue_from_state_for_manager(self, sys.modules[__name__], state)

    def _log_size_or_none(self, log_path: Path | None) -> int | None:
        return _core_methods.log_size_or_none_for_manager(self, sys.modules[__name__], log_path)

    def _clear_confirmed_send_boundary_locked(self, session: Session) -> None:
        return _core_methods.clear_confirmed_send_boundary_locked_for_manager(self, sys.modules[__name__], session)

    def _confirmed_send_boundary_unresolved_for_session(self, session_id: str, log_path: Path | None, log_size: int | None) -> bool:
        return _core_methods.confirmed_send_boundary_unresolved_for_manager(self, sys.modules[__name__], session_id, log_path, log_size)

    def _voice_push_scan_loop(self) -> None:
        return _core_methods.voice_push_scan_loop_for_manager(self, sys.modules[__name__])

    def _unattended_loop(self) -> None:
        return _core_methods.unattended_loop_for_manager(self, sys.modules[__name__])

    def _queue_loop(self) -> None:
        return _core_methods.queue_loop_for_manager(self, sys.modules[__name__])

    def _broker_watchdog_loop(self) -> None:
        return _core_methods.broker_watchdog_loop_for_manager(self, sys.modules[__name__])

    def _broker_watchdog_sweep(self) -> None:
        return _core_methods.broker_watchdog_sweep_for_manager(self, sys.modules[__name__])

    def _maybe_drain_session_queue(self, session_id: str, *, now_ts: float | None = None) -> bool:
        return _core_methods.maybe_drain_session_queue_for_manager(self, sys.modules[__name__], session_id, now_ts=now_ts)

    def _discover_existing(self, *, force: bool = False) -> None:
        return _core_methods.discover_existing_for_manager(self, sys.modules[__name__], force=force)

    def external_sessions(self) -> Any:
        from .external_sessions import registry_for_manager
        return registry_for_manager(self)

    def get_session(self, session_id: str) -> Session | None:
        if session_id.startswith("external-pi-"):
            return self.external_sessions().get(session_id)
        return _core_methods.get_session_for_manager(self, sys.modules[__name__], session_id)

    def _sock_call(self, sock_path: Path, req: dict[str, Any], timeout_s: float | None = 2.0, *, track_request_sent: bool = False) -> dict[str, Any]:
        return _core_methods.sock_call_for_manager(self, sys.modules[__name__], sock_path, req, timeout_s, track_request_sent=track_request_sent)

    def _coordinator_graph(self) -> Any:
        graph = getattr(self, "_coordinators", None)
        if graph is not None:
            return graph
        with _session_coordinator_lazy_init_lock():
            graph = getattr(self, "_coordinators", None)
            if graph is None:
                deps = _session_manager_coordinator_deps(sys.modules[__name__])
                graph = _build_session_manager_coordinator_graph(self, deps)
                self._coordinators = graph
            return graph

    def _discovery_deps(self) -> Any:
        return self._coordinator_graph().discovery

    def _queue_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().queue

    def _draft_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().draft

    def _control_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().control

    def _list_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().listing

    def _refresh_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().refresh

    def _readiness_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().readiness

    def _unattended_sweep_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().unattended_sweep

    def _queue_sweep_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().queue_sweep

    def _voice_runtime_for_manager(self) -> Any:
        return self._coordinator_graph().voice_runtime

    def _log_runtime_for_manager(self) -> Any:
        return self._coordinator_graph().log_runtime

    def _files_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().files

    def _ui_state_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().ui_state

    def _session_name_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().session_name

    def _unattended_config_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().unattended_config

    def _cleanup_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().cleanup

    def _pending_state_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().pending_state

    def _recent_cwd_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().recent_cwd

    def _lifecycle_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().lifecycle

    def _discovery_registry_for_manager(self) -> Any:
        return self._coordinator_graph().discovery_registry

    def _prune_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().prune

    def _broker_watchdog_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().broker_watchdog

    def _send_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().send

    def _prelog_user_message_recorder_for_manager(self) -> Any:
        return self._coordinator_graph().prelog_recorder

    def _web_launch_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().web_launch

    def _snapshot_coordinator_for_manager(self) -> Any:
        return self._coordinator_graph().snapshot

    def snapshot_get(self) -> dict[str, Any]:
        coordinator = self._snapshot_coordinator_for_manager()
        return _public_snapshot(coordinator.read(), annotate=coordinator.public_annotation)

    def snapshot_save(self) -> dict[str, Any]:
        self._discover_existing(force=True)
        coordinator = self._snapshot_coordinator_for_manager()
        return _public_snapshot(coordinator.save_now(), annotate=coordinator.public_annotation)

    def snapshot_dismiss(self, identifier: str) -> bool:
        return self._snapshot_coordinator_for_manager().dismiss(identifier)

    def _snapshot_session_id_for_broker_pid(self, broker_pid: int) -> str | None:
        # A direct spawn returns before discovery has seen the new sidecar;
        # one forced pass registers it so the restore response can name the
        # new registry id and the GET annotation sees the replacement live.
        self._discover_existing(force=True)
        return self._snapshot_coordinator_for_manager().session_id_for_broker_pid(broker_pid)

    def _snapshot_queue_protected_session_ids(self) -> set[str] | None:
        return self._snapshot_coordinator_for_manager().queue_protected_session_ids()

    def snapshot_restore(self, request: SnapshotRestoreRequest) -> dict[str, Any]:
        coordinator = self._snapshot_coordinator_for_manager()
        return _restore_snapshot_impl(
            request,
            deps=SnapshotRestoreDeps(
                read_snapshot=coordinator.read,
                live_session_id_for_entry=coordinator.live_session_id_for_entry,
                restoring_active=coordinator.restoring_active,
                parse_launch_request=_parse_new_session_launch_request,
                spawn_web_session=self.spawn_web_session,
                tmux_available=_tmux_available,
                session_id_for_broker_pid=self._snapshot_session_id_for_broker_pid,
                mark_restoring=coordinator.mark_restoring,
                drop_entry=coordinator.drop_entry,
                launch_error=SessionLaunchError,
                lock=coordinator.restore_lock,
            ),
        )

    def _hide_session(self, session_id: str) -> None:
        return self._ui_state_coordinator_for_manager().hide_session(session_id)

    def _unhide_session(self, session_id: str) -> None:
        return self._ui_state_coordinator_for_manager().unhide_session(session_id)

    def alias_set(self, session_id: str, name: str) -> str:
        if session_id.startswith("external-pi-"):
            return str(self.external_sessions().call(session_id, "set_session_name", name=name).get("name", ""))
        return self._ui_state_coordinator_for_manager().alias_set(session_id, name)

    def alias_cleared(self, session_id: str) -> bool:
        return self._ui_state_coordinator_for_manager().alias_cleared(session_id)

    def alias_get(self, session_id: str) -> str:
        return self._ui_state_coordinator_for_manager().alias_get(session_id)

    def alias_assign_default(self, session_id: str) -> str:
        """Give an unnamed session its default name; a no-op once any name is known."""
        return self._ui_state_coordinator_for_manager().alias_assign_default(session_id)

    def reconcile_session_name(self, session_id: str) -> dict[str, Any]:
        """Project the alias store onto the backend's own session title."""
        if session_id.startswith("external-pi-"):
            return {"ok": True, "reason": "Pi owns external names"}
        return self._session_name_coordinator_for_manager().reconcile(session_id)

    def alias_clear(self, session_id: str) -> None:
        return self._ui_state_coordinator_for_manager().alias_clear(session_id)

    def sidebar_meta_get(self, session_id: str) -> dict[str, Any]:
        return self._ui_state_coordinator_for_manager().sidebar_meta_get(session_id)

    def sidebar_meta_set(self, session_id: str, *, priority_offset: Any, snooze_until: Any, dependency_session_id: Any, snoozed_indefinitely: Any = False) -> dict[str, Any]:
        return self._ui_state_coordinator_for_manager().sidebar_meta_set(session_id, priority_offset=priority_offset, snooze_until=snooze_until, dependency_session_id=dependency_session_id, snoozed_indefinitely=snoozed_indefinitely)

    def edit_session(self, session_id: str, *, name: str, priority_offset: Any, snooze_until: Any, dependency_session_id: Any, snoozed_indefinitely: Any = False) -> tuple[str, dict[str, Any]]:
        return self._ui_state_coordinator_for_manager().edit_session(session_id, name=name, priority_offset=priority_offset, snooze_until=snooze_until, dependency_session_id=dependency_session_id, snoozed_indefinitely=snoozed_indefinitely)

    def snooze_session(self, session_id: str, *, indefinite: bool) -> dict[str, Any]:
        return self._ui_state_coordinator_for_manager().snooze_session(session_id, indefinite=indefinite)

    def reorder_session(self, session_id: str, *, above: str | None, below: str | None) -> dict[str, Any]:
        listing = self._list_coordinator_for_manager()
        return self._ui_state_coordinator_for_manager().reorder_session(
            session_id, above=above, below=below, now_ts=listing.now(),
            half_life_seconds=listing.priority_half_life_seconds,
            bucket_seconds=listing.priority_bucket_seconds,
        )

    def _prune_stale_socket_without_metadata(self, session_id: str, sock: Path) -> None:
        return self._cleanup_coordinator_for_manager().prune_stale_socket_without_metadata(session_id, sock)

    def _clear_deleted_session_state(self, session_id: str, *, clear_recovery: bool = False, cwd: str = '') -> None:
        return self._cleanup_coordinator_for_manager().clear_deleted_session_state(session_id, clear_recovery=clear_recovery, cwd=cwd)

    def _set_pending_attachment(self, session_id: str, value: bool) -> None:
        return self._pending_state_coordinator_for_manager().set_pending_attachment(session_id, value)

    def list_staged_attachments(self, session_id: str) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().list_staged_attachments(session_id)

    def add_staged_attachment(self, session_id: str, *, display_name: str, filename: str, path: Path, size: int, created_ts: float) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().add_staged_attachment(session_id, display_name=display_name, filename=filename, path=path, size=size, created_ts=created_ts)

    def remove_staged_attachment(self, session_id: str, attachment_id: str) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().remove_staged_attachment(session_id, attachment_id)

    def upload_status(self, session_id: str, upload_id: str) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().upload_status(session_id, upload_id)

    def begin_upload(self, session_id: str, upload_id: str, *, filename: str, size: int) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().begin_upload(session_id, upload_id, filename=filename, size=size)

    def finish_upload(self, session_id: str, upload_id: str, *, filename: str, raw: bytes, stage: Callable[[], Path]) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().finish_upload(session_id, upload_id, filename=filename, raw=raw, stage=stage)

    def fail_upload(self, session_id: str, upload_id: str) -> None:
        return self._pending_state_coordinator_for_manager().fail_upload(session_id, upload_id)

    def cancel_upload(self, session_id: str, upload_id: str) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().cancel_upload(session_id, upload_id)

    def clear_staged_attachments(self, session_id: str, *, delete_files: bool = True, attachment_ids: list[str] | None = None) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().clear_staged_attachments(session_id, delete_files=delete_files, attachment_ids=attachment_ids)

    def clear_pending_attachment(self, session_id: str) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().clear_pending_attachment(session_id)

    def _clean_commit_unknown_send_record(self, raw: Any) -> dict[str, Any] | None:
        return self._pending_state_coordinator_for_manager().clean_commit_unknown_send_record(raw)

    def _set_commit_unknown_send(self, session_id: str, record: dict[str, Any] | None) -> None:
        return self._pending_state_coordinator_for_manager().set_commit_unknown_send(session_id, record)

    def clear_commit_unknown_send(self, session_id: str) -> dict[str, Any]:
        return self._pending_state_coordinator_for_manager().clear_commit_unknown_send(session_id)

    def _prune_missing_commit_unknown_sends(self, *, max_age_seconds: float | None = None) -> bool:
        return self._pending_state_coordinator_for_manager().prune_missing_commit_unknown_sends(max_age_seconds=max_age_seconds)

    def _remember_recent_cwd(self, cwd: Any, *, ts: Any = None) -> bool:
        return self._recent_cwd_coordinator_for_manager().remember(cwd, ts=ts)

    def _backfill_recent_cwds_from_logs(self) -> None:
        return self._recent_cwd_coordinator_for_manager().backfill_from_logs()

    def recent_cwds(self, *, limit: int | None = None) -> list[str]:
        return self._recent_cwd_coordinator_for_manager().list_recent(limit=limit)

    def allocate_quick_session(self) -> dict[str, Any]:
        """Reserve the next quick-session slot; creates no directory."""
        return quick_workspace.allocate(state_path=QUICK_STATE_PATH, root=QUICK_DIR)

    def _queue_len(self, session_id: str) -> int:
        return self._queue_coordinator_for_manager().queue_len(session_id)

    def _mark_queue_orphan_recovery_locked(self, session_id: str) -> bool:
        return self._queue_coordinator_for_manager().mark_orphan_recovery_locked(session_id)

    def _queue_has_recovery_items_locked(self, session_id: str) -> bool:
        return self._queue_coordinator_for_manager().has_recovery_items_locked(session_id)








    def _promote_queue_head_if_sendable(self, session_id: str, *, require_idle_grace: bool, now_ts: float | None = None, expected_item_id: str | None = None) -> dict[str, Any] | None:
        return self._queue_coordinator_for_manager().promote_head_if_sendable(session_id, require_idle_grace=require_idle_grace, now_ts=now_ts, expected_item_id=expected_item_id)

    def _runtime_status_from_state_and_log(self, session_id: str, state: dict[str, Any], log_path: Path | None) -> RuntimeStatus:
        return self._readiness_coordinator_for_manager().runtime_status_from_state_and_log(session_id, state, log_path)

    def _remote_ready_from_state_and_log(self, session_id: str, state: dict[str, Any], log_path: Path | None) -> bool:
        return self._readiness_coordinator_for_manager().remote_ready_from_state_and_log(session_id, state, log_path)


    def _send_remote_ready(self, session_id: str, *, allow_pending_attachment: bool = False) -> bool:
        return self._readiness_coordinator_for_manager().send_remote_ready(session_id, allow_pending_attachment=allow_pending_attachment)

    def _queue_remote_ready(self, session_id: str, *, log_path: Path | None) -> bool:
        return self._readiness_coordinator_for_manager().queue_remote_ready(session_id, log_path=log_path)

    def attachment_staging_ready(self, session_id: str) -> bool:
        return self._readiness_coordinator_for_manager().attachment_staging_ready(session_id)


    def files_get(self, session_id: str) -> list[str]:
        if session_id.startswith("external-pi-"):
            registry = self.external_sessions()
            registry.require(session_id)
            return list(registry.files.get(session_id, []))
        return self._files_coordinator_for_manager().get(session_id)

    def files_add(self, session_id: str, path: str, api_path: str | None = None) -> list[str]:
        if session_id.startswith("external-pi-"):
            registry = self.external_sessions()
            registry.require(session_id)
            with registry.lock:
                paths = registry.files.setdefault(session_id, [])
                if path not in paths:
                    paths.append(path)
            return self.files_get(session_id)
        return self._files_coordinator_for_manager().add(session_id, path, api_path)

    def files_clear(self, session_id: str) -> None:
        if session_id.startswith("external-pi-"):
            self.external_sessions().files.pop(session_id, None)
            return
        return self._files_coordinator_for_manager().clear(session_id)

    def unattended_get(self, session_id: str) -> dict[str, Any]:
        return self._unattended_config_coordinator_for_manager().get(session_id)

    def unattended_set(self, session_id: str, *, enabled: bool | None = None, request: str | None = None, cooldown_minutes: int | None = None, remaining_injections: int | None = None) -> dict[str, Any]:
        return self._unattended_config_coordinator_for_manager().set(session_id, enabled=enabled, request=request, cooldown_minutes=cooldown_minutes, remaining_injections=remaining_injections)



    def _voice_push_scan_sweep(self) -> None:
        return self._voice_runtime_for_manager().scan_sweep()

    def _unattended_sweep(self) -> None:
        return self._unattended_sweep_coordinator_for_manager().sweep()

    def _queue_sweep(self) -> None:
        return self._queue_sweep_coordinator_for_manager().sweep()

    def _apply_discovery_result(self, result: DiscoveryResult) -> None:
        self._discovery_registry_for_manager().apply_result(result)
        self._snapshot_coordinator_for_manager().observe_registrations(result.registrations)



    def _prune_dead_sessions(self) -> None:
        return self._prune_coordinator_for_manager().prune_dead_sessions()

    def _update_meta_counters(self) -> None:
        return self._log_runtime_for_manager().update_meta_counters()

    def list_sessions(self, *, slash_commands_for: str | None = None) -> list[dict[str, Any]]:
        return self._list_coordinator_for_manager().list_sessions(slash_commands_for=slash_commands_for)

    def _attach_notification_texts(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return self._voice_runtime_for_manager().attach_notification_texts(events)

    def commit_log_observation(self, session_id: str, observation: LogDerivedSessionObservation) -> bool:
        return self._log_runtime_for_manager().commit_log_observation(session_id, observation)

    def mark_log_delta(self, session_id: str, *, objs: list[dict[str, Any]], new_off: int, start_off: int = 0, expected_log_path: Path | None = None, revision: tuple[int, int, int, int] | None = None) -> bool:
        coordinator = self._log_runtime_for_manager()
        if session_id.startswith("external-pi-"):
            from dataclasses import replace
            registry = self.external_sessions()
            coordinator = replace(coordinator, lock=registry.lock, sessions=lambda: registry.sessions)
        return coordinator.mark_log_delta(session_id, objs=objs, new_off=new_off, start_off=start_off, expected_log_path=expected_log_path, revision=revision)

    def idle_from_log(self, session_id: str) -> bool:
        return self._log_runtime_for_manager().idle_from_log(session_id)

    def idle_from_log_path(self, session_id: str, log_path: Path) -> bool:
        return self._log_runtime_for_manager().idle_from_log_path(session_id, log_path)

    def _kill_session_via_pids(self, session: Session) -> bool:
        return self._lifecycle_coordinator_for_manager().kill_session_via_pids(session)

    def kill_session(self, session_id: str) -> bool:
        return self._lifecycle_coordinator_for_manager().kill_session(session_id)

    def _live_session_for_resume_target(self, resume_id: str, resume_row: dict[str, Any] | None) -> Session | None:
        return self._lifecycle_coordinator_for_manager().live_session_for_resume_target(resume_id, resume_row)

    def delete_session(self, session_id: str) -> bool:
        if session_id.startswith("external-pi-"):
            return self.external_sessions().dismiss(session_id)
        return self._lifecycle_coordinator_for_manager().delete_session(session_id)

    def _record_prelog_user_message(self, session: Session, text: str, *, source: str) -> None:
        return self._prelog_user_message_recorder_for_manager().record(session, text, source=source)

    def enqueue(self, session_id: str, text: str) -> dict[str, Any]:
        return self._queue_coordinator_for_manager().enqueue(session_id, text)

    def queue_list(self, session_id: str) -> list[dict[str, Any]]:
        return self._queue_coordinator_for_manager().list_local(session_id)

    def review_comments_get(self, session_id: str) -> dict[str, Any]:
        return self._coordinator_graph().review_comments.review_comments_get(session_id)

    def review_comments_apply(self, session_id: str, ops: Any) -> dict[str, Any]:
        return self._coordinator_graph().review_comments.review_comments_apply(session_id, ops)

    def draft_get(self, session_id: str) -> dict[str, Any]:
        if session_id.startswith("external-pi-"):
            registry = self.external_sessions()
            registry.require(session_id)
            return registry.drafts.get(session_id, {"text": "", "updated_ts": 0})
        return self._draft_coordinator_for_manager().draft_get(session_id)

    def draft_set(self, session_id: str, text: str) -> float:
        if session_id.startswith("external-pi-"):
            registry = self.external_sessions()
            registry.require(session_id)
            updated = time.time()
            registry.drafts[session_id] = {"text": text, "updated_ts": updated}
            return updated
        return self._draft_coordinator_for_manager().draft_set(session_id, text)

    def queue_delete(self, session_id: str, item_id: str, *, allow_commit_unknown: bool = False, allow_orphan_recovery: bool = False) -> dict[str, Any]:
        return self._queue_coordinator_for_manager().delete_local(session_id, item_id, allow_commit_unknown=allow_commit_unknown, allow_orphan_recovery=allow_orphan_recovery)

    def queue_update(self, session_id: str, item_id: str, text: str) -> dict[str, Any]:
        return self._queue_coordinator_for_manager().update_local(session_id, item_id, text)

    def queue_move(self, session_id: str, item_id: str, to_index: int) -> dict[str, Any]:
        return self._queue_coordinator_for_manager().move_local(session_id, item_id, to_index)

    def get_state(self, session_id: str) -> dict[str, Any]:
        if session_id.startswith("external-pi-"):
            session = self.external_sessions().require(session_id)
            return {"busy": session.busy, "queue_len": 0, "token": session.token}
        return self._control_coordinator_for_manager().get_state(session_id)

    def get_tail(self, session_id: str) -> str:
        return self._control_coordinator_for_manager().get_tail(session_id)

    def refresh_session_meta(self, session_id: str, *, drain_queue: bool = False) -> None:
        if session_id.startswith("external-pi-"):
            self.external_sessions().scan()
            return
        return self._refresh_coordinator_for_manager().refresh_session_meta(session_id, drain_queue=drain_queue)

    def spawn_web_session(
        self,
        *,
        cwd: str,
        args: list[str] | None = None,
        agent_backend: str = "codex",
        resume_session_id: str | None = None,
        worktree_branch: str | None = None,
        model_provider: str | None = None,
        preferred_auth_method: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        service_tier: str | None = None,
        create_in_tmux: bool = False,
        resume_row: dict[str, Any] | None = None,
        oar_runtime: str = "antigravity",
    ) -> dict[str, Any]:
        return self._web_launch_coordinator_for_manager().spawn_web_session(
            cwd=cwd,
            args=args,
            agent_backend=agent_backend,
            resume_session_id=resume_session_id,
            worktree_branch=worktree_branch,
            model_provider=model_provider,
            preferred_auth_method=preferred_auth_method,
            model=model,
            reasoning_effort=reasoning_effort,
            service_tier=service_tier,
            create_in_tmux=create_in_tmux,
            resume_row=resume_row,
            oar_runtime=oar_runtime,
        )

    def send(
        self,
        session_id: str,
        text: str,
        *,
        allow_pending_attachment: bool = False,
        queue_item_id: str | None = None,
        send_id: str | None = None,
    ) -> dict[str, Any]:
        if session_id.startswith("external-pi-"):
            if not text.strip():
                raise SessionTextRequiredError()
            try:
                reply = self.external_sessions().call(session_id, "send", text=text)
            except (OSError, ValueError) as exc:
                raise SessionInjectionError(str(exc)) from exc
            return {"ok": True, "external": True, "delivery": reply.get("delivery")}
        return self._send_coordinator_for_manager().send(
            session_id,
            text,
            allow_pending_attachment=allow_pending_attachment,
            queue_item_id=queue_item_id,
            send_id=send_id,
        )

    def sent_history(self, session_id: str, *, cursor: str | None, limit: int) -> Any:
        return self._send_coordinator_for_manager().journal.history(session_id, cursor=cursor, limit=limit)

    def _refresh_session_meta_if_sidecar_exists(self, session_id: str, *, drain_queue: bool = False) -> None:
        registry = _session_registry_for_manager(self)
        with registry.lock:
            s = registry.sessions.get(session_id)
            if not s:
                raise KeyError("unknown session")
            meta_path = s.sock_path.with_suffix(".json")
        if meta_path.exists():
            self.refresh_session_meta(session_id, drain_queue=drain_queue)

    def update_live_settings(
        self,
        session_id: str,
        *,
        model: str | None = None,
        effort: str | None = None,
    ) -> dict[str, Any]:
        return self._control_coordinator_for_manager().update_live_settings(
            session_id,
            model=model,
            effort=effort,
        )

    def inject_keys(self, session_id: str, seq: str, *, track_request_sent: bool = False, interrupt: bool = False) -> dict[str, Any]:
        if session_id.startswith("external-pi-"):
            if not interrupt:
                raise ValueError("external sessions have no PTY key control")
            return self.external_sessions().call(session_id, "interrupt")
        return self._control_coordinator_for_manager().inject_keys(
            session_id,
            seq,
            track_request_sent=track_request_sent,
            interrupt=interrupt,
        )


MANAGER: Any = None
REST_MODE: RestMode | None = None
HMAC_SECRET: Any = None
Handler: Any = None


def _init_runtime() -> None:
    """Initialize mutable server runtime state.

    Separated from module import so tests can import server.py for constants
    and helper functions without triggering HMAC secret creation, SessionManager
    instantiation, or persistent-state loading.
    """
    global MANAGER, REST_MODE, HMAC_SECRET, Handler
    if MANAGER is not None:
        return
    REST_MODE = RestMode(app_dir=APP_DIR, config=REST_CONFIG)
    HMAC_SECRET = _load_or_create_hmac_secret()
    MANAGER = SessionManager()
    Handler = make_server_handler(sys.modules[__name__])
    # Order mirror worker: consumes listing generations produced by
    # `/api/sessions` (see `_note_tmux_order_generation`). Daemon thread; a host
    # without tmux simply has nothing to do.
    _tmux_order_sync().start()


def _read_static_bytes(path: Path) -> bytes:
    return _read_static_bytes_impl(path, attach_upload_max_bytes=ATTACH_UPLOAD_MAX_BYTES)

def _route_deps_factory() -> ServerRouteDepsFactory:
    return ServerRouteDepsFactory(server=sys.modules[__name__], config=_SERVER_CONFIG)

def _message_runtime_snapshot(
    session_id: str,
    s: Session,
    *,
    token_update: Any = None,
) -> tuple[dict[str, Any], bool, int, dict[str, Any] | None]:
    return _route_deps_factory().message_runtime_snapshot(session_id, s, token_update=token_update)

def main() -> None:
    _init_runtime()
    return _run_server_main(sys.modules[__name__])

if __name__ == "__main__":
    main()
