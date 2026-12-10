from datetime import datetime
import json
import os
import time

import pytest

from codoxear.rest_mode import RestConfig, RestConflict, RestMode
from codoxear.server_config import build_server_config


@pytest.fixture(autouse=True)
def local_timezone(monkeypatch):
    previous = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    if previous is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = previous
    time.tzset()


def ts(text):
    return time.mktime(datetime.fromisoformat(text).timetuple())


def mode(tmp_path, now="2026-12-10 01:00", window="00:00-07:00", delay=3):
    clock = [ts(now)]
    rest = RestMode(app_dir=tmp_path, config=RestConfig(window, 30, delay), clock=lambda: clock[0])
    return rest, clock


@pytest.mark.parametrize("window,now,phase", [
    ("00:00-07:00", "2026-12-09 23:29:59", "open"),
    ("00:00-07:00", "2026-12-09 23:30:00", "wind_down"),
    ("00:00-07:00", "2026-12-10 00:00:00", "closed"),
    ("00:00-07:00", "2026-12-10 06:59:59", "closed"),
    ("00:00-07:00", "2026-12-10 07:00:00", "open"),
    ("23:30-06:45", "2026-12-09 23:00:00", "wind_down"),
    ("23:30-06:45", "2026-12-09 23:30:00", "closed"),
    ("23:30-06:45", "2026-12-10 00:00:00", "closed"),
    ("23:30-06:45", "2026-12-10 06:45:00", "open"),
])
def test_schedule_boundaries(tmp_path, window, now, phase):
    rest, clock = mode(tmp_path, now, window)
    state = rest.state()
    assert state["phase"] == phase
    assert state["next"]["start_ts"] > clock[0]
    assert len(state["upcoming"]) in (8, 9)
    assert all(clock[0] < start <= clock[0] + 8 * 86400 or start <= clock[0] < end
               for start, end in state["upcoming"])
    if phase == "closed":
        assert state["upcoming"][0] == list(state["current"].values())
    else:
        assert state["current"] is None


def test_instances_use_local_calendar_across_dst(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    rest, _ = mode(tmp_path, "2026-03-08 00:00", "23:30-07:00")
    current = rest.state()["current"]
    assert current == {"start_ts": ts("2026-03-07 23:30"), "end_ts": ts("2026-03-08 07:00")}
    assert current["end_ts"] - current["start_ts"] == 6.5 * 3600


@pytest.mark.parametrize("env", [
    {"CODOXEAR_REST_WINDOW": "00:00-00:00"},
    {"CODOXEAR_REST_WINDOW": "24:00-07:00"},
    {"CODOXEAR_REST_WINDOW": "0:00-07:00"},
    {"CODOXEAR_REST_WINDOW": "00:60-07:00"},
    {"CODOXEAR_REST_WINDOW": "night"},
    {"CODOXEAR_REST_WINDOW": "Default"},
    {"CODOXEAR_REST_WINDOW": "DEFAULT"},
    {"CODOXEAR_REST_WINDOW": "default-extra"},
    {"CODOXEAR_REST_WARN_MINUTES": "29"},
    {"CODOXEAR_REST_WARN_MINUTES": "abc"},
    {"CODOXEAR_REST_UNLOCK_DELAY_SECONDS": "0"},
    {"CODOXEAR_REST_UNLOCK_DELAY_SECONDS": "1.5"},
])
def test_bad_environment_fails_startup_config(tmp_path, env):
    with pytest.raises(ValueError):
        build_server_config(cwd=tmp_path, environ=env)


def test_disabled_and_defaults(tmp_path):
    rest = RestMode(app_dir=tmp_path, config=RestConfig.from_env({}))
    assert rest.state() == {"enabled": False, "phase": "off"}
    assert not (tmp_path / "rest_mode.json").exists()
    assert RestConfig.from_env({"CODOXEAR_REST_WINDOW": "00:00-07:00"}) == RestConfig("00:00-07:00", 30, 180)
    assert rest.digest(lambda: pytest.fail("disabled must not list")) == {"show": False, "window": None, "ledger": [], "sessions": []}


@pytest.mark.parametrize("value", ["default", " default ", "\tdefault\n"])
def test_default_alias_is_canonical_and_enforces_overnight(tmp_path, value):
    config = RestConfig.from_env({"CODOXEAR_REST_WINDOW": value})
    assert config == RestConfig("00:00-07:00", 30, 180)
    clock = [ts("2026-12-10 00:00")]
    rest = RestMode(app_dir=tmp_path, config=config, clock=lambda: clock[0])
    assert rest.closed()
    assert rest.state()["window"] == "00:00-07:00"
    clock[0] = ts("2026-12-10 07:00")
    assert rest.state()["phase"] == "open"


def test_default_alias_preserves_other_validation():
    with pytest.raises(ValueError, match="at least 30"):
        RestConfig.from_env({"CODOXEAR_REST_WINDOW": "default", "CODOXEAR_REST_WARN_MINUTES": "29"})
    with pytest.raises(ValueError, match="at least 1"):
        RestConfig.from_env({"CODOXEAR_REST_WINDOW": "default", "CODOXEAR_REST_UNLOCK_DELAY_SECONDS": "0"})


def conflict(error, operation):
    with pytest.raises(RestConflict) as raised:
        operation()
    assert str(raised.value) == error
    assert raised.value.rest["phase"] in ("closed", "unlocked", "open")


def test_unlock_idempotence_persistence_and_rearm(tmp_path):
    rest, clock = mode(tmp_path)
    conflict("no_request", lambda: rest.unlock("urgent"))
    first = rest.request_unlock()
    requested = first["request"]
    assert requested == {"requested_at": clock[0], "ready_at": clock[0] + 3, "expires_at": clock[0] + 603}
    clock[0] += 1
    restarted = RestMode(app_dir=tmp_path, config=rest.config, clock=lambda: clock[0])
    assert restarted.request_unlock()["request"] == requested
    conflict("not_ready", lambda: restarted.unlock("urgent"))
    clock[0] += 2
    conflict("reason_required", lambda: restarted.unlock(" x "))
    conflict("reason_required", lambda: restarted.unlock(None))
    unlocked = restarted.unlock("  production incident  ")
    assert unlocked["phase"] == "unlocked"
    assert unlocked["request"] is None
    assert unlocked["unlock"] == {"unlocked_at": clock[0], "reason": "production incident"}
    restored = RestMode(app_dir=tmp_path, config=rest.config, clock=lambda: clock[0])
    assert restored.state() == unlocked
    conflict("not_closed", restored.request_unlock)
    assert restored.rearm()["phase"] == "closed"
    conflict("not_unlocked", restored.rearm)
    conflict("no_request", lambda: restored.unlock("again"))
    clock[0] = ts("2026-12-10 07:00")
    conflict("not_closed", restored.request_unlock)
    ledger = json.loads((tmp_path / "rest_mode.json").read_text())["ledger"]
    assert [r["kind"] for r in ledger] == ["server_start", "unlock_request", "server_start", "unlock", "rearm"]


def test_expiry_and_requests_do_not_cross_instances(tmp_path):
    rest, clock = mode(tmp_path)
    rest.request_unlock()
    clock[0] += 603
    assert rest.state()["request"] is None
    conflict("expired", lambda: rest.unlock("urgent"))
    assert rest.request_unlock()["request"]["requested_at"] == clock[0]
    clock[0] += 86400
    conflict("no_request", lambda: rest.unlock("urgent"))
    assert rest.request_unlock()["current"]["start_ts"] == ts("2026-12-11 00:00")


def test_clock_back_threshold_ledger_cap_and_restart(tmp_path):
    rest, clock = mode(tmp_path)
    clock[0] -= 120
    rest.state()
    data = json.loads((tmp_path / "rest_mode.json").read_text())
    assert [r["kind"] for r in data["ledger"]] == ["server_start"]
    clock[0] -= 121
    rest.state()
    data = json.loads((tmp_path / "rest_mode.json").read_text())
    assert data["ledger"][-1]["kind"] == "clock_back"
    # The last seen checkpoint is durable, not a process-local baseline.
    clock[0] -= 121
    rest = RestMode(app_dir=tmp_path, config=rest.config, clock=lambda: clock[0])
    for _ in range(101):
        rest.request_unlock()
        clock[0] += 3
        rest.unlock("incident")
        rest.rearm()
    data = json.loads((tmp_path / "rest_mode.json").read_text())
    assert len(data["ledger"]) == 200
    assert data["ledger"][-1]["kind"] == "rearm"
    assert data["last_seen_ts"] == clock[0]


def test_digest_window_rows_ledger_dismiss_and_no_closed_leak(tmp_path):
    rest, clock = mode(tmp_path, "2026-12-09 23:40", "23:30-06:45")
    rest.request_unlock()
    clock[0] += 3
    rest.unlock("incident")
    hidden = rest.digest(lambda: pytest.fail("closed/unlocked must not list"))
    assert hidden["show"] is False and hidden["sessions"] == [] and hidden["ledger"] == []
    clock[0] = ts("2026-12-10 06:45")
    start = ts("2026-12-09 23:30")
    def row(sid, updated, busy=False, unread=0, **extras):
        return dict(session_id=sid, display_name=sid, agent_backend="pi", updated_ts=updated,
                    busy=busy, unread_count=unread, queue_len=2, **extras)
    rows = [row("old", start - 1), row("idle", start), row("waiting", start + 2, unread=1),
            row("busy", start + 3, busy=True, unread=1), row("external", start + 5, external=True)]
    digest = rest.digest(lambda: rows)
    assert digest["show"] is True
    assert digest["window"] == {"start_ts": start, "end_ts": clock[0]}
    assert [(r["session_id"], r["state"]) for r in digest["sessions"]] == [("busy", "running"), ("waiting", "waiting"), ("idle", "idle")]
    assert [r["kind"] for r in digest["ledger"]] == ["server_start", "unlock_request", "unlock"]
    rest.dismiss_digest(int(start))
    restarted = RestMode(app_dir=tmp_path, config=rest.config, clock=lambda: clock[0])
    assert restarted.digest(lambda: rows)["show"] is False
    clock[0] = ts("2026-12-10 23:00")
    assert restarted.state()["phase"] == "wind_down"
    assert restarted.digest(lambda: rows)["show"] is False
    clock[0] = ts("2026-12-11 06:45")
    assert restarted.digest(lambda: rows)["show"] is True


def test_digest_suppressed_on_first_day_until_enforced_window_ends(tmp_path):
    rest, clock = mode(tmp_path, "2026-12-10 12:00", "00:00-07:00")
    first_ts = ts("2026-12-10 12:00")
    assert json.loads((tmp_path / "rest_mode.json").read_text())["first_enabled_ts"] == first_ts
    hidden = rest.digest(lambda: pytest.fail("pre-enablement digest must not list"))
    assert hidden["show"] is False and hidden["sessions"] == [] and hidden["ledger"] == []
    clock[0] = ts("2026-12-10 23:45")
    assert rest.state()["phase"] == "wind_down"
    hidden_wind_down = rest.digest(lambda: pytest.fail("pre-enablement wind_down digest must not list"))
    assert hidden_wind_down["show"] is False and hidden_wind_down["sessions"] == [] and hidden_wind_down["ledger"] == []
    restarted_day1 = RestMode(app_dir=tmp_path, config=rest.config, clock=lambda: clock[0])
    assert json.loads((tmp_path / "rest_mode.json").read_text())["first_enabled_ts"] == first_ts
    assert restarted_day1.digest(lambda: pytest.fail("restart must keep pre-enablement digest hidden"))["show"] is False
    # Next window (2026-12-11 00:00-07:00) is enforced; its digest appears at 07:00 and survives restart.
    clock[0] = ts("2026-12-11 07:00")
    next_start = ts("2026-12-11 00:00")
    rows = [dict(session_id="s1", display_name="s1", agent_backend="pi",
                 updated_ts=next_start + 60, busy=False, unread_count=1, queue_len=0)]
    shown = restarted_day1.digest(lambda: rows)
    assert shown["show"] is True
    assert shown["window"] == {"start_ts": next_start, "end_ts": clock[0]}
    assert [(r["session_id"], r["state"]) for r in shown["sessions"]] == [("s1", "waiting")]
    clock[0] = ts("2026-12-11 09:00")
    restarted_day2 = RestMode(app_dir=tmp_path, config=rest.config, clock=lambda: clock[0])
    assert json.loads((tmp_path / "rest_mode.json").read_text())["first_enabled_ts"] == first_ts
    assert restarted_day2.digest(lambda: rows)["show"] is True


def test_digest_suppressed_at_exact_window_end_on_first_enable(tmp_path):
    rest, _ = mode(tmp_path, "2026-12-10 07:00:00", "00:00-07:00")
    hidden = rest.digest(lambda: pytest.fail("window ending at first_enabled_ts must not list"))
    assert hidden["show"] is False and hidden["sessions"] == [] and hidden["ledger"] == []


def test_existing_state_file_without_first_enabled_ts_backfills_at_load(tmp_path):
    noon = ts("2026-12-10 12:00")
    (tmp_path / "rest_mode.json").write_text(json.dumps({
        "unlocks": {},
        "request": None,
        "ledger": [{"ts": ts("2026-12-10 01:00"), "kind": "server_start", "window_start": ts("2026-12-10 00:00")}],
        "dismissed": [],
        "last_seen_ts": noon,
    }))
    clock = [noon]
    rest = RestMode(app_dir=tmp_path, config=RestConfig("00:00-07:00", 30, 3), clock=lambda: clock[0])
    assert json.loads((tmp_path / "rest_mode.json").read_text())["first_enabled_ts"] == noon
    hidden = rest.digest(lambda: pytest.fail("backfilled first_enabled_ts must suppress prior ended window"))
    assert hidden["show"] is False and hidden["sessions"] == [] and hidden["ledger"] == []
    clock[0] = ts("2026-12-11 07:00")
    assert rest.digest(lambda: [])["show"] is True
