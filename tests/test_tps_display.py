"""Generation speed: the last model call's tok/s, with a session average for older sessions."""
from __future__ import annotations

from pathlib import Path

from fakes import load_runtime
from freehand import session, ui
from freehand.control import Controller


def make_agent(tmp_path):
    mod = load_runtime(tmp_path / "s")
    return mod.Agent(tmp_path / "s")


def test_no_rate_before_any_model_call(tmp_path):
    agent = make_agent(tmp_path)
    assert ui.tps_text(agent) == ""
    assert "tok/s" not in ui.status_text(agent)
    assert "tok/s" not in ui.footer_parts(agent)[1]


def test_last_call_rate_shown_in_status_and_footer(tmp_path):
    agent = make_agent(tmp_path)
    agent.account({"usage": {"input_tokens": 100, "output_tokens": 200}, "_latency_s": 4.0})
    assert ui.tps_text(agent) == "50 tok/s"
    assert "50 tok/s" in ui.status_text(agent)
    assert "50 tok/s" in ui.footer_parts(agent)[1]


def test_zero_latency_never_divides(tmp_path):
    agent = make_agent(tmp_path)
    agent.account({"usage": {"input_tokens": 10, "output_tokens": 10}, "_latency_s": 0})
    assert ui.tps_text(agent) == ""


def test_old_sessions_fall_back_to_the_session_average(tmp_path):
    agent = make_agent(tmp_path)
    agent.meta.update(output_tokens=300, model_latency_s=6.0)
    assert ui.tps_text(agent) == "50 tok/s (avg)"


def test_state_exposes_tps(tmp_path):
    d = session.create(tmp_path, interactive=True)
    c = Controller(d, Path(session.info(d)["cwd"]))
    assert c.state()["tps"] == ""
    c.agent.account({"usage": {"input_tokens": 10, "output_tokens": 100}, "_latency_s": 2.0})
    assert c.state()["tps"] == "50 tok/s"
