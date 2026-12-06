"""Generation speed: the last model call's tok/s, the session average, and their surfaces.

Rates count all output tokens over the call's latency, reasoning included; narrowing drops the speed together
with the cost, never the cost alone; nothing the model sees ever mentions the speed.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from prompt_toolkit.data_structures import Size
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from fakes import load_runtime
from freehand import session, style, tui, ui
from freehand.control import Controller

DARK = style.PALETTES["dark"]


class Sized(DummyOutput):
    def __init__(self, columns: int, rows: int = 40) -> None:
        self.columns, self.rows = columns, rows

    def get_size(self) -> Size:
        return Size(rows=self.rows, columns=self.columns)


def make_agent(tmp_path):
    mod = load_runtime(tmp_path / "s")
    return mod.Agent(tmp_path / "s")


def footer_text(columns):
    area = tui.InputArea(host=SimpleNamespace(busy=False, palette=DARK, activity=lambda: [],
                                              footer_parts=lambda: ("m · high", 0.42, "≈$1.23 · 50 tok/s")),
                         commands={}, files=None, history=InMemoryHistory(), style=style.pt_style(DARK),
                         input=create_pipe_input().__enter__(), output=Sized(columns))
    return "".join(t for _, t in area._footer())


def test_no_rate_before_any_model_call(tmp_path):
    agent = make_agent(tmp_path)
    assert ui.tps_text(agent.meta) == "" and ui.avg_tps_text(agent.meta) == ""
    assert "tok/s" not in ui.status_text(agent) and "tok/s" not in ui.footer_parts(agent)[1]
    assert "tok/s" not in agent.status_line()                       # the model never sees the speed


def test_last_call_rate_shown_in_status_footer_and_state(tmp_path):
    agent = make_agent(tmp_path)
    assert agent.meta["last_call_at"] == 0
    agent.account({"usage": {"input_tokens": 100, "output_tokens": 200}, "_latency_s": 4.0})
    assert agent.meta["last_call_at"] > 0
    assert ui.tps_text(agent.meta) == "50 tok/s"
    assert "50 tok/s" in ui.status_text(agent) and "50 tok/s" in ui.footer_parts(agent)[1]
    assert "tok/s" not in agent.status_line()


def test_second_call_replaces_the_first(tmp_path):
    agent = make_agent(tmp_path)
    agent.account({"usage": {"input_tokens": 100, "output_tokens": 200}, "_latency_s": 4.0})
    agent.account({"usage": {"input_tokens": 100, "output_tokens": 100}, "_latency_s": 1.0})
    assert ui.tps_text(agent.meta) == "100 tok/s"
    assert "100 tok/s (avg 60 tok/s)" in ui.status_text(agent)


def test_compaction_summary_keeps_the_replys_speed(tmp_path):
    agent = make_agent(tmp_path)
    agent.account({"usage": {"input_tokens": 100, "output_tokens": 200}, "_latency_s": 4.0})
    at = agent.meta["last_call_at"]
    agent._compacting = True
    agent.account({"usage": {"input_tokens": 900, "output_tokens": 30}, "_latency_s": 0.5})
    agent._compacting = False
    assert agent.meta["last_call_at"] == at
    assert ui.tps_text(agent.meta) == "50 tok/s"                         # the summary's 60 tok/s must not leak


def test_zero_latency_and_no_output_never_divide(tmp_path):
    agent = make_agent(tmp_path)
    agent.account({"usage": {"input_tokens": 10, "output_tokens": 10}, "_latency_s": 0})
    assert ui.tps_text(agent.meta) == ""
    agent.account({"usage": {"input_tokens": 10, "output_tokens": 0}, "_latency_s": 2.0})
    assert ui.tps_text(agent.meta) == ""


def test_slow_rates_keep_a_decimal(tmp_path):
    agent = make_agent(tmp_path)
    agent.account({"usage": {"input_tokens": 10, "output_tokens": 11}, "_latency_s": 2.5})
    assert ui.tps_text(agent.meta) == "4.4 tok/s"


def test_old_sessions_fall_back_to_the_session_average(tmp_path):
    agent = make_agent(tmp_path)
    agent.meta.update(output_tokens=300, model_latency_s=6.0)
    assert ui.tps_text(agent.meta) == "" and ui.avg_tps_text(agent.meta) == "50 tok/s"
    assert "50 tok/s (avg)" in ui.status_text(agent) and "50 tok/s (avg)" in ui.footer_parts(agent)[1]


def test_narrowing_never_keeps_the_speed_without_the_cost():
    for columns in range(40, 130):
        shown = footer_text(columns)
        assert not ("tok/s" in shown and "$" not in shown)


def test_state_exposes_both_rates(tmp_path):
    d = session.create(tmp_path, interactive=True)
    c = Controller(d, Path(session.info(d)["cwd"]))
    assert c.state()["tps"] == "" and c.state()["avg_tps"] == "" and c.state()["tps_at"] == 0
    c.agent.account({"usage": {"input_tokens": 10, "output_tokens": 100}, "_latency_s": 2.0})
    assert c.state()["tps"] == "50 tok/s" and c.state()["avg_tps"] == "50 tok/s"
    assert c.state()["tps_at"] > 0


def test_visible_rate_excludes_reasoning(tmp_path):
    agent = make_agent(tmp_path)
    agent.account({"usage": {"input_tokens": 100, "output_tokens": 200,
                             "output_tokens_details": {"reasoning_tokens": 120}}, "_latency_s": 4.0})
    assert ui.tps_text(agent.meta) == "50 tok/s"
    assert ui.visible_tps_text(agent.meta) == "20 tok/s"
    assert "20 tok/s visible" in ui.status_text(agent)


def test_no_visible_rate_without_reasoning(tmp_path):
    agent = make_agent(tmp_path)
    agent.account({"usage": {"input_tokens": 100, "output_tokens": 200}, "_latency_s": 4.0})
    assert ui.visible_tps_text(agent.meta) == ""


def test_footer_decays_to_the_average_when_stale(tmp_path):
    agent = make_agent(tmp_path)
    agent.account({"usage": {"input_tokens": 100, "output_tokens": 200}, "_latency_s": 4.0})
    assert ui.display_tps(agent.meta) == "50 tok/s"
    agent.meta["last_call_at"] -= 3600
    assert ui.display_tps(agent.meta) == "50 tok/s (avg)"
    assert "2m ago" not in ui.status_text(agent) and "1h ago" in ui.status_text(agent)


def test_guards_never_raise_or_go_negative():
    assert ui.fmt_rate(10, 0) == "" and ui.fmt_rate(-5, 2) == ""
    assert ui.fmt_rate("x", 2) == "" and ui.fmt_rate(5, 1) == "5.0 tok/s"
    assert ui.fmt_live(0) == "" and ui.fmt_live(-3) == "" and ui.fmt_live(48.4) == "~48 tok/s"
