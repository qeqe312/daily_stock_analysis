"""Regression tests for forward-only paper fills and account state."""

from datetime import date, datetime, timedelta
from decimal import Decimal
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from src.core.paper_trading import BENCHMARK, CHINA, Bar, advance, initialize, queue, trial_result
from src.services import paper_trading_service as service

CODE = "600410"
SYMBOLS = (CODE,)
SKILLS = Path(__file__).resolve().parents[1] / "strategies"


def now(day, hour=18):
    return datetime.fromisoformat(day).replace(hour=hour, tzinfo=CHINA)


def bar(price="10", *, tradable=True):
    value = Decimal(price)
    return Bar(value, value, value + 1 if tradable else value, value, 1000)


def market(*days):
    return {BENCHMARK: {day: bar("5") for day in days}, CODE: {day: bar() for day in days}}


def report(day, status="市场状态：A股 · 盘后", advice="买入"):
    return (
        f"# 🎯 {day} 决策仪表盘\n{status}\n\n"
        f"## 📊 分析结果摘要\n🟢 **华胜天成({CODE})**: {advice} | 评分 70 | 看多\n"
        "---\n## 个股详情\n"
    )


def test_fills_after_order_time_and_charges_cost():
    day_one, day_two = "2026-12-07", "2026-12-08"
    ledger = initialize(SYMBOLS, now(day_one))
    quotes = market(day_one, day_two)
    queue(ledger["active"], CODE, "buy", now(day_one), "current report", score=70)
    advance(ledger, quotes, now(day_one))
    assert ledger["fills"] == []
    advance(ledger, quotes, now(day_two))
    assert ledger["fills"][0]["date"] == day_two
    assert ledger["fills"][0]["shares"] == 100
    assert ledger["active"]["cash"] == "8998.50"
    assert ledger["daily"][day_two]["nav"]["主策略"] == "9998.50"
    advance(ledger, quotes, now(day_two))
    assert len(ledger["fills"]) == 1


def test_buy_expires_when_locked_and_existing_sell_waits():
    first, second, third, fourth = "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10"
    quotes = market(first, second, third, fourth)
    ledger = initialize(SYMBOLS, now(first))
    account = ledger["active"]
    queue(account, CODE, "buy", now(first), "current report", score=70)
    quotes[CODE][second] = bar(tradable=False)
    advance(ledger, quotes, now(second))
    assert not account["orders"] and not account["positions"]
    queue(account, CODE, "buy", now(second), "new report", score=70)
    advance(ledger, quotes, now(third))
    assert account["positions"][CODE]["shares"] == 100
    queue(account, CODE, "sell", now(third), "sell report")
    quotes[CODE].pop(fourth)
    advance(ledger, quotes, now(fourth))
    assert account["orders"][0]["side"] == "sell"
    assert ledger["daily"][fourth]["nav"]["主策略"] is None


def test_postmarket_report_rejects_ambiguous_and_intraday_signals():
    day = "2026-12-07"
    signals = service.parse_report(report(day), day, SYMBOLS)
    assert [(signal.code, signal.action, signal.score) for signal in signals] == [(CODE, "buy", 70)]
    english = "# 2026-12-07 Dashboard\nMarket status: A-shares · Post-market\n## 📊 Summary\n**X(600410)**: Sell | Score 35\n"
    assert service.parse_report(english, day, SYMBOLS)[0].action == "sell"
    ambiguous = report(day).replace("---", f"**XYZ({CODE})**: 卖出 | 评分 31 | 看空\n---")
    assert service.parse_report(ambiguous, day, SYMBOLS) == []
    with pytest.raises(ValueError):
        service.parse_report(report(day, status="市场状态：A股 · 盘中"), day, SYMBOLS)


def test_delayed_same_day_report_and_repeated_runs(tmp_path, monkeypatch):
    day = "2026-12-07"
    quotes = market(day, "2026-12-08")
    monkeypatch.setattr(service, "load_bars", lambda code: quotes[code])
    service.run(tmp_path, SYMBOLS, now(day), False, SKILLS)
    assert "暂无" not in (tmp_path / "paper_trading" / "latest.md").read_text(encoding="utf-8").splitlines()[2]
    (tmp_path / "report_20261207.md").write_text(report(day), encoding="utf-8")
    service.run(tmp_path, SYMBOLS, now(day), False, SKILLS)
    service.run(tmp_path, SYMBOLS, now("2026-12-08"), False, SKILLS)
    ledger_file = tmp_path / "paper_trading" / "ledger.json"
    before = ledger_file.read_bytes()
    service.run(tmp_path, SYMBOLS, now("2026-12-08"), False, SKILLS)
    assert ledger_file.read_bytes() == before
    assert before.count(b'"side": "buy"') == 1


def test_candidate_must_pass_paired_days_fills_and_drawdown():
    ledger = initialize(SYMBOLS, now("2026-12-07"))
    ledger["candidate"] = {"id": "trial", "started": "2026-12-07", "start_nav": "10000.00"}
    for i in range(1, 21):
        day = (date(2026, 12, 7) + timedelta(days=i)).isoformat()
        ledger["daily"][day] = {"nav": {"主策略": "10000", "trial": "10060"}}
        if i < 6:
            ledger["fills"].append({"date": day, "account": "主策略", "side": "sell"})
            if i < 5:
                ledger["fills"].append({"date": day, "account": "trial", "side": "sell"})
    assert trial_result(ledger)["status"] == "observing"
    ledger["fills"].append({"date": "2026-12-12", "account": "trial", "side": "sell"})
    assert trial_result(ledger)["status"] == "promoted"
    ledger["daily"]["2026-12-08"]["nav"]["trial"] = "9700"
    assert trial_result(ledger)["status"] == "rejected"


def test_model_receives_catalog_and_can_only_propose_allowed_parameters(monkeypatch):
    day = "2026-12-07"
    ledger = initialize(SYMBOLS, now(day))
    ledger["last_session"] = day
    proposal = {"min_score": 70, "reference_id": "bull_trend", "reason": "核对较强信号"}

    def generate(prompt, **kwargs):
        context = json.loads(prompt.split("\n\n", 1)[1])
        assert len(context["strategy_references"]) == 20
        return SimpleNamespace(
            model="test",
            text=json.dumps({
                "references": [{"id": "bull_trend", "status": "supported", "evidence": "有量价证据"}],
                "proposal": proposal,
            }),
        )

    adapter = SimpleNamespace(GeminiAnalyzer=lambda: SimpleNamespace(generate_text_with_metadata=generate))
    monkeypatch.setitem(sys.modules, "src.analyzer", adapter)
    options = service.candidate_options(ledger["active"])
    advice = service.consult_model(ledger, market(day), [], SKILLS, options)
    assert advice["proposal"]["params"] == {"min_score": 70}
    assert advice["references"][0]["sha256"]
    proposal["hold_sessions"] = 5
    assert "proposal" not in service.consult_model(ledger, market(day), [], SKILLS, options)
    assert ledger["active"]["min_score"] == 65
