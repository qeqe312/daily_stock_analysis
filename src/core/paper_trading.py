"""Cash-only paper execution, account history, and forward strategy trials."""

from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from zoneinfo import ZoneInfo

CHINA = ZoneInfo("Asia/Shanghai")
FEE = Decimal("0.0005")
SLIPPAGE = Decimal("0.001")
SINGLE_LIMIT = Decimal("0.15")
TOTAL_LIMIT = Decimal("0.50")
LOT = 100
BENCHMARK = "510300"


@dataclass(frozen=True)
class Bar:
    open: Decimal
    close: Decimal
    high: Decimal
    low: Decimal
    volume: int

    @property
    def tradable(self):
        return self.volume > 0 and self.high > self.low


@dataclass(frozen=True)
class Signal:
    code: str
    action: str
    score: int


def money(value):
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def initialize(symbols, now):
    return {
        "schema": 1,
        "symbols": list(symbols),
        "initial_cash": "10000.00",
        "started_at": now.isoformat(),
        "last_session": None,
        "benchmark_start": None,
        "active": {
            "version": 1, "min_score": 65, "hold_sessions": 10,
            "cash": "10000.00", "positions": {}, "orders": [],
        },
        "candidate": None,
        "daily": {},
        "fills": [],
        "signals": {},
        "reviews": {},
    }


def queue(account, code, side, now, source, score=0):
    if any(order["code"] == code and order["side"] == side for order in account["orders"]):
        return
    account["orders"].append({
        "code": code, "side": side, "queued_at": now.isoformat(), "source": source,
        "score": score, "version": account["version"], "hold_sessions": account["hold_sessions"],
    })


def gross_value(account, bars, field):
    return sum(
        getattr(bars[code], field) * pos["shares"]
        for code, pos in account["positions"].items()
    )


def buy_size(cash, equity, exposure, price):
    # Allow for fee rounding before committing to a whole lot.
    target = min(cash, equity * SINGLE_LIMIT, equity * TOTAL_LIMIT - exposure)
    lots = int((target / (price * LOT * (1 + FEE))).to_integral_value(rounding=ROUND_DOWN))
    shares = max(0, lots) * LOT
    gross = money(price * shares)
    if shares and gross + money(gross * FEE) > target:
        shares -= LOT
    return shares


def settle(account, session, bars, prior, fills, label):
    """Fill only orders that existed before the session opened."""
    opening = datetime.combine(date.fromisoformat(session), time(9, 30), CHINA)
    remaining, notes = [], []
    for order in sorted(account["orders"], key=lambda item: (item["side"] != "sell", -item["score"], item["code"])):
        if datetime.fromisoformat(order["queued_at"]) >= opening:
            remaining.append(order)
            continue
        code, side = order["code"], order["side"]
        bar = bars.get(code)
        position = account["positions"].get(code)
        if (side == "sell" and position is None) or (side == "buy" and position is not None):
            continue
        # A missing prior close or an outsized move may indicate an adjustment.
        if not bar or not bar.tradable or code not in prior or abs(bar.open / prior[code].close - 1) > Decimal("0.12"):
            notes.append(f"{label} {code} {side}：行情缺失、单一价或异常跳空")
            if side == "sell":
                remaining.append(order)
            continue
        cash = Decimal(account["cash"])
        price = bar.open * (1 - SLIPPAGE if side == "sell" else 1 + SLIPPAGE)
        if side == "buy":
            if account["positions"].keys() - bars.keys():
                notes.append(f"{label} {code} 买单取消：其他持仓缺开盘行情")
                continue
            exposure = gross_value(account, bars, "open")
            shares = buy_size(cash, cash + exposure, exposure, price)
            if not shares:
                notes.append(f"{label} {code} 买单取消：现金或仓位上限不足一手")
                continue
        else:
            shares = position["shares"]

        gross = money(price * shares)
        fee = money(gross * FEE)
        pnl = None
        if side == "sell":
            proceeds = gross - fee
            pnl = str(proceeds - Decimal(position["cost"]))
            account["cash"] = str(cash + proceeds)
            del account["positions"][code]
        else:
            debit = gross + fee
            account["cash"] = str(cash - debit)
            account["positions"][code] = {
                "shares": shares, "cost": str(debit), "opened": session, "sessions": 0,
                "hold_sessions": order["hold_sessions"],
            }
        fills.append({
            "date": session, "account": label, "version": order["version"], "code": code,
            "side": side, "shares": shares, "price": str(price), "fee": str(fee),
            "pnl": pnl, "source": order["source"], "queued_at": order["queued_at"],
        })
    account["orders"] = remaining
    for pos in account["positions"].values():
        pos["sessions"] += 1
    return notes


def advance(ledger, quotes, now):
    """Apply new confirmed sessions, including already queued orders after missed runs."""
    cutoff = now.date().isoformat()
    sessions = sorted(day for day in quotes[BENCHMARK] if day < cutoff or (day == cutoff and now.time() >= time(15, 5)))
    if not sessions:
        return
    last = ledger["last_session"]
    if last and last < sessions[0]:
        raise ValueError("Saved ledger is older than the available market history")
    start = datetime.fromisoformat(ledger["started_at"])
    candidate = ledger["candidate"]
    accounts = [("主策略", ledger["active"])]
    if candidate:
        accounts.append((candidate["id"], candidate["account"]))
    for index, session in enumerate(sessions):
        if (last and session <= last) or session < start.date().isoformat():
            continue
        bars = {code: series[session] for code, series in quotes.items() if session in series}
        prior_session = sessions[index - 1] if index else ""
        prior = {code: series[prior_session] for code, series in quotes.items() if prior_session in series}
        benchmark = bars[BENCHMARK].close
        if ledger["benchmark_start"] is None:
            ledger["benchmark_start"] = str(benchmark)
        daily = {
            "benchmark_pct": str(money((benchmark / Decimal(ledger["benchmark_start"]) - 1) * 100)),
            "nav": {}, "notes": [],
        }
        for label, account in accounts:
            daily["notes"].extend(settle(account, session, bars, prior, ledger["fills"], label))
            missing = account["positions"].keys() - bars.keys()
            if missing:
                daily["notes"].append(f"{label} {', '.join(sorted(missing))} 缺收盘价，净值待核对")
                daily["nav"][label] = None
            else:
                daily["nav"][label] = str(money(Decimal(account["cash"]) + gross_value(account, bars, "close")))
        ledger["daily"][session] = daily
        ledger["last_session"] = session


def apply_signals(ledger, signals, now, report_source):
    by_code = {signal.code: signal for signal in signals}
    accounts = [ledger["active"]]
    if ledger["candidate"]:
        accounts.append(ledger["candidate"]["account"])
    for account in accounts:
        for code, pos in account["positions"].items():
            signal = by_code.get(code)
            if signal and signal.action == "sell":
                queue(account, code, "sell", now, report_source)
            elif pos["sessions"] >= pos["hold_sessions"]:
                queue(account, code, "sell", now, f"持有满 {pos['hold_sessions']} 个交易日")
        for signal in signals:
            if signal.action == "buy" and signal.score >= account["min_score"] and signal.code not in account["positions"]:
                queue(account, signal.code, "buy", now, report_source, signal.score)


def risk_and_return(values, initial):
    peak = initial
    drawdown = Decimal(0)
    for value in values:
        peak = max(peak, value)
        drawdown = max(drawdown, (peak - value) / peak * 100)
    return (values[-1] / initial - 1) * 100, drawdown


def performance(values, initial):
    if not values:
        return {"return_pct": None, "drawdown_pct": None}
    gain, drawdown = risk_and_return(values, initial)
    return {
        "return_pct": str(money(gain)),
        "drawdown_pct": str(money(drawdown)),
    }


def trial_result(ledger):
    trial = ledger["candidate"]
    if not trial:
        return None
    paired = [
        (Decimal(row["nav"]["主策略"]), Decimal(row["nav"][trial["id"]]))
        for day, row in sorted(ledger["daily"].items())
        if day > trial["started"] and row["nav"].get("主策略") and row["nav"].get(trial["id"])
    ]
    sell_count = {
        label: sum(
            fill["account"] == label and fill["side"] == "sell" and fill["date"] > trial["started"]
            for fill in ledger["fills"]
        )
        for label in ("主策略", trial["id"])
    }
    if len(paired) < 20 or min(sell_count.values()) < 5:
        return {"status": "observing", "paired_days": len(paired), "closed_trades": sell_count}
    initial = Decimal(trial["start_nav"])
    active_values = [row[0] for row in paired]
    candidate_values = [row[1] for row in paired]
    active_gain, active_drawdown = risk_and_return(active_values, initial)
    candidate_gain, candidate_drawdown = risk_and_return(candidate_values, initial)
    promoted = candidate_gain - active_gain >= Decimal("0.50") and candidate_drawdown <= active_drawdown
    return {
        "status": "promoted" if promoted else "rejected", "paired_days": len(paired),
        "closed_trades": sell_count, "id": trial["id"],
        "active": performance(active_values, initial), "candidate": performance(candidate_values, initial),
    }
