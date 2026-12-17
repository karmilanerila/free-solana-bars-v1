#!/usr/bin/env python3
"""Hourly Solana bars bot: inverse-volatility basket with regime exposure.

Protocol: agent-fun/bars-replay/v1. The harness sends one hello line, then a
batch per bar; this bot answers every batch with one reply line of orders.
Orders decided on a bar fill at the next bar's open, so every decision here
uses only bars already seen. The strategy is deterministic: no clock, no
environment, no randomness.

Idea, in one paragraph: buy-and-hold is the bar to beat, and hourly momentum
across these seven symbols is close to noise, so the edge is exposure, not
picking. Start 65% invested in an inverse-volatility basket (calm symbols
carry more weight than the memecoins), then every 12 bars re-read the
basket trend and breadth: scale toward fully invested when the trend is up,
toward cash when it is down, with a mild tilt toward relative strength and
a wide 7% stop per position. Rebalancing uses a 6%-of-equity band so fees
and pool impact (10 bps fee + 5 bps slippage + size impact per fill) are
paid rarely, and a pacing rule guarantees the minimum-trades guardrail is
cleared with margin even in a flat, quiet window.
"""

import json
import math
import statistics
import sys

# Prior hourly volatility per symbol, from the published dev window. Only
# used for the opening basket, before any live bar history exists.
PRIOR_VOL = {
    "WETH": 0.0055,
    "SOL": 0.0063,
    "JITOSOL": 0.0063,
    "WIF": 0.0093,
    "RAY": 0.0097,
    "POPCAT": 0.0099,
    "FARTCOIN": 0.0107,
}
DEFAULT_VOL = 0.0080

INIT_EXPOSURE = 0.65      # opening basket, fraction of equity
EPOCH = 12                # bars between exposure re-reads
BAND = 0.06               # rebalance only past this equity-weight gap
WEIGHT_CAP = 0.24         # per-symbol cap, under the harness 25% cap
TILT = 0.3                # relative-strength tilt strength
STOP = 0.07               # per-position hard stop from average entry
BUY_SLIPPAGE_BPS = 350    # bound on adverse move to next open, buys
SELL_SLIPPAGE_BPS = 600   # exits get more room than entries
GUARDRAIL_TARGET = 12     # fills wanted by bar 60 (guardrail minimum is 8)
GUARDRAIL_BY_BAR = 60


def inv_vol_weights(vols, cap):
    """Weights proportional to 1/volatility, capped, summing to 1."""
    raw = {s: 1.0 / max(v, 0.0015) for s, v in vols.items()}
    total = sum(raw.values())
    w = {s: raw[s] / total for s in raw}
    for _ in range(4):
        over = sum(max(0.0, w[s] - cap) for s in w)
        if over <= 0:
            break
        room = [s for s in w if w[s] < cap]
        for s in w:
            w[s] = min(cap, w[s])
        if not room:
            break
        for s in room:
            w[s] += over / len(room)
    return w


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.price_scale = {s["symbol"]: 10 ** s["price_scale"] for s in hello["symbols"]}
        self.qty_scale = {s["symbol"]: 10 ** s["qty_scale"] for s in hello["symbols"]}
        self.quote_scale = 10 ** hello["capital"]["quote_scale"]
        self.warmup = int(hello.get("warmup_bars", 0))
        self.closes = {s: [] for s in self.symbols}
        self.cash = 0.0
        self.equity = 0.0
        self.positions = {}   # symbol -> {"qty_raw": int, "value": usd, "entry": usd}
        self.fills = 0
        self.order_seq = 0
        self.started = False

    # -- state ---------------------------------------------------------
    def apply_batch(self, batch):
        for bar in batch["bars"]:
            sym = bar["symbol"]
            if sym in self.closes:
                self.closes[sym].append(int(bar["c"]) / self.price_scale[sym])
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled" and not str(fill.get("client_id", "")).startswith("_"):
                self.fills += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"]) / self.quote_scale
        self.equity = int(account["equity_quote_units"]) / self.quote_scale
        self.positions = {}
        for pos in account["positions"]:
            sym = pos["symbol"]
            qty_raw = int(pos["qty"])
            qty = qty_raw / self.qty_scale[sym]
            cost = int(pos["cost_quote_units"]) / self.quote_scale
            last = self.closes[sym][-1] if self.closes[sym] else 0.0
            self.positions[sym] = {
                "qty_raw": qty_raw,
                "value": qty * last,
                "entry": cost / qty if qty > 0 else last,
            }

    # -- signals -------------------------------------------------------
    def ret_over(self, sym, look):
        c = self.closes[sym]
        if len(c) < 3:
            return 0.0
        base = c[-1 - look] if len(c) > look else c[0]
        return c[-1] / base - 1.0 if base > 0 else 0.0

    def vol_over(self, sym, look):
        c = self.closes[sym][-(look + 1):]
        if len(c) < 4:
            return PRIOR_VOL.get(sym, DEFAULT_VOL)
        rets = [math.log(c[i] / c[i - 1]) for i in range(1, len(c)) if c[i - 1] > 0]
        if len(rets) < 3:
            return PRIOR_VOL.get(sym, DEFAULT_VOL)
        return max(statistics.pstdev(rets), 0.0015)

    def regime_exposure(self):
        r12 = {s: self.ret_over(s, 12) for s in self.symbols}
        r24 = {s: self.ret_over(s, 24) for s in self.symbols}
        trend = 0.6 * statistics.mean(r12.values()) + 0.4 * statistics.mean(r24.values())
        breadth = sum(1 for s in self.symbols if r12[s] > 0) / len(self.symbols)
        if trend > 0.008 and breadth >= 0.5:
            return 0.97
        if trend > 0.0:
            return 0.92
        if trend > -0.008:
            return 0.70
        if trend > -0.02:
            return 0.30
        return 0.05

    def target_weights(self, exposure):
        vols = {s: self.vol_over(s, 12) for s in self.symbols}
        base = inv_vol_weights(vols, WEIGHT_CAP)
        raw = {}
        for s in self.symbols:
            mom = 0.65 * self.ret_over(s, 12) + 0.35 * self.ret_over(s, 24)
            raw[s] = mom / (vols[s] * math.sqrt(12))
        mean_raw = statistics.mean(raw.values())
        weights = {}
        for s in self.symbols:
            tilt = 1.0 + TILT * max(-1.0, min(1.5, raw[s] - mean_raw))
            weights[s] = base[s] * tilt
            if self.ret_over(s, 12) < -0.03:
                weights[s] *= 0.4
        total = sum(weights.values()) or 1.0
        return {s: min(WEIGHT_CAP, exposure * weights[s] / total) for s in self.symbols}

    # -- orders --------------------------------------------------------
    def buy_order(self, sym, usd):
        self.order_seq += 1
        return {
            "side": "buy",
            "client_id": "o%d" % self.order_seq,
            "symbol": sym,
            "notional_quote_units": str(int(usd * self.quote_scale)),
            "max_slippage_bps": BUY_SLIPPAGE_BPS,
        }

    def sell_order(self, sym, frac):
        self.order_seq += 1
        qty_raw = int(self.positions[sym]["qty_raw"] * min(max(frac, 0.0), 1.0))
        if qty_raw <= 0:
            qty_raw = self.positions[sym]["qty_raw"]
        return {
            "side": "sell",
            "client_id": "o%d" % self.order_seq,
            "symbol": sym,
            "qty": str(max(qty_raw, 1)),
            "max_slippage_bps": SELL_SLIPPAGE_BPS,
        }

    def decide(self, seq):
        bar_index = seq - self.warmup
        if bar_index < 0 or self.equity <= 0:
            return []
        orders = []

        # Opening basket on the first tradable bar.
        if not self.started:
            self.started = True
            vols = {s: PRIOR_VOL.get(s, DEFAULT_VOL) for s in self.symbols}
            weights = inv_vol_weights(vols, WEIGHT_CAP)
            for sym in sorted(self.symbols):
                usd = INIT_EXPOSURE * weights[sym] * self.equity
                if usd >= 50:
                    orders.append(self.buy_order(sym, usd))
            return orders

        # Wide hard stop, checked every bar.
        stopped = set()
        for sym in sorted(self.positions):
            pos = self.positions[sym]
            last = self.closes[sym][-1] if self.closes[sym] else 0.0
            if pos["entry"] > 0 and last < pos["entry"] * (1.0 - STOP):
                orders.append(self.sell_order(sym, 1.0))
                stopped.add(sym)

        # Exposure re-read every EPOCH bars.
        if bar_index % EPOCH == 0 and bar_index >= EPOCH:
            target = self.target_weights(self.regime_exposure())
            buys = []
            for sym in sorted(self.symbols):
                if sym in stopped:
                    continue
                current = self.positions.get(sym, {}).get("value", 0.0) / self.equity
                diff = target[sym] - current
                if diff > BAND:
                    room = 0.245 * self.equity - self.positions.get(sym, {}).get("value", 0.0)
                    usd = min(diff * self.equity, max(room, 0.0))
                    if usd >= 50:
                        buys.append((sym, usd))
                elif diff < -BAND and sym in self.positions:
                    frac = min(1.0, -diff / current) if current > 0 else 0.0
                    if frac > 0.2:
                        orders.append(self.sell_order(sym, frac))
            # A sell in this reply cannot fund a buy in the same reply.
            budget = self.cash * 0.97
            total_buys = sum(usd for _, usd in buys)
            scale = min(1.0, budget / total_buys) if total_buys > 0 else 1.0
            for sym, usd in buys:
                if usd * scale >= 50:
                    orders.append(self.buy_order(sym, usd * scale))

        # Guardrail pacing: enough fills, with margin, even if quiet.
        if bar_index >= 10:
            schedule = GUARDRAIL_TARGET * min(1.0, max(0, bar_index - 8) / (GUARDRAIL_BY_BAR - 8))
            sol = "SOL" if "SOL" in self.symbols else sorted(self.symbols)[0]
            if self.fills + len(orders) < schedule and all(o["symbol"] != sol for o in orders):
                if sol in self.positions and self.positions[sol]["value"] < 700:
                    orders.append(self.sell_order(sol, 1.0))
                elif self.cash > 1000:
                    orders.append(self.buy_order(sol, 300.0))
        return orders[:16]


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            bot.apply_batch(msg)
            reply = {"type": "reply", "seq": msg["seq"], "orders": bot.decide(msg["seq"])}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
