"""Render the figures embedded in README.md / RESULTS.md from real results.

Produces three PNGs in ``docs/assets/`` using a dark theme that matches the web
dashboard:

    fig_ablation.png   out-of-sample return, single-path vs domain-randomized
    fig_baselines.png   agent vs every baseline on the real test data
    fig_equity.png      representative held-out equity curve (agent vs buy&hold)

Run from the repo root (after a ``--real`` build + an ablation run):

    python tools/make_figures.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
import numpy as np

# Run as a script, tools/ is on the path but the repository root is not.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rl_trader.config.training_config import crypto_config, stock_config  # noqa: E402
from rl_trader.envs import make_env  # noqa: E402
from rl_trader.evaluation.baselines import evaluate_baselines  # noqa: E402
from rl_trader.evaluation.evaluate_agent import backtest  # noqa: E402
from server.policy import Policy  # noqa: E402

ASSETS = os.path.join("docs", "assets")

# Filled by fig_baselines_and_equity(); written out by dump_baselines().
DETAIL: dict = {}
# docs/styles.css tokens: gold is always the agent, graphite the benchmark.
BG = "#121821"
FG = "#e4e8ec"
GOLD = "#e0b354"
GREY = "#8a96a3"
DIM = "#566270"      # the other baselines
RED = "#e5776b"
EDGE = "#2a3440"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
    "axes.edgecolor": EDGE, "grid.color": EDGE,
    "axes.axisbelow": True, "font.size": 11, "axes.titleweight": "bold",
})


def _cfg(market):
    return stock_config() if market == "stock" else crypto_config()


def _basket(market, data_dir="data/raw"):
    """Held-out splits for every ticker, built the way the agent was trained.

    The market index has to be merged in before the features are computed. Four
    of the agent's 28 inputs are cross-asset (rel_return_5/20, market_trend,
    market_ret_20) and without a reference series they are not merely noisy --
    they come back at exactly zero, std 0. This function omitted the merge while
    every other real-data tool performed it, so the figures and baselines.json
    scored the policy on an observation it had never trained against, and
    RESULTS.md carried two different held-out returns for the same run: -14.1%
    here against -4.7% from the headline and supervised tables.
    """
    # The shared loader: same split as build_site_data.py trained on (one calendar
    # cut by default, RESULTS.md §10c), with the market index merged.
    from tools.real_significance import load_real_basket

    return load_real_basket(data_dir, market)


class _ServedPolicy:
    """The committed policy the site serves, in the shape backtest() expects.

    checkpoints/ is not in the repository, so a local .pt there can be a different
    training run from the published one. server/models/*.npz always matches it.
    """

    def __init__(self, market):
        self._policy = Policy.load(os.path.join("server", "models", f"ppo_{market}.npz"), market)

    def select_action(self, obs, deterministic=True):
        return np.array([self._policy.act(obs)], dtype=np.float32), None, None


# --------------------------------------------------------------------------- #
def fig_ablation():
    """Out-of-sample return: single-path vs domain-randomized (the money chart).

    Reads the MULTI-SEED result (tools/ablation_multiseed.py), not the old
    single-seed ablation.json. A single run of the domain-randomized arm is not
    reproducible -- it draws a fresh unseeded path every episode -- so a chart of
    one run per arm was never a controlled comparison. Error bars are the
    bootstrap CI of the mean across seeds, and the seeds are drawn individually.
    """
    src = os.path.join(ASSETS, "ablation_multiseed.json")
    if not os.path.exists(src):
        raise SystemExit(f"missing {src} -- run tools/ablation_multiseed.py first")
    with open(src, encoding="utf-8") as fh:
        data = json.load(fh)["summary"]

    n = len(data["seeds"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, market in zip(axes, ("stock", "crypto")):
        d = data["markets"][market]
        xs = [0, 1]
        colors = [RED, GOLD]
        for x, key, c in zip(xs, ("single", "domain"), colors):
            mu = d[key]["oos_mean"] * 100
            lo, hi = (v * 100 for v in d[key]["oos_ci"])
            ax.bar(x, mu, width=0.6, color=c, edgecolor="none", alpha=0.55)
            ax.plot([x, x], [lo, hi], color=c, linewidth=2, solid_capstyle="butt")
            pts = np.array(d[key]["oos_per_seed"]) * 100
            ax.plot(x + np.linspace(-0.14, 0.14, len(pts)), pts, "o",
                    ms=5, color=c, mew=0, zorder=3)
        ax.axhline(0, color="#3a434f", linewidth=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(["single-path", "domain-random"])
        ax.set_title(market.capitalize())
        ax.set_ylabel("Out-of-sample return (%)")
        ax.grid(axis="y", alpha=0.3)
        # Headroom first, then annotate in axes coords -- placing this in DATA
        # coords pushes it outside the axes and into the title.
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y, hi_y + 0.22 * (hi_y - lo_y))
        s = d["single"]
        ax.text(0.5, 0.97,
                f"single-path in-sample spans "
                f"{s['in_min'] * 100:,.0f}% to {s['in_max'] * 100:,.0f}%",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=8, color=GREY)
    fig.suptitle(f"Domain randomization fixes overfitting "
                 f"(held-out return, {n} seeds, bootstrap 95% CI)",
                 fontsize=13, color=FG)
    fig.tight_layout()
    out = os.path.join(ASSETS, "fig_ablation.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"wrote {out}")


def _agent_and_baselines(market):
    cfg = _cfg(market)
    agent = _ServedPolicy(market)
    basket = _basket(market)
    agent_runs, baseline_acc, equities = [], {}, []
    # Sharpe and drawdown are collected alongside return so RESULTS.md can be
    # generated from the same pass that draws the figure, instead of having the
    # table transcribed by hand and then drifting away from it.
    agent_metrics, wins = [], 0
    for ticker, splits in basket.items():
        test = splits["test"]
        env = make_env(market, test, cfg.env, cfg.reward, random_start=False)
        res = backtest(agent, env, market=market)
        agent_runs.append(res.metrics["total_return"])
        agent_metrics.append(res.metrics)
        w = cfg.env.window_size
        prices = test.prices[w - 1:]
        bench = cfg.env.initial_balance * (prices / prices[0])
        equities.append((res.metrics["total_return"], res.equity_curve, bench, ticker))
        bl = evaluate_baselines(test, cfg.env, cfg.reward, market=market)
        for name, m in bl.items():
            baseline_acc.setdefault(name, []).append(m)
        bh = bl.get("buy_and_hold")
        if bh is not None and res.metrics["total_return"] > bh["total_return"]:
            wins += 1
    means = {"PPO agent": float(np.mean(agent_runs))}
    for name, vals in baseline_acc.items():
        means[name] = float(np.mean([m["total_return"] for m in vals]))

    keys = ("total_return", "sharpe", "max_drawdown")
    detail = {
        "n_tickers": len(agent_runs),
        "agent_beats_bh": wins,
        "strategies": {
            "PPO agent": {k: float(np.mean([m[k] for m in agent_metrics])) for k in keys},
            **{name: {k: float(np.mean([m[k] for m in vals])) for k in keys}
               for name, vals in baseline_acc.items()},
        },
    }
    # Representative equity = ticker with median agent return.
    equities.sort(key=lambda e: e[0])
    rep = equities[len(equities) // 2]
    return means, rep, detail


def fig_baselines_and_equity():
    """Agent-vs-baselines bars + a representative held-out equity curve."""
    order = ["PPO agent", "buy_and_hold", "ma_crossover", "random", "flat"]
    labels = {"PPO agent": "PPO agent", "buy_and_hold": "Buy & hold",
              "ma_crossover": "MA cross", "random": "Random", "flat": "Flat"}
    colors = {"PPO agent": GOLD, "buy_and_hold": GREY, "ma_crossover": DIM,
              "random": DIM, "flat": DIM}

    bfig, baxes = plt.subplots(1, 2, figsize=(10, 4.2))
    efig, eaxes = plt.subplots(1, 2, figsize=(10, 4.0))

    for bax, eax, market in zip(baxes, eaxes, ("stock", "crypto")):
        means, rep, detail = _agent_and_baselines(market)
        DETAIL[market] = detail
        names = [n for n in order if n in means]
        vals = [means[n] * 100 for n in names]
        bax.bar([labels[n] for n in names], vals,
                color=[colors[n] for n in names], width=0.66, edgecolor="none")
        bax.axhline(0, color="#3a434f", linewidth=1)
        bax.set_title(market.capitalize())
        bax.set_ylabel("Mean return (%)")
        bax.grid(axis="y", alpha=0.3)
        bax.tick_params(axis="x", labelrotation=20)

        _, agent_eq, bench_eq, ticker = rep
        eax.plot(bench_eq / bench_eq[0], color=GREY, linewidth=1.8, label="Buy & hold")
        eax.plot(np.asarray(agent_eq) / agent_eq[0], color=GOLD, linewidth=2.0, label="PPO agent")
        eax.set_title(f"{market.capitalize()} — {ticker} (held-out)")
        eax.set_xlabel("Trading day")
        eax.set_ylabel("Growth of $1")
        eax.grid(alpha=0.3)
        eax.legend(facecolor=BG, edgecolor=EDGE, labelcolor=FG, fontsize=9)

    bfig.suptitle("Real out-of-sample: agent vs. baselines (mean over basket)",
                  fontsize=13, color=FG)
    bfig.tight_layout()
    bout = os.path.join(ASSETS, "fig_baselines.png")
    bfig.savefig(bout, dpi=130)
    plt.close(bfig)
    print(f"wrote {bout}")

    efig.suptitle("Representative held-out equity curve", fontsize=13, color=FG)
    efig.tight_layout()
    eout = os.path.join(ASSETS, "fig_equity.png")
    efig.savefig(eout, dpi=130)
    plt.close(efig)
    print(f"wrote {eout}")



def dump_baselines():
    """Write the numbers behind fig_baselines.png so the prose can cite them.

    The figure showed the comparison; RESULTS.md restated it in a table typed by
    hand, which is how that table came to claim a +275.5% crypto agent long after
    the run behind it had been superseded. tools/sync_docs.py regenerates the
    table from this file.
    """
    if not DETAIL:
        return
    import datetime
    out = os.path.join(ASSETS, "baselines.json")
    payload = {
        "generated": datetime.date.today().isoformat(),
        "note": ("Mean over the held-out basket, one training seed. Read with the "
                 "multi-seed study -- a single seed is not evidence."),
        "markets": DETAIL,
    }
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"wrote {out}")


def main():
    os.makedirs(ASSETS, exist_ok=True)
    fig_ablation()
    fig_baselines_and_equity()
    dump_baselines()


if __name__ == "__main__":
    main()
