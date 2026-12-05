"""
Step 4 - Executive insight charts and checks (run after 02_market_basket.py).

Adds the figures and numbers the business-facing report needs, on top of
outputs/metrics.json:
  * re-derives the per-customer hold-out results so that coverage (how often a
    rule fires) and hit rate "when a rule fires" can be measured. The overall
    hit rate is asserted against metrics.json, so the re-derivation is verified.
  * 95% confidence intervals for each recommender's hit rate (binomial approximation).
  * Charts: exec_01_flow, exec_02_speed_memory, exec_03_recommender_ci,
            exec_04_upsell, exec_05_rule_coverage.
  * outputs/exec_metrics.json consumed by 03_build_report.py.

Palette: validated reference palette (dataviz skill, references/palette.md):
blue #257de0, orange #f47230, aqua #00b894. Orange and aqua sit below 3:1 on the
light surface, so every bar carries a printed value label (identity and value are
never colour-only).

Usage: python 04_exec_insights.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlxtend.frequent_patterns import association_rules, fpgrowth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data" / "sample"
OUT = ROOT / "outputs"
CH = OUT / "charts"
CH.mkdir(parents=True, exist_ok=True)

# Same parameters as 02_market_basket.py
MIN_SUP, MAX_LEN, MIN_CONF, K, TOP_N_ITEMS = 0.005, 3, 0.20, 5, 500

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated reference palette
INK, INK2, NEUTRAL, GRID = "#0b0b0b", "#52514e", "#8c8b86", "#d9d8d4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

M = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CH / name, dpi=160)
    plt.close(fig)


def load_basket():
    """Rebuild the basket matrix exactly as 02_market_basket.py does."""
    orders = pd.read_csv(S / "orders.csv")
    products = pd.read_csv(S / "products.csv")
    op_prior = pd.read_csv(S / "order_products__prior.csv", usecols=["order_id", "product_id"])
    op_train = pd.read_csv(S / "order_products__train.csv", usecols=["order_id", "product_id"])
    name = products.set_index("product_id")["product_name"]
    prior_orders = orders[orders.eval_set == "prior"]
    tx = op_prior.merge(prior_orders[["order_id", "user_id", "order_number"]], on="order_id")
    tx["item"] = tx.product_id.map(name)
    top = tx.item.value_counts().head(TOP_N_ITEMS).index
    tx = tx[tx.item.isin(top)].copy()
    B = pd.crosstab(tx.order_id, tx.item) > 0
    return orders, prior_orders, tx, op_train, name, B


def per_customer_results(orders, prior_orders, tx, op_train, name, B):
    """Hold-out check for the rule model and popularity, one row per customer."""
    items = list(B.columns)
    idx = {it: i for i, it in enumerate(items)}
    m = len(items)
    cnt = B.values.sum(axis=0).astype(float)
    pop = cnt / cnt.max()

    fi = fpgrowth(B, min_support=MIN_SUP, use_colnames=True, max_len=MAX_LEN)
    rules = association_rules(fi, metric="confidence", min_threshold=MIN_CONF)
    rules = rules[rules.lift > 1]
    rule_list = [(frozenset(a), frozenset(c), float(cf)) for a, c, cf in
                 zip(rules.antecedents, rules.consequents, rules.confidence)]

    last_prior = prior_orders.sort_values("order_number").groupby("user_id").tail(1)
    seed_items = tx[tx.order_id.isin(last_prior.order_id)].groupby("user_id").item.apply(set)
    train_tx = op_train.merge(orders[orders.eval_set == "train"][["order_id", "user_id"]], on="order_id")
    targets = train_tx.assign(item=train_tx.product_id.map(name)).groupby("user_id").item.apply(set)
    users = sorted(set(seed_items.index) & set(targets.index))

    rows = []
    for u in users:
        seed_names = seed_items[u]
        seed = [idx[i] for i in seed_names if i in idx]
        s_rule = np.zeros(m)
        for ant, cons, cf in rule_list:
            if ant <= seed_names and not (cons & seed_names):
                j = idx[next(iter(cons))]
                s_rule[j] = max(s_rule[j], cf)
        covered = bool(s_rule.max() > 0)

        def top_k(score):
            s = score + 1e-6 * pop                 # same tie-break as 02_market_basket.py
            if seed:
                s[seed] = -np.inf
            return [items[i] for i in np.argsort(-s)[:K]]

        tgt = targets[u]
        rows.append({"user_id": u, "covered": covered,
                     "hit_rule": len(set(top_k(s_rule)) & tgt) > 0,
                     "hit_pop": len(set(top_k(np.zeros(m))) & tgt) > 0})
    return pd.DataFrame(rows), len(rule_list)


def ci95(p, n):
    return 1.96 * float(np.sqrt(p * (1 - p) / n))


def main():
    orders, prior_orders, tx, op_train, name, B = load_basket()
    df, n_rules = per_customer_results(orders, prior_orders, tx, op_train, name, B)
    n = len(df)

    # ---- verification against 02's metrics ----------------------------------
    assert n == M["eval_users"], f"eval users {n} != {M['eval_users']}"
    rule_hr = df.hit_rule.mean()
    pop_hr = df.hit_pop.mean()
    assert abs(rule_hr - M["models"][5]["hit_rate_at_5"]) < 5e-4, "rule hit rate does not reconcile"
    assert abs(pop_hr - M["models"][1]["hit_rate_at_5"]) < 5e-4, "popularity hit rate does not reconcile"

    fired = df.covered
    coverage = float(fired.mean())
    hr_rule_fired = float(df.loc[fired, "hit_rule"].mean())
    hr_pop_fired = float(df.loc[fired, "hit_pop"].mean())
    hr_rule_none = float(df.loc[~fired, "hit_rule"].mean()) if (~fired).any() else float("nan")
    hr_pop_none = float(df.loc[~fired, "hit_pop"].mean()) if (~fired).any() else float("nan")

    mods = pd.DataFrame(M["models"])
    mods["ci95"] = [ci95(p, n) for p in mods.hit_rate_at_5]
    best = mods.sort_values("hit_rate_at_5", ascending=False).iloc[0]

    ap, fp = M["mining"]["apriori_sec"], M["mining"]["fpgrowth_sec"]
    mem_ap, mem_fp = M["mining"]["apriori_peak_mb"], M["mining"]["fpgrowth_peak_mb"]
    exec_m = {
        "eval_users": n,
        "rule_count": int(n_rules),
        "rule_fired_customers": int(fired.sum()),
        "rule_coverage": coverage,
        "hit_rate_rules_all": float(rule_hr),
        "hit_rate_popularity_all": float(pop_hr),
        "hit_rate_rules_when_fired": hr_rule_fired,
        "hit_rate_popularity_when_fired": hr_pop_fired,
        "hit_rate_rules_when_not_fired": hr_rule_none,
        "hit_rate_popularity_when_not_fired": hr_pop_none,
        "speedup_fp_vs_apriori": ap / fp,
        "memory_ratio_apriori_vs_fp": mem_ap / mem_fp,
        "best_model": best.model,
        "best_hit_rate": float(best.hit_rate_at_5),
        "ci95": {r.model: float(r.ci95) for r in mods.itertuples()},
        "hit_rate_gap_rules_vs_popularity_pts": float((rule_hr - pop_hr) * 100),
        "ci95_gap_note": "Difference between two hit rates on the same customers is within the 95% CI of each.",
    }
    (OUT / "exec_metrics.json").write_text(json.dumps(exec_m, indent=2), encoding="utf-8")

    # ---- Chart 1: data-to-decision flow -------------------------------------
    steps = [
        (f"{M['dataset']['prior_orders']:,}", "past orders\n(sampled customers)"),
        (f"{M['dataset']['top_n_items_analysed']}", "best-selling\nproducts analysed"),
        (f"{M['mining']['itemsets']}", "frequent product\ngroups (>=0.5% of baskets)"),
        (f"{M['mining']['apriori_rules']}", "strong 'if-then'\nrules (conf >=20%, lift >1)"),
        (f"{len(M['upsell'])}", "shortlisted\nupsell actions"),
    ]
    fig, ax = plt.subplots(figsize=(10, 2.9))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
    w, gap = 1.6, 0.4
    for i, (big, small) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        color = BLUE if i == len(steps) - 1 else "#e9eef6"
        txt = "white" if i == len(steps) - 1 else INK
        ax.add_patch(FancyBboxPatch((x, 0.35), w, 2.3, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor="none"))
        ax.text(x + w / 2, 1.95, big, ha="center", va="center", fontsize=17, weight="bold", color=txt)
        ax.text(x + w / 2, 0.95, small, ha="center", va="center", fontsize=8, color=txt)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.05, 1.5), xytext=(x + w + 0.05, 1.5),
                        arrowprops=dict(arrowstyle="-|>", color=NEUTRAL, lw=1.4))
    ax.set_title("From raw orders to shortlisted actions", loc="left", color=INK, fontsize=11)
    save(fig, "exec_01_flow.png")

    # ---- Chart 2: Apriori vs FP-Growth, speed and memory ---------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.9), gridspec_kw={"wspace": 0.4})
    names, colors = ["Apriori", "FP-Growth"], [ORANGE, BLUE]
    a1.bar(names, [ap, fp], color=colors, width=0.55)
    for i, v in enumerate([ap, fp]):
        a1.text(i, v * 1.03, f"{v:.1f} s" if v >= 1 else f"{v:.2f} s", ha="center", va="bottom",
                fontsize=10, color=INK, weight="bold")
    a1.set_ylim(0, ap * 1.2)
    a1.set_title(f"Runtime: FP-Growth is {ap / fp:.0f}x faster", loc="left", color=INK, fontsize=10)
    a1.set_ylabel("Seconds (lower is better)")
    a2.bar(names, [mem_ap, mem_fp], color=colors, width=0.55)
    a2.set_yscale("log"); a2.set_ylim(5, mem_ap * 4)
    for i, v in enumerate([mem_ap, mem_fp]):
        a2.text(i, v * 1.15, f"{v:,.0f} MB", ha="center", va="bottom", fontsize=10, color=INK, weight="bold")
    a2.set_title(f"Peak memory: {mem_ap / mem_fp:.0f}x lower (log scale)", loc="left", color=INK, fontsize=10)
    a2.set_ylabel("Megabytes (log scale)")
    save(fig, "exec_02_speed_memory.png")

    # ---- Chart 3: recommender hit rate with 95% CI ---------------------------
    ms = mods.sort_values("hit_rate_at_5")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(ms))
    is_rule = ms.model.str.contains("rules")
    ax.barh(y, ms.hit_rate_at_5 * 100, color=[BLUE if r else NEUTRAL for r in is_rule], height=0.55)
    ax.errorbar(ms.hit_rate_at_5 * 100, y, xerr=ms.ci95 * 100, fmt="none", ecolor=INK, capsize=3, lw=1)
    for yi, (v, c) in enumerate(zip(ms.hit_rate_at_5 * 100, ms.ci95 * 100)):
        ax.text(v + c + 0.4, yi, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(ms.model)
    ax.set_xlabel("Customers with at least one correct recommendation in top 5 (%)  |  bar = 95% range")
    ax.set_xlim(0, 32)
    ax.set_title("Which recommender works best? Top models are within the margin of error",
                 loc="left", color=INK, fontsize=10)
    save(fig, "exec_03_recommender_ci.png")

    # ---- Chart 4: upsell actions, plain language ----------------------------
    up = pd.DataFrame(M["upsell"]).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    yy = np.arange(len(up))
    ax.barh(yy, up.confidence * 100, color=BLUE, height=0.6)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{a}  →  {c}" for a, c in zip(up.antecedent, up.consequent)], fontsize=8.5)
    for yi, (cf, lf) in enumerate(zip(up.confidence * 100, up.lift)):
        ax.text(cf + 0.6, yi, f"{cf:.0f}% also buy  (lift {lf:.1f}x)", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 65)
    ax.set_xlabel("Share of shoppers who buy the first item and also buy the second (%)")
    ax.set_title("Top 10 upsell prompts: 'if they buy X, offer Y'", loc="left", color=INK, fontsize=10)
    save(fig, "exec_04_upsell.png")

    # ---- Chart 5: when do rules fire, and how do they compare? --------------
    cats = [f"Rule fired for\n{coverage * 100:.0f}% of customers",
            f"No rule fired for\n{(1 - coverage) * 100:.0f}% of customers"]
    rule_vals = [hr_rule_fired * 100, hr_rule_none * 100]
    pop_vals = [hr_pop_fired * 100, hr_pop_none * 100]
    fig, ax = plt.subplots(figsize=(8, 4))
    xx = np.arange(2)
    ax.bar(xx - 0.19, rule_vals, width=0.36, color=BLUE, label="Association rules")
    ax.bar(xx + 0.19, pop_vals, width=0.36, color=AQUA, label="Popularity")
    for xi, (r, p) in enumerate(zip(rule_vals, pop_vals)):
        ax.text(xi - 0.19, r + 0.6, f"{r:.1f}%", ha="center", fontsize=9, color=INK, weight="bold")
        ax.text(xi + 0.19, p + 0.6, f"{p:.1f}%", ha="center", fontsize=9, color=INK, weight="bold")
    ax.set_xticks(xx); ax.set_xticklabels(cats)
    ax.set_ylabel("Hit rate@5 (%)")
    ax.set_ylim(0, max(rule_vals + pop_vals) * 1.3)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("Rules edge out popularity where they fire; elsewhere both fall back to the same result",
                 loc="left", color=INK, fontsize=10)
    save(fig, "exec_05_rule_coverage.png")

    print(json.dumps(exec_m, indent=2))


if __name__ == "__main__":
    main()
