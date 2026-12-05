"""
Step 2 - Market basket analysis on the sample.

  1. Load the sample tables and build a basket x product boolean matrix.
  2. Mine frequent itemsets with Apriori and FP-Growth (mlxtend); verify they match.
  3. Generate association rules (confidence, lift) from the itemsets.
  4. Scale study: runtime / itemset count vs minimum support for both algorithms.
  5. Compare recommenders on a hold-out order per customer:
       Popularity, Item-pair lift, Item-kNN cosine, Apriori rules,
       FP-Growth rules, Segment (KMeans) popularity, Random.
  6. Customer clustering (KMeans on department profiles, silhouette, ARI if truth known).
  7. Upsell / bundle recommendations from high-confidence rules.
  8. Charts + tables + metrics.json (consumed by 03_build_report.py).

Usage: python 02_market_basket.py
"""
import json
import time
import tracemalloc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data" / "sample"
OUT = ROOT / "outputs"
CH = OUT / "charts"
TB = OUT / "tables"
for d in (CH, TB):
    d.mkdir(parents=True, exist_ok=True)

MIN_SUP = 0.005     # minimum support for the main run
MAX_LEN = 3         # maximum itemset length
MIN_CONF = 0.20     # minimum confidence for rules
K = 5               # top-K recommendations
PAIR_MIN_COUNT = 20 # minimum co-occurrence count for pair-lift model
TOP_N_ITEMS = 500   # analyse the 500 most-purchased products (memory/time limit)
N_CLUSTERS = 4
SEED = 42

# Reference palette (dataviz skill, validated): blue, orange, aqua
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CH / name, dpi=160)
    plt.close(fig)


def timed_mine(fn, B, ms, repeats=3):
    times, res = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        res = fn(B, min_support=ms, use_colnames=True, max_len=MAX_LEN)
        times.append(time.perf_counter() - t)
    tracemalloc.start()
    fn(B, min_support=ms, use_colnames=True, max_len=MAX_LEN)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, float(np.median(times)), peak / 1e6


def main():
    # ---------------- 1. load --------------------------------------------------
    orders = pd.read_csv(S / "orders.csv")
    products = pd.read_csv(S / "products.csv")
    depts = pd.read_csv(S / "departments.csv")
    op_prior = pd.read_csv(S / "order_products__prior.csv", usecols=["order_id", "product_id"])
    op_train = pd.read_csv(S / "order_products__train.csv", usecols=["order_id", "product_id"])

    name = products.set_index("product_id")["product_name"]
    item_dept = products.merge(depts, on="department_id").set_index("product_name")["department"]

    prior_orders = orders[orders.eval_set == "prior"]
    tx = op_prior.merge(prior_orders[["order_id", "user_id", "order_number"]], on="order_id")
    tx["item"] = tx.product_id.map(name)

    # Keep the TOP_N_ITEMS most-purchased products (dense apriori/fp-growth limit)
    n_products_total = int(tx.item.nunique())
    top_items_set = tx.item.value_counts().head(TOP_N_ITEMS).index
    tx = tx[tx.item.isin(top_items_set)].copy()

    B = pd.crosstab(tx.order_id, tx.item) > 0          # baskets x items (bool)
    items = list(B.columns)
    idx = {it: i for i, it in enumerate(items)}
    X = B.values.astype(np.int32)
    n_baskets, m = X.shape

    basket_sizes = tx.groupby("order_id").size()
    sample_mb = sum(p.stat().st_size for p in S.glob("*.csv")) / 1e6
    dataset = {
        "customers": int(orders.user_id.nunique()),
        "orders": int(len(orders)),
        "prior_orders": int(len(prior_orders)),
        "train_orders": int((orders.eval_set == "train").sum()),
        "prior_line_items": int(len(op_prior)),
        "train_line_items": int(len(op_train)),
        "products": int(len(items)),
        "departments": int(depts.shape[0]),
        "mean_basket_size": round(float(basket_sizes.mean()), 2),
        "median_basket_size": float(basket_sizes.median()),
        "max_basket_size": int(basket_sizes.max()),
        "sample_size_mb": round(sample_mb, 2),
        "source": "Instacart Market Basket Analysis (Kaggle), customer sample",
        "products_in_sample": n_products_total,
        "top_n_items_analysed": TOP_N_ITEMS,
    }

    # EDA charts
    fig, ax = plt.subplots(figsize=(7, 3.6))
    vc = basket_sizes.value_counts().sort_index()
    ax.bar(vc.index, vc.values, color=BLUE, width=0.8)
    ax.set_xlabel("Items per basket"); ax.set_ylabel("Number of baskets")
    ax.set_title("Basket size distribution (prior orders)", loc="left", color=INK)
    save(fig, "01_basket_size.png")

    item_support = B.mean().sort_values(ascending=False)
    top = item_support.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(top.index, top.values * 100, color=BLUE)
    for y, v in enumerate(top.values * 100):
        ax.text(v + 0.2, y, f"{v:.1f}%", va="center", color=INK2, fontsize=8)
    ax.set_xlabel("Share of baskets containing item (%)")
    ax.set_title("Top 15 products by basket penetration", loc="left", color=INK)
    save(fig, "02_top_products.png")

    dept_share = tx.assign(dept=tx.item.map(item_dept)).dept.value_counts(normalize=True).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(dept_share.index, dept_share.values * 100, color=BLUE)
    ax.set_xlabel("Share of all line items (%)")
    ax.set_title("Department mix of purchased items", loc="left", color=INK)
    save(fig, "03_department_mix.png")

    # ---------------- 2. mining: Apriori vs FP-Growth --------------------------
    fi_ap, t_ap, mem_ap = timed_mine(apriori, B, MIN_SUP)
    fi_fp, t_fp, mem_fp = timed_mine(fpgrowth, B, MIN_SUP)
    set_ap = {frozenset(s) for s in fi_ap.itemsets}
    set_fp = {frozenset(s) for s in fi_fp.itemsets}
    identical = set_ap == set_fp
    assert identical, "Apriori and FP-Growth returned different itemsets"

    # ---------------- 3. rules --------------------------------------------------
    t = time.perf_counter()
    rules = association_rules(fi_ap, metric="confidence", min_threshold=MIN_CONF)
    rules = rules[rules.lift > 1].copy()
    t_rules_ap = time.perf_counter() - t
    t = time.perf_counter()
    rules_fp = association_rules(fi_fp, metric="confidence", min_threshold=MIN_CONF)
    rules_fp = rules_fp[rules_fp.lift > 1].copy()
    t_rules_fp = time.perf_counter() - t

    def to_list(df):
        return [(frozenset(a), frozenset(c), float(cf)) for a, c, cf in
                zip(df.antecedents, df.consequents, df.confidence)]

    rule_list_ap = to_list(rules)
    rule_list_fp = to_list(rules_fp)

    rules["antecedent"] = rules.antecedents.apply(lambda s: ", ".join(sorted(s)))
    rules["consequent"] = rules.consequents.apply(lambda s: ", ".join(sorted(s)))
    rules["n_antecedents"] = rules.antecedents.apply(len)
    rules_out = rules[["antecedent", "consequent", "n_antecedents", "support", "confidence", "lift"]]
    rules_out.sort_values("confidence", ascending=False).to_csv(TB / "all_rules_apriori.csv", index=False)

    # ---------------- 4. scale study ---------------------------------------------
    scale = []
    for ms in [0.02, 0.01, 0.005, 0.0025]:
        _, ta, _ = timed_mine(apriori, B, ms, repeats=2)
        fa, _, _ = timed_mine(apriori, B, ms, repeats=1)
        _, tf, _ = timed_mine(fpgrowth, B, ms, repeats=2)
        scale.append({"min_support": ms, "apriori_sec": round(ta, 4), "fpgrowth_sec": round(tf, 4),
                      "itemsets": int(len(fa))})
    scale_df = pd.DataFrame(scale)
    scale_df.to_csv(TB / "scale_study.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(scale_df.min_support, scale_df.apriori_sec, marker="o", color=ORANGE, label="Apriori")
    ax.plot(scale_df.min_support, scale_df.fpgrowth_sec, marker="o", color=BLUE, label="FP-Growth")
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xlabel("Minimum support (log scale, decreasing to the right)")
    ax.set_ylabel("Mining time (seconds)")
    ax.legend(frameon=False)
    ax.set_title("Mining time vs minimum support", loc="left", color=INK)
    save(fig, "04_algorithm_scaling.png")

    # ---------------- 5. clustering ---------------------------------------------
    user_dept = (tx.assign(dept=tx.item.map(item_dept))
                 .groupby(["user_id", "dept"]).size().unstack(fill_value=0))
    user_dept = user_dept.div(user_dept.sum(axis=1), axis=0)
    scaler = StandardScaler()
    Z = scaler.fit_transform(user_dept.values)
    km = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=10).fit(Z)
    labels = pd.Series(km.labels_, index=user_dept.index, name="cluster")
    sil = float(silhouette_score(Z, km.labels_, sample_size=min(3000, len(Z)), random_state=SEED))
    ari = None
    truth_path = ROOT / "data" / "synthetic_ground_truth.csv"
    if truth_path.exists():
        truth = pd.read_csv(truth_path).set_index("user_id")["segment"]
        common = labels.index.intersection(truth.index)
        ari = float(adjusted_rand_score(truth.loc[common], labels.loc[common]))

    profile = user_dept.groupby(labels).mean()
    cluster_sizes = labels.value_counts().sort_index()
    cluster_table = pd.DataFrame({"cluster": cluster_sizes.index, "customers": cluster_sizes.values})
    cluster_table["top_departments"] = [
        ", ".join(profile.loc[c].sort_values(ascending=False).head(3).index) for c in cluster_table.cluster]
    cluster_table.to_csv(TB / "customer_clusters.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(profile.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(profile.shape[1])); ax.set_xticklabels(profile.columns, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(profile.shape[0])); ax.set_yticklabels([f"Cluster {c}" for c in profile.index])
    for r in range(profile.shape[0]):
        for c in range(profile.shape[1]):
            v = profile.values[r, c] * 100
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if profile.values[r, c] > 0.25 else INK)
    ax.set_title("Cluster profile: share of items by department (%)", loc="left", color=INK)
    ax.spines[:].set_visible(False)
    save(fig, "05_cluster_profile.png")

    # ---------------- 6. recommenders -------------------------------------------
    cnt = X.sum(axis=0).astype(float)
    C = X.T @ X                                       # co-occurrence counts
    lift = (C * n_baskets) / np.outer(cnt, cnt)       # lift = P(ij)/(P(i)P(j))
    np.fill_diagonal(lift, 0)
    lift_masked = np.where(C >= PAIR_MIN_COUNT, lift, 0)
    cos = C / np.sqrt(np.outer(cnt, cnt)); np.fill_diagonal(cos, 0)
    pop = cnt / cnt.max()
    rng = np.random.default_rng(SEED)

    def rule_scores(rule_list):
        def f(seed_idx):
            s = np.zeros(m)
            seed_set = set(seed_idx)
            seed_names = {items[i] for i in seed_idx}
            for ant, cons, cf in rule_list:
                if ant <= seed_names and not (cons & seed_names):
                    j = idx[next(iter(cons))]
                    s[j] = max(s[j], cf)
            return s
        return f

    # per-customer cluster popularity (fraction of cluster customers who bought item)
    ui = pd.crosstab(tx.user_id, tx.item) > 0
    cluster_pop = {c: ui.loc[labels[labels == c].index].mean().reindex(items).fillna(0).values
                   for c in range(N_CLUSTERS)}

    rule_fn_ap = rule_scores(rule_list_ap)
    rule_fn_fp = rule_scores(rule_list_fp)

    models = {
        "Random": lambda seed, uid: rng.random(m),
        "Popularity": lambda seed, uid: np.zeros(m),
        "Item-pair lift": lambda seed, uid: (np.max(lift_masked[seed], axis=0) if seed else np.zeros(m)),
        "Item-kNN (cosine)": lambda seed, uid: (np.sum(cos[seed], axis=0) if seed else np.zeros(m)),
        "Segment popularity (KMeans)": lambda seed, uid: cluster_pop[int(labels[uid])],
        "Apriori rules": lambda seed, uid: rule_fn_ap(seed),
        "FP-Growth rules": lambda seed, uid: rule_fn_fp(seed),
    }

    # hold-out: seed = last prior basket, target = next (train) basket
    last_prior = prior_orders.sort_values("order_number").groupby("user_id").tail(1)
    seed_items = tx[tx.order_id.isin(last_prior.order_id)].groupby("user_id").item.apply(set)
    train_tx = op_train.merge(orders[orders.eval_set == "train"][["order_id", "user_id"]], on="order_id")
    targets = train_tx.assign(item=train_tx.product_id.map(name)).groupby("user_id").item.apply(set)
    users = sorted(set(seed_items.index) & set(targets.index) & set(labels.index))

    eval_rows = []
    for mname, fn in models.items():
        hits_k = []
        rec_t = time.perf_counter()
        for u in users:
            seed = [idx[i] for i in seed_items[u] if i in idx]
            s = np.array(fn(seed, u), dtype=float)
            s = s + 1e-6 * pop                       # popularity tie-break / fallback
            if seed:
                s[seed] = -np.inf
            top_k = [items[i] for i in np.argsort(-s)[:K]]
            tgt = targets[u]
            hits_k.append((len(set(top_k) & tgt), len(tgt)))
        el = time.perf_counter() - rec_t
        h = np.array([x[0] for x in hits_k], float)
        r_t = np.array([x[1] for x in hits_k], float)
        eval_rows.append({"model": mname,
                          "precision_at_5": round(float(np.mean(h / K)), 4),
                          "recall_at_5": round(float(np.mean(h / r_t)), 4),
                          "hit_rate_at_5": round(float(np.mean(h > 0)), 4),
                          "inference_sec_total": round(el, 3)})
    eval_df = pd.DataFrame(eval_rows)
    eval_df["mining_sec_apriori"] = np.nan
    eval_df.loc[eval_df.model == "Apriori rules", "mining_sec_apriori"] = round(t_ap, 4)
    eval_df.loc[eval_df.model == "FP-Growth rules", "mining_sec_apriori"] = round(t_fp, 4)
    eval_df.to_csv(TB / "model_comparison.csv", index=False)

    # model comparison chart
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ed = eval_df.sort_values("hit_rate_at_5")
    y = np.arange(len(ed))
    ax.barh(y + 0.25, ed.hit_rate_at_5 * 100, height=0.25, color=BLUE, label="Hit rate@5")
    ax.barh(y, ed.recall_at_5 * 100, height=0.25, color=ORANGE, label="Recall@5")
    ax.barh(y - 0.25, ed.precision_at_5 * 100, height=0.25, color=AQUA, label="Precision@5")
    ax.set_yticks(y); ax.set_yticklabels(ed.model)
    ax.set_xlabel("Metric value (%)")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("Recommender comparison on held-out next basket", loc="left", color=INK)
    save(fig, "06_model_comparison.png")

    # algorithm rules scatter
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(rules.support * 100, rules.confidence * 100, s=rules.lift * 12, color=BLUE, alpha=0.45,
               edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Support (%)"); ax.set_ylabel("Confidence (%)")
    ax.set_title("Association rules: support vs confidence (bubble = lift)", loc="left", color=INK)
    save(fig, "07_rules_scatter.png")

    # lift heatmap for top items
    top_items = list(item_support.head(12).index)
    sub = pd.DataFrame([[lift[idx[a], idx[b]] if a != b else np.nan for b in top_items] for a in top_items],
                       index=top_items, columns=top_items)
    fig, ax = plt.subplots(figsize=(8, 6.4))
    im = ax.imshow(sub.values, cmap="Blues", vmin=0.5, vmax=np.nanmax(sub.values))
    ax.set_xticks(range(12)); ax.set_xticklabels(top_items, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(12)); ax.set_yticklabels(top_items, fontsize=7)
    for r in range(12):
        for c in range(12):
            v = sub.values[r, c]
            if not np.isnan(v):
                ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if v > np.nanmax(sub.values) * 0.6 else INK)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Lift")
    ax.set_title("Pairwise lift among 12 best-selling products", loc="left", color=INK)
    ax.spines[:].set_visible(False)
    save(fig, "08_lift_heatmap.png")

    # ---------------- 7. upsell & bundles ------------------------------------------
    single = rules[(rules.n_antecedents == 1) & (rules.lift >= 1.5) & (rules.confidence >= 0.3)]
    upsell = single.sort_values(["confidence", "lift"], ascending=False).head(10)
    multi = rules[(rules.n_antecedents >= 2)].sort_values("confidence", ascending=False).head(10)
    by_lift = rules.sort_values("lift", ascending=False).head(10)
    cols = ["antecedent", "consequent", "support", "confidence", "lift"]
    upsell[cols].to_csv(TB / "upsell_recommendations.csv", index=False)
    multi[cols].to_csv(TB / "top_multi_item_bundles.csv", index=False)
    by_lift[cols].to_csv(TB / "top_lift_rules.csv", index=False)

    freq2 = fi_ap[fi_ap.itemsets.apply(len) >= 2].sort_values("support", ascending=False).head(10).copy()
    freq2["itemset"] = freq2.itemsets.apply(lambda s: ", ".join(sorted(s)))
    freq2[["itemset", "support"]].to_csv(TB / "frequent_itemsets_top.csv", index=False)

    # ---------------- 8. metrics --------------------------------------------------
    rule_counts = {"apriori_rules": int(len(rules)), "fpgrowth_rules": int(len(rules_fp))}
    mining = {
        "min_support": MIN_SUP, "max_len": MAX_LEN, "min_confidence": MIN_CONF,
        "apriori_sec": round(t_ap, 4), "fpgrowth_sec": round(t_fp, 4),
        "apriori_peak_mb": round(mem_ap, 2), "fpgrowth_peak_mb": round(mem_fp, 2),
        "itemsets": int(len(fi_ap)), "identical_itemsets": bool(identical),
        "rules_time_sec": round(t_rules_ap, 4), "rules_time_fp_sec": round(t_rules_fp, 4),
        **rule_counts,
        "speedup_fp_vs_apriori": round(t_ap / t_fp, 2) if t_fp > 0 else None,
    }
    rec_top = lambda df: [dict(r) for r in df.round(4).to_dict("records")]
    metrics = {
        "run_date": time.strftime("%Y-%m-%d"),
        "dataset": dataset,
        "mining": mining,
        "scale": scale,
        "models": rec_top(eval_df),
        "eval_users": len(users),
        "clustering": {"k": N_CLUSTERS, "silhouette": round(sil, 4),
                       "ari_vs_known_segments": None if ari is None else round(ari, 4),
                       "table": rec_top(cluster_table)},
        "upsell": rec_top(upsell[cols]),
        "multi_bundles": rec_top(multi[cols]),
        "top_lift": rec_top(by_lift[cols]),
        "frequent_itemsets": [{"itemset": a, "support": round(float(b), 4)}
                              for a, b in zip(freq2.itemset, freq2.support)],
        "top_items": [{"item": k, "support": round(float(v), 4)} for k, v in item_support.head(15).items()],
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"dataset": dataset, "mining": mining, "models": metrics["models"],
                      "silhouette": sil, "ari": ari}, indent=2, default=str))


if __name__ == "__main__":
    main()
