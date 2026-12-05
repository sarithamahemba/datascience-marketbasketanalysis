"""
Step 3 - Build the Track 2 project report (Annexure 6 structure) as a .docx.
Business-facing version: explains why Apriori and FP-Growth were chosen, compares
them and the recommenders, and documents how every chart and number was produced
(Annexure C).

Reads:
  outputs/metrics.json          (02_market_basket.py)
  outputs/tables/*.csv          (02_market_basket.py)
  outputs/exec_metrics.json     (04_exec_insights.py)
  outputs/charts/*.png          (02 and 04)
Usage: python 03_build_report.py   (run 02, then 04, then this)
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CH = OUT / "charts"
TB = OUT / "tables"
REPORT = ROOT / "report" / "MBO649_Capstone_Market_Basket_Analysis_Instacart.docx"
REPORT.parent.mkdir(parents=True, exist_ok=True)

M = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
X = json.loads((OUT / "exec_metrics.json").read_text(encoding="utf-8"))
D, MI, CL = M["dataset"], M["mining"], M["clustering"]
models = pd.DataFrame(M["models"]).set_index("model")
scale = pd.DataFrame(M["scale"])
upsell = pd.read_csv(TB / "upsell_recommendations.csv")
bundles = pd.read_csv(TB / "top_multi_item_bundles.csv")
lift_rules = pd.read_csv(TB / "top_lift_rules.csv")
itemsets = pd.read_csv(TB / "frequent_itemsets_top.csv")
clusters = pd.read_csv(TB / "customer_clusters.csv")

pct = lambda x, d=1: f"{x * 100:.{d}f}%"
CI = X["ci95"]
hr = {k: models.loc[k, "hit_rate_at_5"] for k in models.index}
top_up = upsell.iloc[0]
speed = MI["speedup_fp_vs_apriori"]
mem_ratio = X["memory_ratio_apriori_vs_fp"]
scale_last = scale.iloc[-1]
scale_ratio = scale_last.apriori_sec / scale_last.fpgrowth_sec
best = X["best_model"]

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Arial"
st.font.size = Pt(11)
for s in ["Heading 1", "Heading 2", "Heading 3"]:
    doc.styles[s].font.name = "Arial"
    doc.styles[s].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
for sec in doc.sections:
    sec.left_margin = sec.right_margin = Cm(2.5)
    sec.top_margin = sec.bottom_margin = Cm(2.5)

TABLE_CAPTIONS, FIGURE_CAPTIONS = [], []


def para(text, bold=False, italic=False, align=None, size=None, space_after=6):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullets(items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def code_block(lines):
    for ln in lines:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(ln)
        r.font.name = "Consolas"
        r.font.size = Pt(8)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def table(df, caption, col_widths=None):
    TABLE_CAPTIONS.append(caption)
    para(caption, bold=True, size=10, space_after=3)
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(df.columns):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(9)
        shade(cell, "DCE6F1")
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(9)
    if col_widths:
        for row in t.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


FIG_NO = [0]


def figure(path, caption, width=15):
    FIG_NO[0] += 1
    FIGURE_CAPTIONS.append(f"Figure {FIG_NO[0]}: {caption}")
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(f"Figure {FIG_NO[0]}: {caption}", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=9)


def callout(text):
    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    c = t.rows[0].cells[0]
    c.text = ""
    r = c.paragraphs[0].add_run(text)
    r.font.size = Pt(10)
    shade(c, "EEF4FB")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ---------------- Cover (Annexure 6 format) ------------------------------------
para("", space_after=60)
para("MARKET BASKET ANALYSIS OF ONLINE GROCERY ORDERS", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=18)
para("Which products do shoppers buy together, and what should the business do about it?",
     align=WD_ALIGN_PARAGRAPH.CENTER, size=12, space_after=6)
para("Instacart Market Basket Analysis (sampled): Apriori and FP-Growth association rules, with recommender comparison",
     align=WD_ALIGN_PARAGRAPH.CENTER, size=10, space_after=40)
para("PROJECT REPORT SUBMITTED TO", align=WD_ALIGN_PARAGRAPH.CENTER, size=11)
para("MANIPAL ACADEMY OF HIGHER EDUCATION", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=13)
para("in partial fulfilment for the award of the degree of", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
para("MASTER OF BUSINESS ADMINISTRATION", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
para("(Specialization: Data Science)", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)
para("Submitted by:", align=WD_ALIGN_PARAGRAPH.CENTER)
para("[Your Name]", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Reg. No: [__________]", align=WD_ALIGN_PARAGRAPH.CENTER, space_after=30)
para("Course: MBO649 Capstone Project - Track 2: Coursera Capstone (Machine Learning for Marketers)",
     align=WD_ALIGN_PARAGRAPH.CENTER, size=10)
para("DECEMBER 2026", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
page_break()

# ---------------- Contents + lists (filled at the end) ----------------------------
para("TABLE OF CONTENTS", bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=13)
bullets(["Executive summary", "1. Introduction", "2. Problem statement", "3. Methodology",
         "4. Analysis and results", "5. Conclusion and recommendations", "6. References / bibliography",
         "7. Annexures / appendices (A: libraries, B: functions, C: how every chart and number was produced, D: deliverable files)",
         "8. Declaration"])
LIST_ANCHOR = doc.add_paragraph()   # list of tables and figures is inserted here
page_break()

# ---------------- Executive summary ------------------------------------------------------
doc.add_heading("EXECUTIVE SUMMARY", level=1)
para("The question. Which products do shoppers tend to buy together, and where can that knowledge "
     "increase basket size, through bundles, in-cart prompts and shelf placement?", bold=True)
para("The answer in brief:")
bullets([
    f"Use FP-Growth as the production engine. Apriori and FP-Growth found exactly the same "
    f"{MI['itemsets']} product groups and {MI['apriori_rules']} rules, but FP-Growth was {speed:.0f} times faster "
    f"and used about {mem_ratio:.0f} times less memory. Speed and memory decide which one can run on the full catalogue.",
    f"The strongest pull is in fresh produce. Shoppers who buy Organic Fuji Apple buy Banana "
    f"{pct(top_up.confidence, 0)} of the time (lift {top_up.lift:.1f}x). Organic avocado and strawberries "
    f"combine with organic bananas in the most frequent multi-item pattern, which makes a strong bundle candidate.",
    f"No single recommender is clearly best. Item-kNN ({pct(hr['Item-kNN (cosine)'])}), popularity "
    f"({pct(hr['Popularity'])}) and the rules ({pct(hr['Apriori rules'])}) all land within the margin of error "
    f"(about +/-{CI['Popularity'] * 100:.1f} points). The rules fire for {pct(X['rule_coverage'], 0)} of customers, "
    f"and where they fire they are slightly ahead of popularity.",
    "Rules are the explainable layer. Each prompt reads as 'customers who bought X also bought Y', which "
    "merchandising and sales teams can justify and test. Popularity is the safe default when no rule applies.",
    "Customer segments are not yet reliable enough to target on. The four clusters overlap heavily "
    f"(silhouette {CL['silhouette']:.2f}), so use them for exploration only.",
])
para("Table E.1 summarises the decisions we recommend. Confidence reflects the strength of the evidence, not "
     "the size of the prize: the dataset has no prices or margins, so revenue impact still needs a live test.",
     italic=True, size=9)
dec = pd.DataFrame([
    ["Analytics engine for basket analysis", "FP-Growth (keep Apriori as an audit check)",
     f"Same output, {speed:.0f}x faster, {mem_ratio:.0f}x lower memory", "High"],
    ["Bundles and promotions", "Launch a healthy-produce bundle as a controlled test",
     f"Strongest explainable multi-item pattern (lift {bundles.lift.max():.1f}x)", "Medium: needs a test"],
    ["'Customers also bought' on the website", "Popularity as the default; rules for in-cart prompts",
     "Recommenders tie within the margin; rules add lift where they fire", "Medium"],
    ["Shelf and store layout", "Place high-lift pairs near each other (e.g. limes with jalapeno; garlic with ginger or parsley)",
     "Cooking pairs show lift of 4 to 6x", "Medium"],
    ["Customer targeting by segment", "Do not target yet; revisit with richer data",
     f"Silhouette {CL['silhouette']:.2f}: clusters overlap", "High"],
], columns=["Decision", "Recommendation", "Why (evidence)", "Confidence"])
table(dec, "Table E.1 Executive decision summary", col_widths=[3.6, 5.2, 5.2, 2.6])

# ---------------- 1 Introduction ---------------------------------------------------
doc.add_heading("1. INTRODUCTION", level=1)
para("Grocery retailers and online marketplaces need to know which products customers buy together. "
     "This knowledge drives bundling, store and shelf layout, cross-selling and targeted promotion. "
     "Market basket analysis (MBA) answers the question with association rule mining. It looks at past "
     "orders, finds groups of products that are bought together more often than chance would suggest, "
     "and expresses them as simple rules such as 'if a customer buys X, they are likely to buy Y'.")
para("This project applies MBA to the Instacart Online Grocery Basket dataset, a public Kaggle dataset "
     "of anonymised online grocery orders. The full data is about 600 MB. We drew a random sample of "
     f"{D['customers']:,} customers (about {D['sample_size_mb']:.0f} MB), keeping each customer's complete order history. "
     "The project follows the Machine Learning for Marketers course: association rule mining with Apriori and "
     "FP-Growth, customer clustering, and recommender evaluation.")
doc.add_heading("1.1 Background and rationale", level=2)
para("Association rule mining is among the most widely used techniques in retail analytics. Agrawal and "
     "Srikant (1994) introduced Apriori, which builds up product groups one size at a time. Han, Pei and "
     "Yin (2000) proposed FP-Growth, which reaches the same answer without generating and testing large "
     "candidate lists. Both are implemented in mlxtend, the Python library used here (Raschka, 2018).")
doc.add_heading("1.2 Overview of results", level=2)
para(f"Both algorithms returned identical product groups ({MI['itemsets']} at minimum support {pct(MI['min_support'])}) "
     f"and identical {MI['apriori_rules']} rules. FP-Growth mined them {speed:.0f} times faster. On a held-out "
     f"next-order test, the leading recommenders were within the margin of error of one another, so the rules are "
     f"best used for bundles, promotions and in-cart prompts, and popularity as the default. "
     f"The strongest add-on rule is '{top_up.antecedent}' -> '{top_up.consequent}' "
     f"(confidence {pct(top_up.confidence)}, lift {top_up.lift:.2f}).")

# ---------------- 2 Problem Statement ------------------------------------------------
doc.add_heading("2. PROBLEM STATEMENT", level=1)
para("Identify products that shoppers frequently buy together, and use these associations to support "
     "bundling, shelf placement and targeted promotion.", bold=True)
doc.add_heading("2.1 Business questions", level=2)
bullets(["Q1: Which products are bought together, and how strong is each link?",
         "Q2: Which method should we run in production: Apriori or FP-Growth? Do they differ in answer or in cost?",
         "Q3: Which way of choosing 'next products' works best: rules, popularity, or similarity?",
         "Q4: Which rules are strong enough to act on as upsell, cross-sell or bundle offers?"])
doc.add_heading("2.2 Scope", level=2)
para(f"The analysis covers the {D['top_n_items_analysed']} best-selling products in the sample "
     f"(out of {D['products_in_sample']:,} distinct products). Focusing on best sellers keeps the analysis "
     "within time and memory limits and concentrates it on products that matter most commercially. Rules involving "
     "long-tail products are left for a future study.")

# ---------------- 3 Methodology -----------------------------------------------------
doc.add_heading("3. METHODOLOGY", level=1)
doc.add_heading("3.1 Approach in plain English", level=2)
para("The work follows a single pipeline, from raw orders to a shortlist of actions (Figure 1). Each step is a "
     "Python script in the project's code folder, so the full analysis can be reproduced end to end.")
figure(CH / "exec_01_flow.png", "From raw orders to shortlisted actions", width=16)
steps = pd.DataFrame({
    "Step": ["1", "2", "3", "4", "5", "6", "7", "8"],
    "Activity": ["Sample customers and filter tables", "Build a basket-by-product matrix (yes/no per product per order)",
                 "Find product groups bought together (Apriori and FP-Growth) and check they match",
                 "Turn groups into 'if X then Y' rules with confidence and lift > 1",
                 "Scale study: how runtime changes as rarer products are included",
                 "Customer clustering on department mix",
                 "Hold-out test: which recommender predicts the next order best",
                 "Pick upsell and bundle candidates; charts; metrics export"],
    "Key library / function": ["pandas.read_csv, isin", "pandas.merge, crosstab; numpy", "mlxtend.apriori, mlxtend.fpgrowth",
                               "mlxtend.association_rules", "time.perf_counter, mlxtend", "sklearn.KMeans, StandardScaler, silhouette_score",
                               "numpy matrix operations (co-occurrence, lift, cosine)", "pandas groupby, matplotlib, json"]})
table(steps, "Table 3.1 Analysis pipeline, in order", col_widths=[1.2, 7.5, 7.5])

doc.add_heading("3.2 Data and sampling", level=2)
para("The Instacart files (orders, order_products__prior, order_products__train, products, aisles and "
     "departments) were downloaded from Kaggle. Customers were sampled at random with a fixed seed (42). "
     "All tables were then filtered to the sampled customers. Prior orders form the mining base. The train "
     "order (each customer's most recent order) is the hold-out target used to test recommenders.")

doc.add_heading("3.3 Why Apriori and FP-Growth", level=2)
para("Both algorithms answer the same business question: 'which products appear together in enough baskets to be "
     "worth acting on?' They were chosen over more complex machine-learning models for four reasons:")
bullets([
    "Transparency. Every output is a rule a merchandiser can read and challenge, for example 'Organic Fuji Apple "
    "-> Banana, 47% confidence'. Black-box models can rank products but cannot explain why.",
    "No training labels needed. Rules are read directly from purchase history, so they can be refreshed nightly "
    "without a data-labelling effort.",
    "Direct fit to the question. Bundles and promotions are defined around product pairs and triples, which is exactly "
    "the unit that association rules measure.",
    "Industry standard. Apriori and FP-Growth are the textbook methods for basket analysis, so results can be "
    "compared with published retail studies.",
])
table(pd.DataFrame({
    "Model": ["Apriori", "FP-Growth"],
    "What it does, in plain words": [
        "Builds product groups one size at a time. Starts with single products, keeps the frequent ones, then "
        "combines them and checks again. Easy to understand and the reference point for the field.",
        "Compresses all baskets into a compact tree of product paths, then reads off the frequent groups. "
        "Never builds the long lists of candidate groups that Apriori checks."],
    "Why we chose it for this use case": [
        "Gives a transparent, auditable baseline. Every result can be traced back to a simple count, which makes it a "
        "useful check on the faster method.",
        "Same answers as Apriori, but much faster and lighter. This matters when the business moves from 500 products to "
        "the full catalogue, or from a sample to all orders."],
    "Main limitation": [
        "Slows down sharply as rarer products are included, and uses a lot of memory.",
        "Needs enough memory to hold the compressed tree; in this study it was never the bottleneck."],
}), "Table 3.2 The two mining models: what each does and why it was chosen", col_widths=[3, 6.5, 6.5])
para("Association rules are not the only option. Deep-learning or matrix-factorisation recommenders can personalise "
     "more finely, but they need more data, more engineering and a model that cannot easily explain a recommendation to a "
     "buyer. For a first production use case, explainable rules and simple baselines are the right starting point. "
     "Section 4.3 tests whether a more complex approach (item similarity) adds accuracy.")

doc.add_heading("3.4 Other models compared, and why", level=2)
table(pd.DataFrame({
    "Model": ["Random", "Popularity", "Item-pair lift", "Item-kNN (cosine)", "Segment popularity (KMeans)",
              "Apriori rules / FP-Growth rules"],
    "Role in this study": [
        "Floor: a guess with no information. Any useful method must beat it.",
        "The most common default: show what everyone buys most.",
        "Recommend items with the strongest pull to something already in the basket, one pair at a time.",
        "Recommend items bought in the same kinds of baskets, using all product pairs at once.",
        "Popularity within each customer cluster; tests whether segments add value.",
        "Show the strongest 'if X then Y' rule that fires for the customer's basket.",
    ]}), "Table 3.3 Recommenders in the comparison", col_widths=[4.5, 11])

doc.add_heading("3.5 Evaluation in plain English", level=2)
para("For each customer we take their most recent prior order as the basket they start from, then ask each "
     "recommender for five products. We check those five against what the customer actually bought on their next "
     "order (the hold-out). Three numbers summarise accuracy: Precision@5 (share of the five that were bought), "
     "Recall@5 (share of the next order that was recommended) and Hit Rate@5 (share of customers for whom at least "
     f"one recommendation was bought). Evaluation covers {X['eval_users']:,} customers with a next order.")
doc.add_heading("3.6 Justification of choices", level=2)
bullets([
    f"Minimum support {pct(MI['min_support'])} and maximum group size {MI['max_len']} balance coverage against runtime.",
    f"Minimum confidence {pct(MI['min_confidence'], 0)} and lift above 1 keep only rules that beat chance and carry business meaning.",
    "Runtime is the median of three runs; peak memory is measured with tracemalloc on a separate run.",
    "Silhouette score judges cluster separation because the real data has no known segments to compare with.",
    "Confidence intervals use the standard binomial approximation (95%), so differences between models are read against their margin of error.",
])

# ---------------- 4 Analysis and Results ---------------------------------------------
doc.add_heading("4. ANALYSIS AND RESULTS", level=1)
doc.add_heading("4.1 The dataset at a glance", level=2)
ds = pd.DataFrame([
    ["Customers in sample", f"{D['customers']:,}"], ["Orders (all)", f"{D['orders']:,}"],
    ["Prior orders (mining base)", f"{D['prior_orders']:,}"], ["Train orders (hold-out)", f"{D['train_orders']:,}"],
    ["Distinct products in sample", f"{D['products_in_sample']:,}"],
    ["Products analysed (best sellers)", f"{D['top_n_items_analysed']}"],
    ["Mean / median items per basket (analysed set)", f"{D['mean_basket_size']} / {D['median_basket_size']:.0f}"],
    ["Sample file size", f"{D['sample_size_mb']} MB"]], columns=["Measure", "Value"])
table(ds, "Table 4.1 Dataset summary", col_widths=[9, 5])
para("The typical basket is small: about five items, and most shoppers come back for the same staples. That "
     "repeat behaviour is why the next-order test can be informative.")
figure(CH / "02_top_products.png", "Most-bought products: share of baskets containing each item")

doc.add_heading("4.2 Apriori vs FP-Growth: same answer, different cost", level=2)
para("Both algorithms return the same product groups and rules, which confirms that the results are reliable and "
     "that the choice between them is purely about cost. The business question is therefore: 'which one can we afford "
     "to run every night on the full catalogue?'")
mining = pd.DataFrame([
    ["Runtime (median)", f"{MI['apriori_sec']:.1f} s", f"{MI['fpgrowth_sec']:.2f} s", f"FP-Growth {speed:.0f}x faster"],
    ["Peak memory (tracemalloc)", f"{MI['apriori_peak_mb']:,.0f} MB", f"{MI['fpgrowth_peak_mb']:,.0f} MB",
     f"FP-Growth about {mem_ratio:.0f}x lower"],
    ["Product groups found", f"{MI['itemsets']}", f"{MI['itemsets']}", "Identical"],
    ["Rules (confidence >= 20%, lift > 1)", f"{MI['apriori_rules']}", f"{MI['fpgrowth_rules']}", "Identical"],
    ["Runtime at lowest support tested (0.25%)", f"{scale_last.apriori_sec:.0f} s (slow)",
     f"Yes: {scale_last.fpgrowth_sec:.1f} s at 0.25%", f"{scale_ratio:.0f}x gap at 0.25%"],
], columns=["Measure", "Apriori", "FP-Growth", "What it means"])
table(mining, "Table 4.2 Apriori vs FP-Growth scorecard", col_widths=[5, 3.6, 3.6, 4.6])
figure(CH / "exec_02_speed_memory.png", "Runtime and peak memory: Apriori vs FP-Growth")
para("Why the gap exists. Apriori counts every candidate group at each size, so the work grows quickly as the "
     "threshold is lowered. FP-Growth stores the baskets in a compact tree and reads groups off it, so the work "
     "grows much more slowly. The memory figures come from tracemalloc, which measures Python-level allocations; "
     "they show relative magnitude rather than exact server memory.")
table(scale.rename(columns={"min_support": "Min support", "apriori_sec": "Apriori (s)",
                            "fpgrowth_sec": "FP-Growth (s)", "itemsets": "Product groups"}).assign(
      **{"Min support": lambda d: d["Min support"].map(lambda v: pct(v, 2))}),
      "Table 4.3 Scale study: runtime as the support threshold is lowered")
figure(CH / "04_algorithm_scaling.png", "Mining time vs minimum support (log scale on the x-axis)")
para(f"Lowering the threshold from 2% to 0.25% multiplies the number of product groups by about "
     f"{scale_last.itemsets / scale.iloc[0].itemsets:.0f}, because rarer products create new combinations. Apriori's time "
     f"rises to {scale_last.apriori_sec:.0f} s, while FP-Growth stays under {scale_last.fpgrowth_sec:.0f} s. "
     "Recommendation: run FP-Growth in production. Keep Apriori as an occasional audit, since it confirms the "
     "answers and is easier to explain to a non-technical reviewer.")

doc.add_heading("4.3 Which recommender should power 'next product' suggestions?", level=2)
para("Table 4.4 ranks the seven approaches. The top four differ by about one percentage point, which is smaller than "
     f"the margin of error (about +/-{CI['Popularity'] * 100:.1f} points for a group of {X['eval_users']:,} customers). "
     "The honest conclusion is that they perform about the same on this data.")
mc = models.reset_index()[["model", "precision_at_5", "recall_at_5", "hit_rate_at_5"]].copy()
mc["ci"] = mc.model.map(CI)
mc = mc.sort_values("hit_rate_at_5", ascending=False)
role = {"Random": "Floor (no information)", "Popularity": "Show the most-bought items",
        "Item-pair lift": "Strongest single-item pull", "Item-kNN (cosine)": "Items bought in similar baskets",
        "Segment popularity (KMeans)": "Popularity within each cluster",
        "Apriori rules": "Strongest 'if X then Y' rule", "FP-Growth rules": "Same rules, computed faster"}
rec_tbl = pd.DataFrame({
    "Model": mc.model,
    "Plain-English role": mc.model.map(role),
    "Precision@5": mc.precision_at_5.map(lambda v: pct(v, 2)),
    "Hit rate@5": mc.hit_rate_at_5.map(lambda v: pct(v, 1)),
    "Margin (95%)": mc.ci.map(lambda v: f"+/-{v * 100:.1f} pts"),
})
table(rec_tbl, "Table 4.4 Recommender comparison (hold-out next order)", col_widths=[4.2, 4.6, 2.4, 2.4, 2.6])
figure(CH / "exec_03_recommender_ci.png", "Hit rate@5 for each recommender, with 95% margin of error")
para("Rules versus popularity, customer by customer. The rules do not fire for every customer. For "
     f"{pct(1 - X['rule_coverage'], 0)} of customers no rule matches their last basket, and in those cases the rule "
     "model falls back to popularity. Where a rule does fire, it is slightly more accurate than popularity "
     f"({pct(X['hit_rate_rules_when_fired'])} vs {pct(X['hit_rate_popularity_when_fired'])}). The gap is small, but the "
     "rules explain their recommendation, which popularity cannot.")
figure(CH / "exec_05_rule_coverage.png", "Where rules fire, they edge out popularity; elsewhere both fall back to the same result")
para(f"Business reading. Item-kNN is nominally the most accurate ({pct(hr['Item-kNN (cosine)'])}), but it cannot "
     "say why it recommends an item. Popularity is simple and nearly as good. The rules are almost as accurate and are "
     "the only option that produces 'because you bought X' messages. That is why we recommend a hybrid: popularity as "
     "the default, and rules for in-cart prompts and bundles.")

doc.add_heading("4.4 What the rules say: upsell and bundle opportunities", level=2)
para("Each bar in Figure 7 is a single rule: the share of shoppers who buy the first item and also buy the second. "
     "Lift shows how much stronger the link is than chance. A lift of 2 means the pair appears twice as often as it "
     "would if the products were unrelated.")
figure(CH / "exec_04_upsell.png", "Top 10 upsell prompts: 'if they buy X, offer Y'")
up = upsell.copy()
up["confidence"] = up.confidence.map(lambda v: pct(v, 1))
up["support"] = up.support.map(lambda v: pct(v, 2))
up["lift"] = up.lift.round(2)
up.columns = ["If customer buys", "Recommend", "Share of baskets", "Confidence", "Lift"]
table(up, "Table 4.5 Upsell recommendations (single-item rules, lift >= 1.5, confidence >= 30%)",
      col_widths=[4.6, 4.6, 2.2, 2.4, 1.6])
para("Most of the strongest prompts are a fruit or vegetable pairing with bananas or avocado. These are natural "
     "in-cart suggestions and low-risk to test, because they add a product that many shoppers already want.")

doc.add_heading("4.5 Multi-item bundles: the healthy-produce opportunity", level=2)
para("Three-product patterns show that the strongest bundle is not a single pairing. Organic bananas, organic "
     "strawberries and organic avocado appear together in the most frequent multi-item patterns, and any two of them "
     "make a rule that predicts the third.")
bd = bundles.copy()
bd["confidence"] = bd.confidence.map(lambda v: pct(v, 1))
bd["support"] = bd.support.map(lambda v: pct(v, 2))
bd["lift"] = bd.lift.round(2)
bd.columns = ["If customer buys", "Recommend", "Share of baskets", "Confidence", "Lift"]
table(bd, "Table 4.6 Top multi-item bundles (two-item antecedent)", col_widths=[5.6, 4.2, 2, 2.4, 1.6])
its = itemsets.copy()
its["support"] = its.support.map(lambda v: pct(v, 2))
its.columns = ["Product group", "Share of baskets"]
table(its, "Table 4.7 Most frequent two-product groups", col_widths=[11, 3])
para("Honest caveat: a shopper who buys two of the three has about a 29% to 39% chance of buying the third. That is "
     "a meaningful but not overwhelming signal, so the bundle should be launched as a test against a control group "
     "rather than rolled out on the strength of the rules alone.")
figure(CH / "08_lift_heatmap.png", "Pairwise lift among the 12 best-selling products (darker = stronger pull)")

doc.add_heading("4.6 Cooking pairs for shelf and recipe promotions", level=2)
ll = lift_rules.copy()
ll["confidence"] = ll.confidence.map(lambda v: pct(v, 1))
ll["support"] = ll.support.map(lambda v: pct(v, 2))
ll["lift"] = ll.lift.round(2)
ll.columns = ["If customer buys", "Recommend", "Share of baskets", "Confidence", "Lift"]
table(ll, "Table 4.8 Top 10 rules by lift", col_widths=[5.6, 4.2, 2, 2.4, 1.6])
para("The highest-lift rules are cooking pairs: ginger with garlic, parsley with garlic, cilantro and jalapeno with "
     "limes. They are strong, but each is based on a small number of baskets (about 0.5% to 0.7% of baskets), so "
     "treat them as candidates for recipe-kit promotions or adjacent shelving, not as proven rules.")

doc.add_heading("4.7 Customer segments: exploratory only", level=2)
para(f"KMeans (k = {CL['k']}) grouped customers by their department mix. The silhouette score of {CL['silhouette']:.2f} "
     "means the groups overlap heavily. Every group buys the same core departments (produce, dairy and eggs, beverages), "
     "so the segments are not sharply different, and one group holds only about 1% of customers.")
table(clusters.rename(columns={"top_departments": "Top three departments"}), "Table 4.9 Customer clusters",
      col_widths=[2, 3, 10])
figure(CH / "05_cluster_profile.png", "Cluster profile: share of items by department (%)")
para("Recommendation: do not build targeting campaigns on these segments yet. Revisit with richer data, such as "
     "price, margin or loyalty attributes.")

# ---------------- 5 Conclusion ----------------------------------------------------
doc.add_heading("5. CONCLUSION AND RECOMMENDATIONS", level=1)
para("This project applied market basket analysis to a sample of the Instacart grocery data. Apriori and FP-Growth "
     "produced identical product groups and rules, so the decision between them is about cost, and FP-Growth is the "
     "clear choice for production. The rules reveal strong, explainable links in fresh produce and cooking "
     "ingredients that support bundles, in-cart prompts and shelf placement. The recommender test shows that the rules "
     "are as accurate as popularity, while being the only option that can explain a suggestion to a shopper. "
     "The practical design is therefore a hybrid: popularity as the default recommendation, rules for explainable prompts "
     "and bundles.")
doc.add_heading("5.1 Recommendations for leadership", level=2)
bullets([
    "Adopt FP-Growth as the basket-analysis engine. Keep Apriori as an audit check.",
    "Launch a healthy-produce bundle (organic bananas, strawberries and avocado) as a controlled test against a comparison group, and measure basket value.",
    "Add the top upsell prompts (Table 4.5) to the cart, starting with the highest-confidence pairs.",
    "Use popularity as the default 'next product' engine, and let rules drive the explained prompts and bundles.",
    "Test cooking-pair placements (ginger, garlic, parsley, cilantro, limes, jalapeno) before committing to layout changes.",
    "Repeat the study with price and margin data, so that upsell is prioritised by profit, not only by association.",
    "Do not use the current customer clusters for targeting until richer attributes make them distinct.",
])
doc.add_heading("5.2 Limitations", level=2)
bullets([
    "The sample is 2,000 customers and the top 500 products. Results for the full catalogue may differ.",
    "The hold-out uses one next order per customer, so accuracy differences of about one point are not reliable.",
    "There are no prices, margins or promotions in the data, so revenue impact cannot be estimated here.",
    "Memory figures are indicative (tracemalloc measures Python allocations, not server memory).",
])

# ---------------- 6 References ------------------------------------------------------
doc.add_heading("6. REFERENCES / BIBLIOGRAPHY", level=1)
refs = [
    "Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. Proceedings of the 20th VLDB Conference, 487-499.",
    "Han, J., Pei, J., & Yin, Y. (2000). Mining frequent patterns without candidate generation. Proceedings of the ACM SIGMOD International Conference on Management of Data, 1-12.",
    "Raschka, S. (2018). MLxtend: Providing machine learning and data science utilities and extensions to Python's scientific computing stack. Journal of Open Source Software, 3(24), 638.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825-2830.",
    "Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. Proceedings of WWW10, 285-295.",
    "Instacart. (2017). Instacart Market Basket Analysis [Dataset]. Kaggle. https://www.kaggle.com/competitions/instacart-market-basket-analysis/data",
    "Coursera. Machine Learning for Marketers (University of Colorado System). https://www.coursera.org/learn/machine-learning-marketing",
]
for r in refs:
    doc.add_paragraph(r, style="List Number")

# ---------------- 7 Annexures ----------------------------------------------------
doc.add_heading("7. ANNEXURES / APPENDICES", level=1)
doc.add_heading("Annexure A: Python libraries used", level=2)
table(pd.DataFrame({"Library": ["pandas", "numpy", "mlxtend", "scikit-learn", "matplotlib", "python-docx", "pypdf (guidelines reading only)",
                                "tracemalloc / time / json (standard library)"],
                    "Used for": ["Loading, joining and grouping tables; crosstab basket matrix",
                                 "Co-occurrence, lift and cosine matrices; random sampling",
                                 "apriori, fpgrowth, association_rules",
                                 "KMeans, StandardScaler, silhouette_score",
                                 "All charts", "Building this Word report",
                                 "Reading the course guidelines during the build (not part of the analysis)",
                                 "Runtime, memory profiling, metrics export"]}),
      "Table A.1 Libraries", col_widths=[4.5, 11])
doc.add_heading("Annexure B: Key functions, in order", level=2)
bullets([
    "01_build_sample.py - sample_real(): reads orders.csv, samples customers (numpy default_rng), filters order_products__prior and __train with isin().",
    "02_market_basket.py - pd.merge() joins prior orders to line items; crosstab() builds the basket-by-product yes/no matrix.",
    "apriori(B, min_support, use_colnames, max_len) and fpgrowth(...) mine product groups; set equality asserts identical output.",
    "association_rules(itemsets, metric='confidence', min_threshold) produces antecedent, consequent, support, confidence and lift.",
    "timed_mine(): median of repeated runs plus a tracemalloc peak-memory run.",
    "Co-occurrence matrix C = X'X; lift = C*n / (count_i * count_j); cosine = C / sqrt(count_i * count_j).",
    "KMeans(n_clusters=4).fit() on standardised department shares; silhouette_score() for cluster quality.",
    "Recommender loop: score each seed basket, mask seed items, take top 5, compare with the hold-out target.",
    "04_exec_insights.py - per_customer_results(): re-derives each customer's hit and rule coverage; asserts it reconciles with metrics.json.",
    "03_build_report.py - reads metrics.json, exec_metrics.json and tables, then writes this document.",
])

doc.add_heading("Annexure C: How every chart and number was produced", level=2)
para("This annexure documents the calculation behind each figure and table, so that any number can be traced to a "
     "line of code and rerun. The key formulas are reproduced below in the order they are used.")
prov = pd.DataFrame([
    ["Table E.1, 4.2, 4.4", "03_build_report.py; 02 metrics.json; 04 exec_metrics.json", "Values read directly from the JSON files; no manual typing"],
    ["Figure 1 (flow)", "04_exec_insights.py, chart 1", "Counts copied from dataset and mining metrics"],
    ["Figure 2, Table 4.1", "02 EDA charts; dataset block of metrics.json", "Item penetration = mean of the basket-by-product matrix B"],
    ["Figure 3, Table 4.2", "02 timed_mine(); 04 chart 2", "Median of 3 timed runs; peak memory by tracemalloc on a separate run"],
    ["Figure 4, Table 4.3", "02 scale-study loop", "Apriori and FP-Growth timed at four minimum-support values"],
    ["Figure 5, Table 4.4", "02 evaluation loop; 04 ci95", "Hit rate per model; margin = 1.96 x sqrt(p(1-p)/n), n = 1,061"],
    ["Figure 6", "04 per_customer_results()", "Customers split by whether any rule fired on their last basket"],
    ["Figure 7, Table 4.5", "02 section 7; 04 chart 4", "Single-item rules, lift >= 1.5 and confidence >= 30%, top 10 by confidence"],
    ["Figure 8, Table 4.8", "02 lift matrix", "lift = C x n / (count_i x count_j) for the 12 best sellers"],
    ["Table 4.6, 4.7", "02 section 7", "Two-item antecedent rules; frequent 2-product groups from the Apriori output"],
    ["Figure 9, Table 4.9", "02 KMeans section", "Standardised department shares; KMeans k = 4, n_init = 10, random_state = 42"],
    ["Figures 10 to 13 (Annex)", "02 EDA, rules scatter, model comparison", "Same inputs as the body figures; shown for completeness"],
], columns=["Output", "Script and function", "How it is derived"])
table(prov, "Table C.1 Provenance of every chart and table", col_widths=[3.6, 5.6, 6.8])
para("Key formulas and code, as used in the scripts:", bold=True)
code_block([
    "# 02_market_basket.py: co-occurrence and lift",
    "C    = X.T @ X                                  # baskets containing both items",
    "lift = (C * n_baskets) / np.outer(cnt, cnt)     # P(i and j) / (P(i) x P(j))",
    "cos  = C / np.sqrt(np.outer(cnt, cnt))          # cosine similarity",
    "",
    "# 02_market_basket.py: rule scoring for a customer's last basket",
    "if ant <= seed_names and not (cons & seed_names):",
    "    s[j] = max(s[j], cf)                        # strongest fired rule wins",
    "",
    "# 02_market_basket.py: hold-out metrics per customer",
    "h = len(set(top_k) & target)                    # hits in top 5",
    "hit_rate = mean(h > 0); precision = mean(h / 5); recall = mean(h / len(target))",
    "",
    "# 04_exec_insights.py: 95% margin of error for a hit rate p over n customers",
    "ci95 = 1.96 * sqrt(p * (1 - p) / n)",
    "",
    "# 04_exec_insights.py: reconciliation with 02 (script stops if they differ)",
    "assert abs(rule_hr - metrics['models'][5]['hit_rate_at_5']) < 5e-4",
])

doc.add_heading("Annexure D: Additional charts", level=2)
figure(CH / "01_basket_size.png", "Basket size distribution (prior orders)")
figure(CH / "03_department_mix.png", "Department mix of purchased items")
figure(CH / "07_rules_scatter.png", "All rules: support vs confidence (bubble size = lift)")
doc.add_heading("Annexure E: Deliverable files", level=2)
bullets([
    "Sample dataset: data/sample/ (orders, order_products__prior, order_products__train, products, aisles, departments).",
    "Python code: code/01_build_sample.py, code/02_market_basket.py, code/04_exec_insights.py, code/03_build_report.py.",
    "Output tables (CSV): outputs/tables/. Charts (PNG): outputs/charts/. Metrics: outputs/metrics.json and outputs/exec_metrics.json.",
])

# ---------------- 8 Declaration ------------------------------------------------------
doc.add_heading("8. DECLARATION", level=1)
para("I hereby declare that all activities related to the Capstone Project, including the completion of the "
     "Coursera courses and the execution of the project work, have been carried out by me to the best of my knowledge.")
para("I declare that generative AI tools were used for: [code scaffolding and report drafting - to be confirmed by the student]. "
     "I take full responsibility for the accuracy and integrity of this report.")
para("")
para("_________________________________", align=WD_ALIGN_PARAGRAPH.RIGHT, space_after=0)
para("Student's Signature*", align=WD_ALIGN_PARAGRAPH.RIGHT)
para("*Report without student signature will not be considered for evaluation.", italic=True, size=9)

# ---------------- Fill the list of tables and figures ------------------------------------
def insert_before_anchor(text, bold=False, size=None, space_after=2):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = bold
    if size:
        r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space_after)
    LIST_ANCHOR._p.addprevious(p._p)


insert_before_anchor("LIST OF TABLES", bold=True, size=12, space_after=6)
for c in TABLE_CAPTIONS:
    insert_before_anchor(c)
insert_before_anchor("")
insert_before_anchor("LIST OF FIGURES", bold=True, size=12, space_after=6)
for c in FIGURE_CAPTIONS:
    insert_before_anchor(c)
insert_before_anchor("")
insert_before_anchor("LIST OF SYMBOLS AND ABBREVIATIONS", bold=True, size=12, space_after=6)
for s, e in [("support(X)", "Share of baskets containing X"),
             ("confidence(X->Y)", "P(Y|X) = support(X,Y) / support(X)"),
             ("lift(X->Y)", "confidence / support(Y); above 1 means a positive association"),
             ("Precision@K / Recall@K", "Share of top-K recommendations that were bought / share of the next order recommended"),
             ("Hit Rate@K", "Share of customers with at least one correct recommendation in the top K"),
             ("FP-Growth", "Frequent-pattern growth (mining algorithm)"),
             ("MBA", "Market basket analysis"),
             ("KNN / KMeans", "k-nearest neighbours (item similarity) / k-means clustering"),
             ("CI", "Confidence interval (here, 95% margin of error)")]:
    insert_before_anchor(f"{s}: {e}")
insert_before_anchor("")
page_break_p = doc.add_paragraph()
page_break_p.add_run().add_break(WD_BREAK.PAGE)
LIST_ANCHOR._p.addprevious(page_break_p._p)

doc.save(REPORT)
print(f"Saved: {REPORT}")
print(f"Tables: {len(TABLE_CAPTIONS)}  Figures: {len(FIGURE_CAPTIONS)}")
