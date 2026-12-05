"""
Step 1 - Build the ~10 MB sample used for the market basket analysis.

Two modes:
  * REAL  : if the Kaggle/Instacart CSV files are in data/raw/, a random sample of
            customers is drawn and every table is filtered to those customers.
  * SYNTH : if data/raw/ is empty, a synthetic dataset with the SAME schema as the
            Instacart Market Basket Analysis data is generated (planted bundles and
            customer segments) so the whole pipeline can be run end-to-end.

Output: data/sample/*.csv  (orders, order_products__prior/train, products,
        aisles, departments)

Usage:  python 01_build_sample.py [--users 2500] [--seed 42]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(r"C:\Users\sguntakal\OneDrive - Nextgen Healthcare, LLC\MANIPAL MBA\Semester 4\Capstone Project\mbacapstone")
SAMPLE = ROOT / "data" / "sample"

# --------------------------------------------------------------------------
# Synthetic catalogue (same table layout as Instacart: product -> aisle -> department)
# --------------------------------------------------------------------------
CATALOG = {
    "produce": {
        "fresh fruits": ["Banana", "Bag of Organic Bananas", "Organic Strawberries", "Organic Blueberries",
                         "Large Lemon", "Limes", "Organic Hass Avocado"],
        "fresh vegetables": ["Organic Baby Spinach", "Broccoli", "Carrots", "Yellow Onions", "Garlic"],
    },
    "dairy eggs": {
        "milk": ["Whole Milk", "2% Reduced Fat Milk", "Organic Whole Milk", "Half & Half"],
        "yogurt": ["Greek Yogurt", "Plain Yogurt"],
        "cheese": ["Shredded Cheddar", "Parmesan Cheese", "Cream Cheese"],
        "eggs & butter": ["Large Eggs", "Unsalted Butter"],
    },
    "bakery": {
        "bread": ["Whole Wheat Bread", "Sourdough Bread", "Bagels"],
        "tortillas": ["Corn Tortillas", "Flour Tortillas"],
    },
    "pantry": {
        "cereal": ["Honey Nut Cheerios", "Oatmeal", "Granola"],
        "spreads": ["Peanut Butter", "Strawberry Jam", "Maple Syrup"],
        "pasta & sauce": ["Spaghetti", "Penne Pasta", "Marinara Sauce"],
        "oils & baking": ["Olive Oil", "All-Purpose Flour", "Sugar", "Brown Sugar", "Vanilla Extract"],
        "grains": ["Jasmine Rice", "Quinoa"],
        "soup": ["Chicken Broth"],
    },
    "snacks": {
        "chips": ["Tortilla Chips", "Potato Chips", "Pretzels", "Salsa"],
        "sweets": ["Dark Chocolate", "Cookies", "Popcorn"],
    },
    "beverages": {
        "water & soda": ["Sparkling Water", "Cola", "Orange Juice"],
        "coffee & tea": ["Coffee Beans", "Green Tea"],
        "plant milk": ["Almond Milk", "Oat Milk"],
        "beer & wine": ["Beer", "Red Wine"],
    },
    "meat seafood": {"meat": ["Chicken Breast", "Ground Beef", "Bacon", "Hot Dogs"], "seafood": ["Salmon Fillet"]},
    "deli": {"deli meat": ["Sliced Turkey"], "dips": ["Hummus"]},
    "frozen": {"frozen meals": ["Frozen Pizza", "Frozen Peas", "Frozen Waffles"], "ice cream": ["Ice Cream"]},
    "household": {"paper goods": ["Paper Towels"], "cleaning": ["Dish Soap", "Laundry Detergent"],
                  "bags & foil": ["Trash Bags", "Aluminum Foil"]},
    "personal care": {"oral & hand care": ["Toothpaste", "Hand Soap"], "hair": ["Shampoo"],
                      "baby": ["Diapers", "Baby Wipes", "Baby Formula"]},
    "pets": {"pet food": ["Dog Food", "Dog Treats", "Cat Litter"]},
}

# Planted "real-life" bundles: (items, base probability that a basket contains the bundle)
BUNDLES = {
    "breakfast_cereal": (["Whole Milk", "Honey Nut Cheerios", "Banana"], 0.10),
    "berry_yogurt": (["Organic Strawberries", "Greek Yogurt", "Granola"], 0.08),
    "taco_night": (["Ground Beef", "Corn Tortillas", "Shredded Cheddar", "Salsa", "Limes"], 0.07),
    "guacamole": (["Organic Hass Avocado", "Limes", "Tortilla Chips", "Salsa"], 0.06),
    "pasta_night": (["Spaghetti", "Marinara Sauce", "Parmesan Cheese", "Garlic"], 0.07),
    "brunch": (["Large Eggs", "Bacon", "Whole Wheat Bread", "Unsalted Butter"], 0.07),
    "newborn_kit": (["Diapers", "Baby Wipes", "Baby Formula"], 0.04),
    "dog_day": (["Dog Food", "Dog Treats"], 0.05),
    "coffee_run": (["Coffee Beans", "Half & Half", "Oat Milk"], 0.05),
    "movie_night": (["Popcorn", "Cola", "Potato Chips"], 0.06),
    "healthy_dinner": (["Chicken Breast", "Broccoli", "Jasmine Rice", "Olive Oil"], 0.07),
    "lunch_sandwich": (["Sliced Turkey", "Sourdough Bread", "Hummus", "Organic Baby Spinach"], 0.06),
    "cleaning_day": (["Paper Towels", "Dish Soap", "Trash Bags"], 0.05),
    "game_day": (["Beer", "Potato Chips", "Salsa", "Frozen Pizza"], 0.05),
    "smoothie": (["Banana", "Organic Blueberries", "Almond Milk", "Greek Yogurt"], 0.06),
    "pancakes": (["All-Purpose Flour", "Large Eggs", "Whole Milk", "Maple Syrup"], 0.04),
}

# Customer segments: share of customers and bundle multipliers
SEGMENTS = {
    "family":  (0.35, {"newborn_kit": 3, "breakfast_cereal": 2, "dog_day": 2, "cleaning_day": 2.5, "healthy_dinner": 1.5}),
    "health":  (0.25, {"smoothie": 3, "berry_yogurt": 3, "lunch_sandwich": 2, "healthy_dinner": 2, "guacamole": 2}),
    "party":   (0.15, {"game_day": 3, "movie_night": 3, "guacamole": 2}),
    "cook":    (0.25, {"pasta_night": 3, "pancakes": 2, "healthy_dinner": 2, "coffee_run": 2}),
}


def build_catalog():
    rows, depts, aisles = [], {}, {}
    pid = 1
    for dept, aisle_map in CATALOG.items():
        depts.setdefault(dept, len(depts) + 1)
        for aisle, products in aisle_map.items():
            aisles.setdefault(aisle, len(aisles) + 1)
            for p in products:
                rows.append({"product_id": pid, "product_name": p,
                             "aisle_id": aisles[aisle], "department_id": depts[dept]})
                pid += 1
    products = pd.DataFrame(rows)
    departments = pd.DataFrame({"department_id": list(depts.values()), "department": list(depts.keys())})
    aisle_df = pd.DataFrame({"aisle_id": list(aisles.values()), "aisle": list(aisles.keys())})
    return products, departments, aisle_df


def synthesize(n_users, seed):
    rng = np.random.default_rng(seed)
    products, departments, aisle_df = build_catalog()
    names = products.product_name.tolist()
    name_to_pid = dict(zip(products.product_name, products.product_id))
    # Zipf-like base popularity, randomly assigned to products
    base_w = 1.0 / (np.arange(1, len(names) + 1) ** 0.8)
    rng.shuffle(base_w)

    seg_names = list(SEGMENTS)
    seg_p = [SEGMENTS[s][0] for s in seg_names]
    bundle_names = list(BUNDLES)

    orders, op_prior, op_train, truth = [], [], [], []
    order_id = 1
    for uid in range(1, n_users + 1):
        seg = rng.choice(seg_names, p=seg_p)
        mult = SEGMENTS[seg][1]
        n_prior = int(rng.integers(4, 16))
        seen = set()
        truth.append({"user_id": uid, "segment": seg})
        for order_number in range(1, n_prior + 2):  # last one is the hold-out "train" order
            is_train = order_number == n_prior + 1
            n_items = int(np.clip(rng.poisson(7) + 2, 3, 25))
            basket = []
            for b in bundle_names:
                items, p = BUNDLES[b]
                if rng.random() < min(0.9, p * mult.get(b, 1.0)):
                    basket += [i for i in items if rng.random() < 0.85]
            basket = list(dict.fromkeys(basket))
            remaining = max(0, n_items - len(basket))
            if remaining:
                w = base_w.copy()
                w[[names.index(b) for b in basket]] = 0
                w = w / w.sum()
                fill = rng.choice(len(names), size=min(remaining, np.count_nonzero(w)), replace=False, p=w)
                basket += [names[i] for i in fill]
            if is_train:
                pass
            days = None if order_number == 1 else int(rng.integers(1, 31))
            orders.append({"order_id": order_id, "user_id": uid,
                           "eval_set": "train" if is_train else "prior",
                           "order_number": order_number,
                           "order_dow": int(rng.integers(0, 7)),
                           "order_hour_of_day": int(rng.integers(7, 23)),
                           "days_since_prior_order": days})
            for cart_pos, item in enumerate(basket, start=1):
                rec = {"order_id": order_id, "product_id": name_to_pid[item],
                       "add_to_cart_order": cart_pos,
                       "reordered": int(item in seen)}
                (op_train if is_train else op_prior).append(rec)
            seen.update(basket)
            order_id += 1

    orders_df = pd.DataFrame(orders)
    orders_df["days_since_prior_order"] = orders_df["days_since_prior_order"].astype("Int64")
    truth_df = pd.DataFrame(truth)
    return {"orders": orders_df,
            "order_products__prior": pd.DataFrame(op_prior),
            "order_products__train": pd.DataFrame(op_train),
            "products": products, "departments": departments, "aisles": aisle_df}, truth_df


def sample_real(n_users, seed):
    rng = np.random.default_rng(seed)
    orders = pd.read_csv(RAW / "orders.csv")
    users = orders.user_id.unique()
    keep_users = rng.choice(users, size=min(n_users, len(users)), replace=False)
    orders = orders[orders.user_id.isin(keep_users)]
    keep_ids = set(orders.order_id)
    tables = {"orders": orders}
    for f in ["order_products__prior", "order_products__train"]:
        op = pd.read_csv(RAW / f"{f}.csv", dtype="int32")
        tables[f] = op[op.order_id.isin(keep_ids)]
    for f in ["products", "departments", "aisles"]:
        tables[f] = pd.read_csv(RAW / f"{f}.csv")
    return tables, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    SAMPLE.mkdir(parents=True, exist_ok=True)
    raw_ready = (RAW / "orders.csv").exists() and (RAW / "order_products__prior.csv").exists()
    if raw_ready:
        print("Mode: REAL Instacart files found in data/raw - sampling customers.")
        tables, truth = sample_real(args.users, args.seed)
    else:
        print("Mode: SYNTHETIC - no Instacart files in data/raw; generating schema-identical data.")
        tables, truth = synthesize(args.users, args.seed)
        if truth is not None:
            truth.to_csv(ROOT / "data" / "synthetic_ground_truth.csv", index=False)

    for name, df in tables.items():
        df.to_csv(SAMPLE / f"{name}.csv", index=False)
        print(f"  wrote {name}.csv  rows={len(df):,}")
    total_mb = sum(p.stat().st_size for p in SAMPLE.glob("*.csv")) / 1e6
    print(f"Sample total size: {total_mb:.2f} MB  (target ~10 MB)")


if __name__ == "__main__":
    main()
