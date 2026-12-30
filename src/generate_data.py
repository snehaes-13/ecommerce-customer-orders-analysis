"""
Generate synthetic e-commerce customer and order data.

This is SAMPLE / SYNTHETIC data created for a portfolio project.
It does not represent any real company or real customers.
A fixed random seed makes the output fully reproducible.

Outputs:
    data/customers.csv  (~850 unique customers + a few duplicate rows)
    data/orders.csv     (~2,400 unique orders + a few duplicate rows)

A small number of duplicates and missing values are intentionally
introduced into the raw CSVs so that src/eda_analysis.py can
demonstrate and document data-cleaning steps.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

N_CUSTOMERS = 850
N_ORDERS = 2400

CITY_REGION = [
    ("Delhi", "North"),
    ("Jaipur", "North"),
    ("Lucknow", "North"),
    ("Mumbai", "West"),
    ("Pune", "West"),
    ("Ahmedabad", "West"),
    ("Bengaluru", "South"),
    ("Chennai", "South"),
    ("Hyderabad", "South"),
    ("Kolkata", "East"),
]

SEGMENTS = ["Premium", "Regular", "Budget"]
SEGMENT_PROBS = [0.20, 0.50, 0.30]

CHANNELS = ["Organic Search", "Paid Ads", "Social Media", "Referral", "Email"]
CHANNEL_PROBS = [0.30, 0.25, 0.20, 0.15, 0.10]

# product -> (category, low price, high price) in INR
CATALOG = {
    "Cotton Kurta Set": ("Fashion", 999, 3499),
    "Running Shoes": ("Fashion", 1499, 5999),
    "Denim Jacket": ("Fashion", 1799, 4999),
    "Wireless Earbuds": ("Electronics", 1299, 7999),
    "Smart Watch": ("Electronics", 2499, 14999),
    "Bluetooth Speaker": ("Electronics", 1499, 9999),
    "Ceramic Dinner Set": ("Home & Living", 1199, 5999),
    "Cotton Bedsheet Set": ("Home & Living", 799, 3499),
    "Table Lamp": ("Home & Living", 699, 3999),
    "Vitamin C Serum": ("Beauty", 399, 1799),
    "Matte Lipstick Set": ("Beauty", 349, 1299),
    "Hair Care Kit": ("Beauty", 499, 2199),
    "Yoga Mat": ("Sports", 499, 1999),
    "Dumbbell Set": ("Sports", 999, 4999),
    "Cycling Gloves": ("Sports", 399, 1499),
}
PRODUCTS = list(CATALOG)

# Segment behaviour: (order-frequency weight, price multiplier,
#                     mean discount, preferred-category boost)
SEGMENT_BEHAVIOUR = {
    "Premium": {"freq_weight": 2.2, "price_mult": 1.35, "discount_mean": 0.08},
    "Regular": {"freq_weight": 1.2, "price_mult": 1.00, "discount_mean": 0.15},
    "Budget": {"freq_weight": 0.7, "price_mult": 0.80, "discount_mean": 0.24},
}

PAYMENT_METHODS = ["UPI", "Card", "Cash on Delivery", "Net Banking", "Wallet"]
PAYMENT_PROBS = [0.42, 0.28, 0.16, 0.08, 0.06]


def generate_customers() -> pd.DataFrame:
    signup_start = pd.Timestamp("2023-01-01")
    signup_end = pd.Timestamp("2025-03-31")
    span_days = (signup_end - signup_start).days
    # Most customers sign up before / early in the order window,
    # with a continuing trickle of new signups.
    offsets = (rng.beta(1.0, 1.7, N_CUSTOMERS) * span_days).astype(int)
    signup_dates = signup_start + pd.to_timedelta(offsets, unit="D")

    city_idx = rng.choice(
        len(CITY_REGION),
        size=N_CUSTOMERS,
        p=[0.16, 0.07, 0.06, 0.15, 0.10, 0.07, 0.16, 0.09, 0.09, 0.05],
    )
    customers = pd.DataFrame(
        {
            "customer_id": [f"CUST{1001 + i}" for i in range(N_CUSTOMERS)],
            "signup_date": signup_dates.strftime("%Y-%m-%d"),
            "city": [CITY_REGION[i][0] for i in city_idx],
            "region": [CITY_REGION[i][1] for i in city_idx],
            "segment": rng.choice(SEGMENTS, size=N_CUSTOMERS, p=SEGMENT_PROBS),
            "acquisition_channel": rng.choice(
                CHANNELS, size=N_CUSTOMERS, p=CHANNEL_PROBS
            ),
        }
    )
    return customers


def month_weights() -> tuple[pd.DatetimeIndex, np.ndarray]:
    """18 months of orders (Jan 2024 - Jun 2025) with seasonality.

    Festive months (Oct-Nov), December and sale months (Jan, Jul)
    get higher weights; a mild upward trend is added.
    """
    months = pd.date_range("2024-01-01", periods=18, freq="MS")
    seasonal = {
        1: 1.15, 2: 0.90, 3: 0.95, 4: 0.90, 5: 0.95, 6: 1.00,
        7: 1.20, 8: 1.05, 9: 1.10, 10: 1.45, 11: 1.40, 12: 1.25,
    }
    weights = np.array(
        [seasonal[m.month] * (1 + 0.012 * i) for i, m in enumerate(months)]
    )
    return months, weights / weights.sum()


def generate_orders(customers: pd.DataFrame) -> pd.DataFrame:
    months, weights = month_weights()

    freq_weights = customers["segment"].map(
        lambda s: SEGMENT_BEHAVIOUR[s]["freq_weight"]
    ).to_numpy(dtype=float)
    # A small group of "loyal" customers orders much more often,
    # which creates a realistic repeat-buyer tail.
    loyal = rng.random(N_CUSTOMERS) < 0.08
    freq_weights = freq_weights * np.where(loyal, 3.0, 1.0)
    customer_probs = freq_weights / freq_weights.sum()

    chosen_idx = rng.choice(N_CUSTOMERS, size=N_ORDERS, p=customer_probs)
    chosen = customers.iloc[chosen_idx].reset_index(drop=True)

    month_idx = rng.choice(len(months), size=N_ORDERS, p=weights)
    order_dates = months[month_idx] + pd.to_timedelta(
        rng.integers(0, 28, N_ORDERS), unit="D"
    )
    # An order cannot precede signup: shift such orders to shortly
    # after the customer's signup date (capped at the period end).
    signup_dates = pd.to_datetime(chosen["signup_date"]).to_numpy()
    order_dates = np.asarray(order_dates)
    too_early = order_dates < signup_dates
    shift_days = rng.integers(1, 90, N_ORDERS)
    shifted = signup_dates + pd.to_timedelta(shift_days, unit="D").to_numpy()
    period_end = np.datetime64("2025-06-30")
    order_dates = np.where(too_early, np.minimum(shifted, period_end), order_dates)

    # Product choice: Premium skews to Electronics/Fashion,
    # Budget skews to Beauty/Sports/Home basics.
    product_probs_by_segment = {}
    for segment in SEGMENTS:
        probs = np.ones(len(PRODUCTS))
        for j, product in enumerate(PRODUCTS):
            category = CATALOG[product][0]
            if segment == "Premium" and category in ("Electronics", "Fashion"):
                probs[j] = 1.8
            if segment == "Budget" and category in ("Beauty", "Sports"):
                probs[j] = 1.6
            if segment == "Budget" and category == "Electronics":
                probs[j] = 0.5
        product_probs_by_segment[segment] = probs / probs.sum()

    products = np.empty(N_ORDERS, dtype=object)
    for segment in SEGMENTS:
        mask = (chosen["segment"] == segment).to_numpy()
        products[mask] = rng.choice(
            PRODUCTS, size=mask.sum(), p=product_probs_by_segment[segment]
        )
    categories = np.array([CATALOG[p][0] for p in products])

    base_price = np.array(
        [rng.uniform(CATALOG[p][1], CATALOG[p][2]) for p in products]
    )
    price_mult = chosen["segment"].map(
        lambda s: SEGMENT_BEHAVIOUR[s]["price_mult"]
    ).to_numpy(dtype=float)
    unit_price = np.round(base_price * price_mult, 2)

    quantity = rng.choice([1, 2, 3, 4], size=N_ORDERS, p=[0.62, 0.24, 0.09, 0.05])

    discount_mean = chosen["segment"].map(
        lambda s: SEGMENT_BEHAVIOUR[s]["discount_mean"]
    ).to_numpy(dtype=float)
    discount = np.clip(rng.normal(discount_mean, 0.06), 0.0, 0.50).round(2)

    order_value = np.round(quantity * unit_price * (1 - discount), 2)

    payment = rng.choice(PAYMENT_METHODS, size=N_ORDERS, p=PAYMENT_PROBS)

    # Status: Cash on Delivery cancels more often; Fashion returns more.
    cancel_prob = np.where(payment == "Cash on Delivery", 0.18, 0.07)
    return_prob = np.where(categories == "Fashion", 0.10, 0.05)
    shipped_prob = 0.03
    roll = rng.random(N_ORDERS)
    status = np.select(
        [
            roll < cancel_prob,
            roll < cancel_prob + return_prob,
            roll < cancel_prob + return_prob + shipped_prob,
        ],
        ["Cancelled", "Returned", "Shipped"],
        default="Completed",
    )

    orders = pd.DataFrame(
        {
            "order_id": [f"ORD{100001 + i}" for i in range(N_ORDERS)],
            "customer_id": chosen["customer_id"].to_numpy(),
            "order_date": pd.Series(order_dates).dt.strftime("%Y-%m-%d"),
            "product": products,
            "category": categories,
            "quantity": quantity,
            "unit_price": unit_price,
            "discount": discount,
            "order_value": order_value,
            "payment_method": payment,
            "order_status": status,
        }
    )
    return orders.sort_values("order_date").reset_index(drop=True)


def add_messiness(
    customers: pd.DataFrame, orders: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Intentionally add a few duplicates / missing values to raw data.

    The EDA script cleans these and reports before/after counts.
    """
    customers = customers.copy()
    orders = orders.copy()

    # Missing values in customers (city/region move together).
    city_missing = rng.choice(len(customers), size=12, replace=False)
    customers.loc[city_missing, ["city", "region"]] = np.nan
    customers.loc[rng.choice(len(customers), size=8, replace=False), "segment"] = np.nan
    customers.loc[
        rng.choice(len(customers), size=10, replace=False), "acquisition_channel"
    ] = np.nan

    # Missing values in orders.
    orders.loc[
        rng.choice(len(orders), size=15, replace=False), "payment_method"
    ] = np.nan
    orders.loc[rng.choice(len(orders), size=12, replace=False), "discount"] = np.nan

    # Exact duplicate rows appended at the end.
    customers = pd.concat(
        [customers, customers.sample(8, random_state=SEED)], ignore_index=True
    )
    orders = pd.concat(
        [orders, orders.sample(15, random_state=SEED)], ignore_index=True
    )
    return customers, orders


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    customers = generate_customers()
    orders = generate_orders(customers)
    customers_raw, orders_raw = add_messiness(customers, orders)

    customers_path = DATA_DIR / "customers.csv"
    orders_path = DATA_DIR / "orders.csv"
    customers_raw.to_csv(customers_path, index=False)
    orders_raw.to_csv(orders_path, index=False)

    print(f"Seed: {SEED} (synthetic/sample data, not real company data)")
    print(f"Wrote {customers_path}: {len(customers_raw)} rows "
          f"({customers_raw['customer_id'].nunique()} unique customers)")
    print(f"Wrote {orders_path}: {len(orders_raw)} rows "
          f"({orders_raw['order_id'].nunique()} unique orders)")
    print(f"Order date range: {orders['order_date'].min()} to "
          f"{orders['order_date'].max()}")
    orphans = set(orders["customer_id"]) - set(customers["customer_id"])
    print(f"Orders with unknown customer_id (FK orphans): {len(orphans)}")


if __name__ == "__main__":
    main()
