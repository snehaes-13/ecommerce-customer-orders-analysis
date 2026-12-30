"""
Exploratory data analysis for the synthetic e-commerce dataset.

Reads data/customers.csv and data/orders.csv (raw, with a few
intentional duplicates / missing values), cleans them, computes
KPIs, builds an RFM summary, saves charts to images/ and a
machine-readable summary to outputs/kpi_summary.json.

Revenue is defined on Completed orders only. Cancelled and
Returned orders are excluded from revenue but counted in the
cancellation / return rates.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = PROJECT_ROOT / "images"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "font.size": 10,
    }
)


def inr(x: float) -> str:
    return f"Rs {x:,.0f}"


def clean_data(customers_raw, orders_raw):
    """Clean both tables; return (customers, orders, cleaning_report)."""
    report = {
        "customers_rows_raw": int(len(customers_raw)),
        "orders_rows_raw": int(len(orders_raw)),
        "customers_missing_raw": {
            c: int(v) for c, v in customers_raw.isna().sum().items() if v > 0
        },
        "orders_missing_raw": {
            c: int(v) for c, v in orders_raw.isna().sum().items() if v > 0
        },
    }

    customers = customers_raw.copy()
    orders = orders_raw.copy()

    # 1. Remove exact duplicates, then de-duplicate on the primary key.
    customers = customers.drop_duplicates().drop_duplicates(
        subset="customer_id", keep="first"
    )
    orders = orders.drop_duplicates().drop_duplicates(
        subset="order_id", keep="first"
    )
    report["customers_rows_after_dedup"] = int(len(customers))
    report["orders_rows_after_dedup"] = int(len(orders))
    report["customer_duplicates_removed"] = (
        report["customers_rows_raw"] - report["customers_rows_after_dedup"]
    )
    report["order_duplicates_removed"] = (
        report["orders_rows_raw"] - report["orders_rows_after_dedup"]
    )

    # 2. Type fixes.
    customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="coerce")
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    for col in ["quantity", "unit_price", "discount", "order_value"]:
        orders[col] = pd.to_numeric(orders[col], errors="coerce")
    orders["quantity"] = orders["quantity"].astype(int)

    # 3. Missing values.
    #    Categorical fields -> "Unknown" (kept visible in analysis).
    for col in ["city", "region", "segment", "acquisition_channel"]:
        customers[col] = customers[col].fillna("Unknown")
    orders["payment_method"] = orders["payment_method"].fillna("Unknown")
    #    Discount -> median discount, then recompute order_value so the
    #    row stays internally consistent.
    median_discount = float(orders["discount"].median())
    missing_discount = orders["discount"].isna()
    orders.loc[missing_discount, "discount"] = median_discount
    orders.loc[missing_discount, "order_value"] = (
        orders.loc[missing_discount, "quantity"]
        * orders.loc[missing_discount, "unit_price"]
        * (1 - median_discount)
    ).round(2)
    report["median_discount_used_for_fill"] = round(median_discount, 4)
    report["discount_values_filled"] = int(missing_discount.sum())

    # 4. Drop rows that cannot be analysed (none expected in this data).
    before = len(orders)
    orders = orders.dropna(subset=["customer_id", "order_date", "order_value"])
    report["orders_dropped_missing_key_fields"] = int(before - len(orders))

    # 5. Foreign-key integrity: every order must belong to a customer.
    orphans = orders.loc[~orders["customer_id"].isin(customers["customer_id"])]
    report["orders_with_unknown_customer"] = int(len(orphans))
    orders = orders.loc[orders["customer_id"].isin(customers["customer_id"])]

    # 6. Outlier check on order_value (IQR rule). Values are flagged
    #    and retained: high-value orders are plausible in e-commerce
    #    and removing them would understate revenue.
    q1, q3 = orders["order_value"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    report["order_value_q1"] = round(float(q1), 2)
    report["order_value_q3"] = round(float(q3), 2)
    report["order_value_iqr_upper_fence"] = round(float(upper), 2)
    report["order_value_outliers_above_fence"] = int(
        (orders["order_value"] > upper).sum()
    )
    report["order_value_max"] = round(float(orders["order_value"].max()), 2)

    report["customers_rows_clean"] = int(len(customers))
    report["orders_rows_clean"] = int(len(orders))
    report["missing_after_cleaning"] = int(
        customers.isna().sum().sum() + orders.isna().sum().sum()
    )
    return customers, orders, report


def compute_kpis(customers, orders):
    completed = orders[orders["order_status"] == "Completed"].copy()
    merged = completed.merge(customers, on="customer_id", how="left")

    orders_per_customer = completed.groupby("customer_id").size()
    buyers = orders_per_customer.index
    repeat_buyers = orders_per_customer[orders_per_customer >= 2]

    monthly = (
        completed.assign(month=completed["order_date"].dt.to_period("M").dt.to_timestamp())
        .groupby("month")
        .agg(revenue=("order_value", "sum"), orders=("order_id", "count"))
        .reset_index()
    )
    monthly["mom_revenue_growth_pct"] = monthly["revenue"].pct_change() * 100

    by_segment = (
        merged.groupby("segment")
        .agg(
            revenue=("order_value", "sum"),
            orders=("order_id", "count"),
            customers=("customer_id", "nunique"),
            avg_order_value=("order_value", "mean"),
        )
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    by_category = (
        completed.groupby("category")
        .agg(
            revenue=("order_value", "sum"),
            orders=("order_id", "count"),
            avg_order_value=("order_value", "mean"),
        )
        .reset_index()
        .sort_values("revenue", ascending=False)
    )
    top_products = (
        completed.groupby(["product", "category"])
        .agg(revenue=("order_value", "sum"), orders=("order_id", "count"),
             units=("quantity", "sum"))
        .reset_index()
        .sort_values("revenue", ascending=False)
        .head(10)
    )
    payment_mix = (
        completed.groupby("payment_method")
        .agg(orders=("order_id", "count"), revenue=("order_value", "sum"))
        .reset_index()
        .sort_values("orders", ascending=False)
    )
    payment_mix["order_share_pct"] = payment_mix["orders"] / payment_mix["orders"].sum() * 100

    status_counts = orders["order_status"].value_counts()
    cod = orders[orders["payment_method"] == "Cash on Delivery"]
    prepaid = orders[orders["payment_method"] != "Cash on Delivery"]

    # Cohort view: customers grouped by signup quarter.
    cohort = customers.copy()
    cohort["signup_quarter"] = cohort["signup_date"].dt.to_period("Q").astype(str)
    buyer_set = set(buyers)
    repeat_set = set(repeat_buyers.index)
    cohort["has_ordered"] = cohort["customer_id"].isin(buyer_set)
    cohort["is_repeat"] = cohort["customer_id"].isin(repeat_set)
    cohort_summary = (
        cohort.groupby("signup_quarter")
        .agg(customers=("customer_id", "count"),
             buyers=("has_ordered", "sum"),
             repeat_buyers=("is_repeat", "sum"))
        .reset_index()
    )
    cohort_summary["buyer_rate_pct"] = (
        cohort_summary["buyers"] / cohort_summary["customers"] * 100
    ).round(1)
    cohort_summary["repeat_rate_among_buyers_pct"] = (
        cohort_summary["repeat_buyers"] / cohort_summary["buyers"] * 100
    ).round(1)

    kpis = {
        "total_customers": int(len(customers)),
        "customers_who_ordered_completed": int(len(buyers)),
        "customers_never_completed_order": int(len(customers) - len(buyers)),
        "total_orders_clean": int(len(orders)),
        "completed_orders": int(len(completed)),
        "order_date_min": str(orders["order_date"].min().date()),
        "order_date_max": str(orders["order_date"].max().date()),
        "total_revenue_completed_inr": round(float(completed["order_value"].sum()), 2),
        "average_order_value_inr": round(float(completed["order_value"].mean()), 2),
        "median_order_value_inr": round(float(completed["order_value"].median()), 2),
        "orders_per_buyer": round(float(orders_per_customer.mean()), 2),
        "repeat_buyers": int(len(repeat_buyers)),
        "one_time_buyers": int(len(buyers) - len(repeat_buyers)),
        "repeat_purchase_rate_pct": round(len(repeat_buyers) / len(buyers) * 100, 2),
        "revenue_from_repeat_buyers_pct": round(
            float(completed[completed["customer_id"].isin(repeat_set)]["order_value"].sum())
            / float(completed["order_value"].sum()) * 100, 2),
        "cancellation_rate_pct": round(
            float(status_counts.get("Cancelled", 0)) / len(orders) * 100, 2),
        "return_rate_pct": round(
            float(status_counts.get("Returned", 0)) / len(orders) * 100, 2),
        "status_counts": {k: int(v) for k, v in status_counts.items()},
        "cod_cancellation_rate_pct": round(
            float((cod["order_status"] == "Cancelled").mean() * 100), 2),
        "prepaid_cancellation_rate_pct": round(
            float((prepaid["order_status"] == "Cancelled").mean() * 100), 2),
        "avg_discount_pct": round(float(completed["discount"].mean() * 100), 2),
        "best_revenue_month": str(monthly.loc[monthly["revenue"].idxmax(), "month"].date()),
        "best_revenue_month_inr": round(float(monthly["revenue"].max()), 2),
        "revenue_by_segment": by_segment.round(2).to_dict("records"),
        "revenue_by_category": by_category.round(2).to_dict("records"),
        "top_products": top_products.round(2).to_dict("records"),
        "payment_mix": payment_mix.round(2).to_dict("records"),
        "monthly": [
            {
                "month": str(row.month.date()),
                "revenue": round(float(row.revenue), 2),
                "orders": int(row.orders),
                "mom_revenue_growth_pct": (
                    None if pd.isna(row.mom_revenue_growth_pct)
                    else round(float(row.mom_revenue_growth_pct), 2)
                ),
            }
            for row in monthly.itertuples()
        ],
        "cohort_summary": cohort_summary.to_dict("records"),
    }
    tables = {
        "completed": completed, "merged": merged, "monthly": monthly,
        "by_segment": by_segment, "by_category": by_category,
        "top_products": top_products, "payment_mix": payment_mix,
        "orders_per_customer": orders_per_customer,
        "cohort_summary": cohort_summary,
    }
    return kpis, tables


def rfm_analysis(completed):
    """Simple RFM segmentation on completed orders."""
    snapshot = completed["order_date"].max() + pd.Timedelta(days=1)
    rfm = (
        completed.groupby("customer_id")
        .agg(
            last_order=("order_date", "max"),
            frequency=("order_id", "count"),
            monetary=("order_value", "sum"),
        )
        .reset_index()
    )
    rfm["recency_days"] = (snapshot - rfm["last_order"]).dt.days

    # Quintile scores (5 = best). Frequency uses rank to handle ties.
    rfm["r_score"] = pd.qcut(
        rfm["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]
    ).astype(int)
    rfm["f_score"] = pd.qcut(
        rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]
    ).astype(int)
    rfm["m_score"] = pd.qcut(
        rfm["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]
    ).astype(int)
    rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

    def label(row):
        if row.r_score >= 4 and row.f_score >= 4:
            return "Champions"
        if row.f_score >= 4:
            return "Loyal"
        if row.r_score >= 4 and row.f_score <= 2:
            return "New / Promising"
        if row.r_score <= 2 and row.f_score >= 3:
            return "At Risk"
        if row.r_score <= 2:
            return "Hibernating"
        return "Regular"

    rfm["rfm_segment"] = rfm.apply(label, axis=1)
    summary = (
        rfm.groupby("rfm_segment")
        .agg(customers=("customer_id", "count"),
             avg_recency_days=("recency_days", "mean"),
             avg_frequency=("frequency", "mean"),
             avg_monetary_inr=("monetary", "mean"),
             total_monetary_inr=("monetary", "sum"))
        .reset_index()
        .sort_values("total_monetary_inr", ascending=False)
        .round(2)
    )
    return rfm, summary


def make_charts(tables, rfm_summary):
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    monthly = tables["monthly"]

    # 1. Monthly revenue (bars) and completed orders (line).
    fig, ax1 = plt.subplots(figsize=(11, 4.8))
    ax1.bar(monthly["month"], monthly["revenue"] / 100000, width=22,
            color="#4C72B0", alpha=0.85, label="Revenue")
    ax1.set_ylabel("Revenue (Rs lakh)")
    ax1.set_xlabel("Month")
    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["orders"], color="#C44E52",
             marker="o", linewidth=2, label="Completed orders")
    ax2.set_ylabel("Completed orders")
    ax1.set_title("Monthly Revenue and Completed Orders (Jan 2024 - Jun 2025)")
    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "01_monthly_revenue_orders.svg", bbox_inches="tight")
    plt.close(fig)

    # 2. Repeat vs one-time buyers.
    opc = tables["orders_per_customer"]
    counts = pd.Series(
        {"One-time buyers": int((opc == 1).sum()),
         "Repeat buyers (2+ orders)": int((opc >= 2).sum())}
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    bars = ax.bar(counts.index, counts.values, color=["#DD8452", "#55A868"], width=0.55)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 8,
                f"{value} ({value / counts.sum() * 100:.1f}%)",
                ha="center", fontweight="bold")
    ax.set_ylabel("Customers")
    ax.set_title("Repeat vs One-Time Buyers (Completed Orders)")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "02_repeat_vs_onetime_customers.svg", bbox_inches="tight")
    plt.close(fig)

    # 3. Revenue by segment and by category.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    seg = tables["by_segment"]
    sns.barplot(data=seg, x="segment", y=seg["revenue"] / 100000,
                ax=axes[0], hue="segment", legend=False, palette="Blues_d")
    axes[0].set_title("Revenue by Customer Segment")
    axes[0].set_xlabel("Segment")
    axes[0].set_ylabel("Revenue (Rs lakh)")
    cat = tables["by_category"]
    sns.barplot(data=cat, x="category", y=cat["revenue"] / 100000,
                ax=axes[1], hue="category", legend=False, palette="Greens_d")
    axes[1].set_title("Revenue by Product Category")
    axes[1].set_xlabel("Category")
    axes[1].set_ylabel("Revenue (Rs lakh)")
    axes[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "03_revenue_by_segment_category.svg", bbox_inches="tight")
    plt.close(fig)

    # 4. Top products by revenue.
    top = tables["top_products"].sort_values("revenue")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.barh(top["product"], top["revenue"] / 100000, color="#8172B3")
    ax.set_xlabel("Revenue (Rs lakh)")
    ax.set_title("Top 10 Products by Revenue (Completed Orders)")
    for i, value in enumerate(top["revenue"] / 100000):
        ax.text(value + 0.08, i, f"{value:.1f}", va="center")
    ax.set_xlim(0, (top["revenue"] / 100000).max() * 1.15)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "04_top_products.svg", bbox_inches="tight")
    plt.close(fig)

    # 5. Payment method mix.
    pay = tables["payment_mix"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.pie(pay["orders"], labels=[
        f"{m}\n{s:.1f}%" for m, s in zip(pay["payment_method"], pay["order_share_pct"])
    ], autopct="", startangle=90, wedgeprops={"width": 0.45, "edgecolor": "white"})
    ax.set_title("Payment Method Mix (Completed Orders)")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "05_payment_method_mix.svg", bbox_inches="tight")
    plt.close(fig)

    # 6. RFM segments: customers vs revenue share.
    fig, ax = plt.subplots(figsize=(9, 4.8))
    plot = rfm_summary.sort_values("total_monetary_inr")
    ax.barh(plot["rfm_segment"], plot["total_monetary_inr"] / 100000, color="#CCB974")
    ax.set_xlabel("Total spend (Rs lakh)")
    ax.set_title("Revenue by RFM Segment")
    for i, (rev, cust) in enumerate(
        zip(plot["total_monetary_inr"] / 100000, plot["customers"])
    ):
        ax.text(rev + 0.3, i, f"{cust} customers", va="center")
    ax.set_xlim(0, (plot["total_monetary_inr"] / 100000).max() * 1.25)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "06_rfm_segments.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    customers_raw = pd.read_csv(DATA_DIR / "customers.csv")
    orders_raw = pd.read_csv(DATA_DIR / "orders.csv")

    customers, orders, cleaning = clean_data(customers_raw, orders_raw)
    kpis, tables = compute_kpis(customers, orders)
    rfm, rfm_summary = rfm_analysis(tables["completed"])
    make_charts(tables, rfm_summary)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    rfm_summary.to_csv(OUTPUTS_DIR / "rfm_summary.csv", index=False)
    tables["cohort_summary"].to_csv(OUTPUTS_DIR / "cohort_summary.csv", index=False)
    summary = {"cleaning": cleaning, "kpis": kpis,
               "rfm_summary": rfm_summary.to_dict("records")}
    with open(OUTPUTS_DIR / "kpi_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("=== Cleaning ===")
    print(f"Customers: {cleaning['customers_rows_raw']} raw -> "
          f"{cleaning['customers_rows_clean']} clean "
          f"({cleaning['customer_duplicates_removed']} duplicates removed)")
    print(f"Orders:    {cleaning['orders_rows_raw']} raw -> "
          f"{cleaning['orders_rows_clean']} clean "
          f"({cleaning['order_duplicates_removed']} duplicates removed)")
    print(f"Missing (raw) customers: {cleaning['customers_missing_raw']}")
    print(f"Missing (raw) orders:    {cleaning['orders_missing_raw']}")
    print(f"Discounts filled with median "
          f"({cleaning['median_discount_used_for_fill']}): "
          f"{cleaning['discount_values_filled']}")
    print(f"FK orphans removed: {cleaning['orders_with_unknown_customer']}; "
          f"missing after cleaning: {cleaning['missing_after_cleaning']}")
    print(f"Order-value outliers above IQR fence "
          f"({inr(cleaning['order_value_iqr_upper_fence'])}): "
          f"{cleaning['order_value_outliers_above_fence']} (retained)")

    print("\n=== KPIs (Completed orders unless stated) ===")
    print(f"Period: {kpis['order_date_min']} to {kpis['order_date_max']}")
    print(f"Customers: {kpis['total_customers']} | buyers: "
          f"{kpis['customers_who_ordered_completed']} | never completed: "
          f"{kpis['customers_never_completed_order']}")
    print(f"Orders (clean): {kpis['total_orders_clean']} | completed: "
          f"{kpis['completed_orders']} | status: {kpis['status_counts']}")
    print(f"Revenue: {inr(kpis['total_revenue_completed_inr'])} | "
          f"AOV: {inr(kpis['average_order_value_inr'])} | "
          f"median order: {inr(kpis['median_order_value_inr'])}")
    print(f"Orders per buyer: {kpis['orders_per_buyer']} | repeat buyers: "
          f"{kpis['repeat_buyers']} ({kpis['repeat_purchase_rate_pct']}%) | "
          f"one-time: {kpis['one_time_buyers']}")
    print(f"Revenue from repeat buyers: "
          f"{kpis['revenue_from_repeat_buyers_pct']}%")
    print(f"Cancellation rate: {kpis['cancellation_rate_pct']}% | "
          f"return rate: {kpis['return_rate_pct']}%")
    print(f"COD cancellation: {kpis['cod_cancellation_rate_pct']}% vs "
          f"prepaid/other: {kpis['prepaid_cancellation_rate_pct']}%")
    print(f"Best revenue month: {kpis['best_revenue_month']} "
          f"({inr(kpis['best_revenue_month_inr'])})")
    print("\nRevenue by segment:")
    print(tables["by_segment"].to_string(index=False))
    print("\nRevenue by category:")
    print(tables["by_category"].to_string(index=False))
    print("\nTop 5 products:")
    print(tables["top_products"].head(5).to_string(index=False))
    print("\nPayment mix:")
    print(tables["payment_mix"].to_string(index=False))
    print("\nRFM summary:")
    print(rfm_summary.to_string(index=False))
    print("\nCohort summary (signup quarter):")
    print(tables["cohort_summary"].to_string(index=False))
    print(f"\nCharts written to {IMAGES_DIR}")
    print(f"Summary written to {OUTPUTS_DIR / 'kpi_summary.json'}")


if __name__ == "__main__":
    main()
