"""
ISM2411 Capstone - Arena Ticket Sales Analysis
Author: Ashwin Binoy

Business Questions:

1. Which event types generate the most net revenue,
   and how does their revenue share compare with ticket volume?

2. How does net ticket revenue change throughout the year,
   and which months perform the strongest and weakest?

3. Which types of fans purchase tickets further in advance,
   and which tend to purchase at the last minute?

4. Which ticket sales channels have the highest refund rates?

AI Disclosure: ChatGPT assisted with code development,
data cleaning, business questions, visualizations,
comments, and interpretation of results.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD

DATA_FILE = "data/capstone_ticket_sales.csv"
df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nColumn names:")
print(df.columns.tolist())

print("\nEvent types:")
print(df["Event Type"].value_counts())

print("\nSeat sections:")
print(df["Seat Section"].value_counts())

print("\nSales channels:")
print(df["Sales Channel"].value_counts())

print("\nFan types:")
print(df["Fan Type"].value_counts())

print("\nNegative ticket prices:")
print(df[df["Ticket Price"].str.startswith("-")].head())

print("\nUnusual ticket quantities:")
print(df["Tickets"].value_counts().sort_index())

print("\nDate conversion failures:")
parsed_dates = pd.to_datetime(
    df["Purchase Date"], errors="coerce", format="mixed"
)
print(df.loc[parsed_dates.isna(), "Purchase Date"].value_counts(dropna=False))


# DATA QUALITY OBSERVATIONS
# The original dataset contains 5000 rows and 9 columns.
# There are 36 missing purchase dates and 20 invalid dates.
# Sales Channel has 103 missing values.
# Days Before Event has 110 missing values.
# There are 40 duplicate records in the original dataset.
# Ticket prices are stored as strings with currency symbols.
# Event types have inconsistent capitalization and spacing.
# Concert is misspelled as Concrt in 76 records.
# There are 118 transactions with negative ticket prices.
# There are 17 orders with zero tickets and 3 orders
# with a quantity of 9999.


# 2. CLEAN

# Standardize column names to make them easier to access
# and maintain consistency throughout the analysis.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove duplicate records to avoid counting the same
# transaction more than once.
df = df.drop_duplicates()

# Remove currency symbols and commas from ticket prices
# so they can be converted to numbers for calculations.
df["ticket_price"] = df["ticket_price"].str.replace("$", "", regex=False)
df["ticket_price"] = df["ticket_price"].str.replace(",", "", regex=False)
df["ticket_price"] = df["ticket_price"].astype(float)

# Convert different date formats into a consistent datetime
# format for time-based analysis.
df["purchase_date"] = pd.to_datetime(
    df["purchase_date"], errors="coerce", format="mixed"
)

# Remove extra spaces and standardize capitalization
# so the same event types are grouped together.
df["event_type"] = df["event_type"].str.strip().str.title()
df["event_type"] = df["event_type"].str.replace(r"\s+", " ", regex=True)

# Correct the spelling error so Concert is not counted
# as two separate event categories.
df["event_type"] = df["event_type"].replace({"Concrt": "Concert"})

# Remove quantities of 9999 because they are unrealistic
# and would distort ticket sales and revenue calculations.
df = df[df["tickets"] != 9999]

# Exclude orders with zero tickets because they do not
# represent completed ticket purchases for this analysis.
df = df[df["tickets"] > 0]

# Keep orders with missing dates because they may still
# contain valid sales information. Exclude them only
# when performing date-based analysis.

# Label missing sales channels as Unknown to retain
# transactions without assigning an incorrect channel.
df["sales_channel"] = df["sales_channel"].fillna("Unknown")

# Keep missing days before event as missing rather than
# estimating values that could affect purchasing trends.

# Keep negative ticket prices because they represent
# refunds and are needed to calculate net revenue.

# Check for any duplicates remaining after standardization.
df = df.drop_duplicates()

# Verify the cleaning results.
print("\nClean dataset shape:")
print(df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nRemaining duplicates:")
print(df.duplicated().sum())

print("\nCorrected event types:")
print(df["event_type"].value_counts())

print("\nTicket quantity statistics:")
print(df["tickets"].describe())

print("\nRemaining refund transactions:")
print((df["ticket_price"] < 0).sum())

print("\nClean dataset information:")
df.info()


# 3. DERIVED COLUMNS

# Calculate the total value of each order using
# the ticket price and number of tickets purchased.
df["revenue"] = (df["ticket_price"] * df["tickets"]).round(2)

# Extract the month and quarter to analyze
# how ticket revenue changes throughout the year.
df["month"] = df["purchase_date"].dt.month
df["quarter"] = df["purchase_date"].dt.quarter

# Identify refund transactions so they can be
# analyzed separately from regular ticket purchases.
df["is_refund"] = df["ticket_price"] < 0


# 4. DESCRIPTIVE SUMMARY

print("\nDescriptive statistics after cleaning:")
print(df[["ticket_price", "tickets", "revenue",
          "days_before_event"]].describe())

print("\nTotal net revenue:")
print(f"${df['revenue'].sum():,.2f}")

print("\nTotal positive sales revenue:")
print(f"${df.loc[df['revenue'] > 0, 'revenue'].sum():,.2f}")

print("\nTotal refunded amount:")
print(f"${abs(df.loc[df['is_refund'], 'revenue'].sum()):,.2f}")

print("\nTotal transactions:")
print(len(df))

print("\nNet revenue by event type:")
print(df.groupby("event_type")["revenue"].sum())

print("\nTransactions by fan type:")
print(df["fan_type"].value_counts())


# 5. BUSINESS QUESTION 1
# Which event types generate the most net revenue,
# and how does their revenue share compare with ticket volume?

from pathlib import Path

Path("charts").mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# Calculate net revenue, including refunds.
event_summary = df.groupby("event_type")["revenue"].sum().to_frame()

# Count tickets from non-refund transactions only.
event_summary["tickets_sold"] = (
    df[~df["is_refund"]].groupby("event_type")["tickets"].sum()
)

event_summary["revenue_share"] = (
    event_summary["revenue"] / event_summary["revenue"].sum() * 100
)

event_summary["ticket_share"] = (
    event_summary["tickets_sold"] /
    event_summary["tickets_sold"].sum() * 100
)

event_summary = event_summary.sort_values(
    "revenue", ascending=False
)

print("\nQUESTION 1 - Event performance")
print(event_summary.round(2).to_string())

ax = event_summary[["revenue_share", "ticket_share"]].plot(
    kind="bar",
    figsize=(10, 6),
    color=["#2563eb", "#94a3b8"],
    width=0.75
)

plt.title("Net Revenue vs. Ticket Volume by Event Type")
plt.xlabel("Event Type")
plt.ylabel("Share of Total (%)")
plt.xticks(rotation=0)
plt.legend(["Net Revenue Share", "Non-refund Ticket Share"])

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", fontsize=9)

plt.tight_layout()
plt.savefig(
    "charts/q1_event_performance.png",
    dpi=150, bbox_inches="tight"
)
plt.close()

# Interpretation: Concerts generated $1,190,498.10,
# accounting for 46.89% of net revenue but only 36.46%
# of non-refund ticket volume. Family shows accounted
# for 13.27% of ticket volume but only 6.68% of revenue.


# 6. BUSINESS QUESTION 2
# How does net ticket revenue change throughout the year,
# and which months perform the strongest and weakest?

# Exclude unknown purchase dates from monthly analysis.
monthly_data = df.dropna(subset=["purchase_date"])

monthly_revenue = monthly_data.groupby("month")["revenue"].sum()
monthly_revenue = monthly_revenue.reindex(
    range(1, 13), fill_value=0
)

month_names = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

monthly_revenue.index = month_names

print("\nQUESTION 2 - Monthly revenue")
print(monthly_revenue.round(2))

print("Strongest month:", monthly_revenue.idxmax())
print(f"Highest monthly revenue: ${monthly_revenue.max():,.2f}")
print("Weakest month:", monthly_revenue.idxmin())
print(f"Lowest monthly revenue: ${monthly_revenue.min():,.2f}")
print(f"Average monthly revenue: ${monthly_revenue.mean():,.2f}")

peak_difference = (
    monthly_revenue.max() / monthly_revenue.mean() - 1
) * 100

print(f"Peak month above average: {peak_difference:.2f}%")
print("Transactions excluded:", len(df) - len(monthly_data))

plt.figure(figsize=(11, 5))

plt.plot(
    monthly_revenue.index,
    monthly_revenue.values,
    marker="o",
    color="#2563eb",
    linewidth=2.5
)

plt.axhline(
    monthly_revenue.mean(),
    color="#64748b",
    linestyle="--",
    label="Monthly Average"
)

plt.title("Monthly Net Ticket Revenue - 2025")
plt.xlabel("Purchase Month")
plt.ylabel("Net Revenue ($)")
plt.ticklabel_format(style="plain", axis="y")
plt.legend()
plt.tight_layout()

plt.savefig(
    "charts/q2_monthly_revenue.png",
    dpi=150, bbox_inches="tight"
)
plt.close()

# Interpretation: June generated the highest revenue of
# $268,690.14, which was 28.22% above the monthly average.
# August had the lowest revenue at $125,581.41.
# Transactions with missing dates were excluded.


# 7. BUSINESS QUESTION 3
# Which types of fans purchase tickets further in advance,
# and which tend to purchase at the last minute?

# Exclude refunds and orders without purchase timing
# because they cannot reliably describe buying behavior.
timing_data = df.loc[
    (~df["is_refund"]) &
    (df["days_before_event"].notna())
].copy()

# Define last-minute purchases as 0-3 days before an event.
timing_data["purchase_window"] = pd.cut(
    timing_data["days_before_event"],
    bins=[-1, 3, 14, float("inf")],
    labels=["0-3 Days", "4-14 Days", "15+ Days"]
)

fan_timing = pd.crosstab(
    timing_data["fan_type"],
    timing_data["purchase_window"],
    normalize="index"
) * 100

print("\nQUESTION 3 - Fan purchasing behavior")
print(fan_timing.round(2).to_string())

print("\nAverage and median days before event:")
print(
    timing_data.groupby("fan_type")["days_before_event"]
    .agg(["count", "mean", "median"]).round(2)
)

ax = fan_timing.plot(
    kind="bar",
    figsize=(10, 6),
    color=["#f59e0b", "#60a5fa", "#2563eb"]
)

plt.title("Ticket Purchase Timing by Fan Type")
plt.xlabel("Fan Type")
plt.ylabel("Share of Orders (%)")
plt.xticks(rotation=0)
plt.ylim(0, 50)
plt.legend(
    title="Days Before Event",
    loc="upper center",
    ncol=3
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", fontsize=9)

plt.tight_layout()

plt.savefig(
    "charts/q3_fan_purchase_timing.png",
    dpi=150, bbox_inches="tight"
)
plt.close()

# Interpretation: Group customers purchased tickets earlier,
# with a median of 10 days before an event compared to
# 8 days for season members. Season members had the highest
# percentage of last-minute purchases at 30.61%.


# 7B. BUSINESS QUESTION 4
# Which ticket sales channels have the highest refund rates?

# Exclude unknown channels because their transactions
# cannot be attributed to a specific sales platform.
channel_data = df[df["sales_channel"] != "Unknown"]

channel_summary = channel_data.groupby("sales_channel").agg(
    total_transactions=("order_id", "count"),
    refund_transactions=("is_refund", "sum"),
    net_revenue=("revenue", "sum")
)

channel_summary["refund_rate"] = (
    channel_summary["refund_transactions"] /
    channel_summary["total_transactions"] * 100
)

channel_summary = channel_summary.sort_values(
    "refund_rate", ascending=False
)

print("\nQUESTION 4 - Refund rates by sales channel")
print(channel_summary.round(2).to_string())

print("Highest refund rate:", channel_summary["refund_rate"].idxmax())
print("Lowest refund rate:", channel_summary["refund_rate"].idxmin())
print("Unknown-channel transactions excluded:",
      len(df) - len(channel_data))

plt.figure(figsize=(10, 5))

ax = sns.barplot(
    x=channel_summary.index,
    y=channel_summary["refund_rate"],
    color="#2563eb"
)

plt.title("Refund Transaction Rate by Sales Channel")
plt.xlabel("Sales Channel")
plt.ylabel("Refund Transactions (%)")
plt.ylim(0, channel_summary["refund_rate"].max() * 1.2)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f%%", padding=3)

plt.tight_layout()

plt.savefig(
    "charts/q4_channel_refunds.png",
    dpi=150, bbox_inches="tight"
)
plt.close()

# Interpretation: Resellers had the highest refund rate
# at 2.57%, while the box office had the lowest at 2.20%.
# The differences were small, so further investigation
# is needed before making changes to sales channels.


# 8. SAVE CLEAN DATA

df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone analysis completed.")
print("All four charts saved successfully.")
print("Clean dataset saved successfully.")



