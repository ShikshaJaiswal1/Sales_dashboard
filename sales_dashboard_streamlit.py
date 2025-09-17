
"""
Sales Analytics Dashboard (Streamlit)
Built with: Pandas, NumPy, Seaborn, Matplotlib, Streamlit
Features:
- Generates or accepts a CSV "Superstore-like" retail dataset
- Computes KPIs (Total Revenue, Unique Orders, AOV, Profit Margin)
- Interactive filters (date range, region, product/customer search)
- Visualizations:
  * Seaborn lineplot for Monthly Sales Trend
  * Seaborn barplots for Top Products and Top Customers
  * Matplotlib annotated KPI cards and Matplotlib heatmap for Region vs Month profit
- Export filtered data as CSV
Run: streamlit run sales_dashboard_streamlit.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from io import BytesIO

st.set_page_config(layout="wide", page_title="Sales Analytics Dashboard")

sns.set_style("whitegrid")

@st.cache_data
def generate_dummy_data(n_orders=5000, seed=42):
    np.random.seed(seed)
    import random
    random.seed(seed)
    start_date = datetime(2023,1,1)
    end_date = datetime(2024,12,31)
    date_range_days = (end_date - start_date).days
    order_dates = [start_date + pd.to_timedelta(int(np.random.rand()*date_range_days), unit='D') for _ in range(n_orders)]
    products = [f"Product {i}" for i in range(1,101)]
    customers = [f"Customer {i}" for i in range(1,501)]
    regions = ["East","West","Central","South"]
    data = {
        "order_id": [f"ORD{100000+i}" for i in range(n_orders)],
        "order_date": order_dates,
        "product": np.random.choice(products, size=n_orders),
        "customer": np.random.choice(customers, size=n_orders),
        "region": np.random.choice(regions, size=n_orders, p=[0.28,0.30,0.22,0.20]),
        "quantity": np.random.poisson(lam=2, size=n_orders) + 1
    }
    df = pd.DataFrame(data)
    base_price = {p: float(np.round(5 + 95*np.random.rand(),2)) for p in products}
    df['unit_price'] = df['product'].map(base_price)
    df['sales'] = (df['unit_price'] * df['quantity'] * (0.85 + 0.3*np.random.rand(n_orders))).round(2)
    df['profit_margin_pct'] = np.clip(10 + 35*np.random.rand(n_orders) - 0.05*df['unit_price'] + np.where(df['region']=="West",2,0), 2, 55)
    df['profit'] = (df['sales'] * df['profit_margin_pct'] / 100).round(2)
    df['order_date'] = pd.to_datetime(df['order_date'])
    df['order_month'] = df['order_date'].dt.to_period('M').dt.to_timestamp()
    return df

def compute_kpis(df):
    total_revenue = df['sales'].sum()
    total_orders = df['order_id'].nunique()
    average_order_value = (df.groupby('order_id')['sales'].sum()).mean()
    overall_profit_margin_pct = (df['profit'].sum() / df['sales'].sum() * 100) if df['sales'].sum()!=0 else 0
    return {
        "total_revenue": total_revenue,
        "total_orders": total_orders,
        "aov": average_order_value,
        "profit_margin_pct": overall_profit_margin_pct
    }

def plot_monthly_sales(df, ax=None):
    monthly = df.groupby('order_month').agg({'sales':'sum'}).sort_index().reset_index()
    if ax is None:
        fig, ax = plt.subplots(figsize=(10,4))
    sns.lineplot(data=monthly, x='order_month', y='sales', marker='o', ax=ax)
    ax.set_title("Monthly Sales Trend (Seaborn)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales ($)")
    # annotate last point with Matplotlib for clarity
    last_x = monthly['order_month'].iloc[-1]
    last_y = monthly['sales'].iloc[-1]
    ax.annotate(f"${last_y:,.0f}", xy=(last_x, last_y), xytext=(5,5), textcoords='offset points', fontsize=9, fontweight='bold')
    return ax.figure if ax else fig

def plot_top_n_bar(df, group_col, value_col='sales', top_n=10, title=None, ax=None):
    agg = df.groupby(group_col).agg({value_col:'sum'}).sort_values(value_col, ascending=False).head(top_n).reset_index()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(data=agg, x=value_col, y=group_col, palette='viridis', ax=ax)
    ax.set_title(title or f"Top {top_n} by {group_col}")
    ax.set_xlabel("Sales ($)")
    ax.set_ylabel(group_col.capitalize())
    return ax.figure

def plot_region_month_heatmap(df, ax=None):
    pivot = df.pivot_table(index='region', columns='order_month', values='profit', aggfunc='sum').fillna(0)
    # Use matplotlib's imshow for dashboard-style heatmap (with annotation)
    if ax is None:
        fig, ax = plt.subplots(figsize=(12,4))
    im = ax.imshow(pivot.values, aspect='auto', interpolation='nearest')
    # ticks
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([c.strftime('%Y-%m') for c in pivot.columns], rotation=45, ha='right')
    ax.set_title("Region vs Month Profit (Matplotlib heatmap)")
    # colorbar
    plt.colorbar(im, ax=ax, label='Profit ($)')
    return ax.figure

def to_csv_bytes(df):
    return df.to_csv(index=False).encode('utf-8')

# ---------------- STREAMLIT LAYOUT ----------------
st.title("📊 Sales Analytics Dashboard — Seaborn + Matplotlib")
st.markdown("Built an interactive sales analytics dashboard using Pandas, NumPy, Seaborn and Matplotlib. Filter the data and explore KPIs & charts.")

with st.sidebar:
    st.header("Data Controls")
    uploaded_file = st.file_uploader("Upload CSV (optional) — must contain columns: order_id, order_date, product, customer, region, quantity, unit_price, sales, profit, order_month", type=['csv'])
    if st.button("Generate dummy data"):
        uploaded_file = None
        df = generate_dummy_data()
        st.success("Generated demo dataset (5k rows)")
    if uploaded_file is None:
        if 'df' not in locals():
            df = generate_dummy_data()
    else:
        df = pd.read_csv(uploaded_file, parse_dates=['order_date'], infer_datetime_format=True)
        # Ensure order_month exists
        if 'order_month' not in df.columns:
            df['order_month'] = pd.to_datetime(df['order_date']).dt.to_period('M').dt.to_timestamp()

    min_date = df['order_date'].min()
    max_date = df['order_date'].max()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    regions = st.multiselect("Region", options=list(df['region'].unique()), default=list(df['region'].unique()))
    product_search = st.text_input("Product contains (leave blank for all)")
    customer_search = st.text_input("Customer contains (leave blank for all)")
    top_n = st.slider("Top N for bar charts", min_value=5, max_value=20, value=10)

# Filter data based on sidebar selections
start_date, end_date = date_range
mask = (df['order_date'] >= pd.to_datetime(start_date)) & (df['order_date'] <= pd.to_datetime(end_date))
mask &= df['region'].isin(regions)
if product_search.strip():
    mask &= df['product'].str.contains(product_search.strip(), case=False, na=False)
if customer_search.strip():
    mask &= df['customer'].str.contains(customer_search.strip(), case=False, na=False)
df_filtered = df.loc[mask].copy()

# KPIs
kpis = compute_kpis(df_filtered)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total Revenue", f"${kpis['total_revenue']:,.2f}")
kpi2.metric("Unique Orders", f"{int(kpis['total_orders'])}")
kpi3.metric("Avg Order Value (AOV)", f"${kpis['aov']:,.2f}")
kpi4.metric("Overall Profit Margin (%)", f"{kpis['profit_margin_pct']:.2f}%")

# Additional stats
with st.expander("Show KPI table"):
    st.write(pd.DataFrame([{
        "Total Revenue": kpis['total_revenue'],
        "Unique Orders": kpis['total_orders'],
        "AOV": kpis['aov'],
        "Profit Margin (%)": kpis['profit_margin_pct']
    }]))

# Main charts area
st.subheader("Visual Analysis")
col1, col2 = st.columns([2,1])

with col1:
    fig1 = plot_monthly_sales(df_filtered)
    st.pyplot(fig1)

    fig2 = plot_top_n_bar(df_filtered, group_col='product', top_n=top_n, title=f"Top {top_n} Products by Sales (Seaborn)")
    st.pyplot(fig2)

with col2:
    fig3 = plot_top_n_bar(df_filtered, group_col='customer', top_n=top_n, title=f"Top {top_n} Customers by Sales (Seaborn)")
    st.pyplot(fig3)

st.subheader("Regional Profit Heatmap (Matplotlib)")
fig4 = plot_region_month_heatmap(df_filtered)
st.pyplot(fig4)

# Data table and export
with st.expander("Filtered data (first 200 rows)"):
    st.dataframe(df_filtered.head(200))

csv_bytes = to_csv_bytes(df_filtered)
st.download_button("Download filtered data as CSV", data=csv_bytes, file_name="sales_filtered.csv", mime="text/csv")

st.markdown("---")
st.markdown("### How this project maps to your resume highlight")
st.markdown("> Built an interactive sales analytics dashboard using Pandas, NumPy, Seaborn, and Matplotlib to analyze KPIs and customer trends.")

