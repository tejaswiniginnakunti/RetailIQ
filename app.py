
import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="RetailIQ",
    page_icon="📊",
    layout="wide"
)
# RETAILIQ LIGHT THEME

import plotly.io as pio

pio.templates.default = "plotly_white"

st.markdown("""
<style>
/* SIDEBAR VISIBILITY */

[data-testid="stSidebar"] {
    background-color: #111827 !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] * {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #CBD5E1 !important;
}

[data-testid="stSidebar"] hr {
    border-color: #374151 !important;
}
.stApp {
    background-color: #F4F7FB;
    color: #1E293B;
}

h1, h2, h3, h4, p, label {
    color: #1E293B !important;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #1D4ED8 !important;
}

[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
}
/* RECOMMENDATION BUTTON */

.stButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.stButton > button:hover {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
}

</style>

""", unsafe_allow_html=True)

# Dashboard title
st.title("RetailIQ")
st.subheader("Retail Customer Intelligence Dashboard")

st.write(
    "Analyze retail sales, understand customer behaviour "
    "and discover product recommendations."
)
# SIDEBAR DESIGN

with st.sidebar:
    st.title("📊 RetailIQ")
    st.caption("RETAIL CUSTOMER INTELLIGENCE")

    st.divider()

    st.markdown("### Navigation")
    st.markdown("📈 Sales Analytics")
    st.markdown("👥 Customer Intelligence")
    st.markdown("🛍️ Product Recommendations")

    st.divider()

    st.markdown("### Project Information")
    st.caption("Machine Learning powered retail analytics")
    st.caption("Python | Streamlit | Scikit-learn")

# Load datasets
df = pd.read_csv("data/processed/retail_clean.csv")
customers = pd.read_csv("data/processed/customer_segments.csv")
rules = pd.read_csv("data/processed/product_recommendations.csv")
import ast

def parse_frozenset(value):
    inside = value[len("frozenset("):-1]
    return ast.literal_eval(inside)

rules["antecedents"] = rules["antecedents"].apply(parse_frozenset)
rules["consequents"] = rules["consequents"].apply(parse_frozenset)

# Calculate business metrics
total_revenue = df["TotalPrice"].sum()
total_orders = df["InvoiceNo"].nunique()
total_customers = df["CustomerID"].nunique()
total_products = df["StockCode"].nunique()

# Display dashboard metrics
st.header("Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Revenue", f"£{total_revenue:,.2f}")
col2.metric("Total Orders", f"{total_orders:,}")
col3.metric("Total Customers", f"{total_customers:,}")
col4.metric("Total Products", f"{total_products:,}")

st.success("RetailIQ dashboard is running successfully!")

import plotly.express as px

st.divider()

st.header("Sales Analytics")

# Revenue by country
country_sales = (
    df.groupby("Country")["TotalPrice"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig_country = px.bar(
    country_sales,
    x="Country",
    y="TotalPrice",
    title="Top 10 Countries by Revenue",
    color="TotalPrice"
)

st.plotly_chart(fig_country, use_container_width=True)

# Monthly revenue trend
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_sales = (
    df.groupby("Month")["TotalPrice"]
    .sum()
    .reset_index()
)

fig_monthly = px.line(
    monthly_sales,
    x="Month",
    y="TotalPrice",
    title="Monthly Revenue Trend",
    markers=True
)

st.plotly_chart(fig_monthly, use_container_width=True)

# Top-selling products
product_sales = (
    df.groupby("Description")["Quantity"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

fig_products = px.bar(
    product_sales,
    x="Quantity",
    y="Description",
    orientation="h",
    title="Top 10 Best-Selling Products"
)

st.plotly_chart(fig_products, use_container_width=True)

st.divider()

st.header("Customer Intelligence")

# Count customers in each segment
segment_counts = (
    customers["CustomerSegment"]
    .value_counts()
    .reset_index()
)

segment_counts.columns = ["Customer Segment", "Customers"]

# Display customer segment chart
fig_segments = px.pie(
    segment_counts,
    names="Customer Segment",
    values="Customers",
    title="Customer Segmentation Distribution",
    hole=0.4
)

st.plotly_chart(fig_segments, use_container_width=True)

# Display average RFM values
st.subheader("Customer Behaviour Analysis")

cluster_summary = (
    customers.groupby("CustomerSegment")
    [["Recency", "Frequency", "Monetary"]]
    .mean()
    .round(2)
)

st.dataframe(cluster_summary, use_container_width=True)

st.divider()

st.header("Product Recommendation System")

st.write(
    "Enter a product name to discover other products "
    "frequently purchased alongside it."
)

# Get product names from the dataset
product_list = sorted(df["Description"].dropna().unique())

# Product selection
selected_product = st.selectbox(
    "Select a Product",
    product_list
)

if st.button("Get Recommendations"):

    # Find matching association rules
    recommendations = rules[
        rules["antecedents"].apply(
            lambda x: selected_product in x
        )
    ].copy()

    recommendations = recommendations.sort_values(
        by="confidence",
        ascending=False
    )

    if recommendations.empty:

        st.warning("No recommendations found for this product.")

    else:

        st.subheader("Recommended Products")

        for _, row in recommendations.head(5).iterrows():

            for product in row["consequents"]:

                st.success(
                    f"{product} | "
                    f"Confidence: {row['confidence']:.2%} | "
                    f"Lift: {row['lift']:.2f}"
                )
