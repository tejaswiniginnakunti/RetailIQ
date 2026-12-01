import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/retail_clean.csv")

# 1. Calculate total revenue
print("\nTOTAL REVENUE:")
print(df["TotalPrice"].sum())

# 2. Calculate total orders
print("\nTOTAL ORDERS:")
print(df["InvoiceNo"].nunique())

# 3. Calculate total customers
print("\nTOTAL CUSTOMERS:")
print(df["CustomerID"].nunique())

# 4. Calculate total products
print("\nTOTAL PRODUCTS:")
print(df["StockCode"].nunique())

# 5. Top 10 countries by revenue
print("\nTOP 10 COUNTRIES BY REVENUE:")
country_sales = df.groupby("Country")["TotalPrice"].sum()
print(country_sales.sort_values(ascending=False).head(10))

# 6. Top 10 best-selling products
print("\nTOP 10 BEST-SELLING PRODUCTS:")
product_sales = df.groupby("Description")["Quantity"].sum()
print(product_sales.sort_values(ascending=False).head(10))

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Revenue by country
plt.figure(figsize=(10, 6))

country_sales = df.groupby("Country")["TotalPrice"].sum()
top_countries = country_sales.sort_values(ascending=False).head(10)

sns.barplot(x=top_countries.values, y=top_countries.index)

plt.title("Top 10 Countries by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Country")
plt.tight_layout()
plt.show()


# 2. Top 10 best-selling products
plt.figure(figsize=(10, 6))

product_sales = df.groupby("Description")["Quantity"].sum()
top_products = product_sales.sort_values(ascending=False).head(10)

sns.barplot(x=top_products.values, y=top_products.index)

plt.title("Top 10 Best-Selling Products")
plt.xlabel("Quantity Sold")
plt.ylabel("Product")
plt.tight_layout()
plt.show()


# 3. Monthly revenue trend
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

monthly_sales = df.groupby("Month")["TotalPrice"].sum()

plt.figure(figsize=(12, 6))

sns.lineplot(x=monthly_sales.index, y=monthly_sales.values, marker="o")

plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()