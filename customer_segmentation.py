import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/retail_clean.csv")

# Convert InvoiceDate into datetime format
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Set the reference date
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

# Calculate RFM values
rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (reference_date - x.max()).days,
    "InvoiceNo": "nunique",
    "TotalPrice": "sum"
})

# Rename columns
rfm.columns = ["Recency", "Frequency", "Monetary"]

# Display results
print("\nCUSTOMER RFM ANALYSIS:")
print(rfm.head())

print("\nTOTAL CUSTOMERS ANALYSED:")
print(len(rfm))
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Select RFM features
features = rfm[["Recency", "Frequency", "Monetary"]]

# Scale the data
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(features)

print("\nDATA SCALING COMPLETED!")

# Apply K-Means clustering
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)

rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

print("\nCUSTOMER CLUSTERS:")
print(rfm.head(10))

print("\nCUSTOMER COUNT IN EACH CLUSTER:")
print(rfm["Cluster"].value_counts().sort_index())
# Analyse each customer cluster
cluster_analysis = rfm.groupby("Cluster").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean"
}).round(2)

print("\nCLUSTER ANALYSIS:")
print(cluster_analysis)
# Assign names to customer clusters
cluster_names = {
    0: "Regular Customers",
    1: "At-Risk Customers",
    2: "VIP Customers",
    3: "Loyal Customers"
}

# Create a new column with customer segment names
rfm["CustomerSegment"] = rfm["Cluster"].map(cluster_names)

print("\nCUSTOMER SEGMENT DETAILS:")
print(rfm[["Recency", "Frequency", "Monetary", "CustomerSegment"]].head(10))

# Save customer segmentation results
rfm.to_csv("data/processed/customer_segments.csv")

print("\nCustomer segmentation saved successfully!")
import matplotlib.pyplot as plt
import seaborn as sns

# Count customers in each segment
segment_counts = rfm["CustomerSegment"].value_counts()

# Create bar chart
plt.figure(figsize=(9, 5))

sns.barplot(
    x=segment_counts.index,
    y=segment_counts.values
)

plt.title("Customer Segmentation Analysis")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=20)

plt.tight_layout()
plt.show()