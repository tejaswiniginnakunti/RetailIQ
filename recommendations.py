import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/retail_clean.csv")

# Keep only required columns
df = df[["InvoiceNo", "Description"]]

# Remove duplicate products within the same order
df = df.drop_duplicates()

# Create a shopping basket
basket = df.groupby(["InvoiceNo", "Description"]).size().unstack(fill_value=0)

# Convert values into 0 and 1
basket = basket.map(lambda x: 1 if x > 0 else 0)

print("\nSHOPPING BASKET:")
print(basket.head())

print("\nBASKET SHAPE:")
print(basket.shape)
from mlxtend.frequent_patterns import apriori, association_rules

# Find frequently purchased product combinations
frequent_items = apriori(
    basket.astype(bool),
    min_support=0.01,
    use_colnames=True
)

print("\nFREQUENT ITEMSETS:")
print(frequent_items.head(10))

print("\nTOTAL FREQUENT ITEMSETS:")
print(len(frequent_items))
# Generate association rules
rules = association_rules(
    frequent_items,
    metric="confidence",
    min_threshold=0.30
)

# Sort rules by lift
rules = rules.sort_values(
    by="lift",
    ascending=False
)

print("\nTOP PRODUCT ASSOCIATION RULES:")

print(
    rules[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ].head(10)
)

print("\nTOTAL ASSOCIATION RULES:")
print(len(rules))
# Function to recommend products
def recommend_products(product_name):

    # Find rules containing the selected product
    recommendations = rules[
        rules["antecedents"].apply(
            lambda x: product_name in x
        )
    ]

    # Sort by confidence
    recommendations = recommendations.sort_values(
        by="confidence",
        ascending=False
    )

    print("\nRECOMMENDATIONS FOR:", product_name)

    if recommendations.empty:
        print("No recommendations found.")
        return

    # Display recommended products
    for _, row in recommendations.head(5).iterrows():

        products = list(row["consequents"])

        for product in products:
            print(
                f"{product} | "
                f"Confidence: {row['confidence']:.2f} | "
                f"Lift: {row['lift']:.2f}"
            )


# Test the recommendation system
recommend_products("REGENCY TEA PLATE PINK")
# Save association rules
rules.to_csv(
    "data/processed/product_recommendations.csv",
    index=False
)

print("\nPRODUCT RECOMMENDATION RULES SAVED!")