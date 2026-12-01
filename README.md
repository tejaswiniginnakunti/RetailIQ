# RetailIQ – Retail Customer Intelligence

An interactive Data Science and Machine Learning platform that analyzes retail transactions, identifies customer segments, and generates product recommendations.

## Overview

RetailIQ transforms raw retail transaction data into meaningful business insights. It uses customer segmentation and market basket analysis to understand purchasing behaviour and support data-driven business decisions.

## Key Features

### 1. Sales Analytics
- Total revenue, orders, customers and products.
- Revenue analysis by country.
- Monthly sales trends.
- Top-selling product analysis.

### 2. Customer Segmentation
- RFM (Recency, Frequency, Monetary) analysis.
- K-Means clustering algorithm.
- Identification of VIP, Loyal, Regular and At-Risk customers.
- Customer behaviour analysis.

### 3. Product Recommendation System
- Market Basket Analysis using the Apriori algorithm.
- Association rule mining.
- Product recommendations based on purchasing patterns.
- Confidence and Lift metrics.

### 4. Interactive Dashboard
- Built using Streamlit.
- Interactive charts using Plotly.
- Business performance metrics.
- Product selection and recommendation interface.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | K-Means clustering |
| MLxtend | Apriori algorithm |
| Plotly | Interactive charts |
| Streamlit | Dashboard development |

## Dataset

**Online Retail Dataset – UCI Machine Learning Repository**

The dataset contains transactional records from a UK-based online retail business.

Dataset source: https://archive.ics.uci.edu/dataset/352/online+retail

## Project Structure

```text
RetailIQ/
│
├── data/
│   ├── raw/
│   │   └── Online Retail.xlsx
│   │
│   └── processed/
│       ├── retail_clean.csv
│       ├── customer_segments.csv
│       └── product_recommendations.csv
│
├── app.py
├── main.py
├── customer_segmentation.py
├── recommendations.py
├── README.md
└── requirements.txt
```

## Installation and Execution

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate to the project folder:

```bash
cd RetailIQ
```

3. Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Launch the dashboard:

```bash
python -m streamlit run app.py
```

## Key Project Results

- 397,884 cleaned transactions.
- 4,338 unique customers analyzed.
- 4 customer segments identified using K-Means.
- 973 frequent itemsets discovered.
- 612 association rules generated.

## Learning Outcomes

- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- RFM-based customer analytics.
- Unsupervised Machine Learning.
- Market Basket Analysis.
- Interactive dashboard development.

## Author

Developed as a Data Science and Machine Learning project.