import pandas as pd 
import sqlite3
from pathlib import Path
# Use relative path 
data_path = Path("D:\Desktop\Assaf Project\databases\online_retail_II.csv")
df = pd.read_csv(data_path) 
print(df.head())

# Data cleaning and preparation
df.columns = df.columns.str.replace(' ', '')
print(f"Columns found: {list(df.columns)}")
print(f"Rows before cleaning: {len(df)}")
# Convert to numeric, forcing errors to NaN
df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
df = df.dropna(subset=['CustomerID', 'Quantity', 'Price'])
df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]
print(f"Rows after cleaning: {len(df)}")

# Feature Engineering
df['TotalAmount'] = df['Quantity'] * df['Price']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

print("\nLoading data into local SQL database...")
conn = sqlite3.connect('crm.db') 
df.to_sql('transactions', conn, if_exists='replace', index=False)

# CREATE INDEXES FOR PERFORMANCE
print("Creating database indexes...")
cursor = conn.cursor()
cursor.execute("CREATE INDEX IF NOT EXISTS idx_customer_date ON transactions(CustomerID, InvoiceDate)")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_date ON transactions(InvoiceDate)")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_customer ON transactions(CustomerID)")
conn.commit()
print("Indexes created successfully!")
print("STARTING CRM ANALYSIS")


# ANALYSIS 1: WHALE ANALYSIS (Top 10 Spenders in Last Month)
print("\n📊 WHALE ANALYSIS - Top 10 Customers in Most Recent Month")

whale_query = """
SELECT 
    CustomerID,
    Country,
    SUM(TotalAmount) as TotalSpent,
    COUNT(DISTINCT Invoice) as NumOrders,
    MAX(DATE(InvoiceDate)) as LastPurchaseDate
FROM transactions
WHERE strftime('%Y-%m', InvoiceDate) = (
    SELECT strftime('%Y-%m', MAX(InvoiceDate)) FROM transactions
)
GROUP BY CustomerID, Country
ORDER BY TotalSpent DESC
LIMIT 10;
"""

whale_results = pd.read_sql_query(whale_query, conn)
print(whale_results.to_string(index=False))

# ANALYSIS 2: KEY BUSINESS METRICS
print("\n\n💰 KEY BUSINESS METRICS")

metrics_query = """
SELECT 
    COUNT(DISTINCT CustomerID) as TotalCustomers,
    COUNT(DISTINCT Invoice) as TotalOrders,
    ROUND(SUM(TotalAmount), 2) as TotalRevenue,
    ROUND(AVG(TotalAmount), 2) as AvgOrderValue,
    ROUND(SUM(TotalAmount) / COUNT(DISTINCT CustomerID), 2) as incomePerCustomer,
    DATE(MIN(InvoiceDate)) as FirstTransaction,
    DATE(MAX(InvoiceDate)) as LastTransaction
FROM transactions;
"""
metrics = pd.read_sql_query(metrics_query, conn)
print(metrics.to_string(index=False))

print("\n\n📊 CUSTOMER SPENDING - December 2011")

customer_spending_query = """
SELECT 
    CustomerID,
    Country,
    SUM(TotalAmount) as TotalSpent,
    COUNT(DISTINCT Invoice) as NumOrders,
    CASE 
        WHEN SUM(TotalAmount) >= 10000 THEN 'Whale C'
        WHEN SUM(TotalAmount) >= 2000 THEN 'Value C - Premium'
        WHEN SUM(TotalAmount) >= 500 THEN 'Value C - Regular'
        WHEN SUM(TotalAmount) >= 10 THEN 'Low C'
        ELSE 'Very Low'
    END as Segment
FROM transactions
WHERE strftime('%Y-%m', InvoiceDate) = '2011-12'
GROUP BY CustomerID, Country
ORDER BY TotalSpent DESC
"""
customer_spending = pd.read_sql_query(customer_spending_query, conn)
print(customer_spending.head(20).to_string(index=False))

print("\n\n📊 SEGMENT SUMMARY - December 2011")

segment_summary_query = """
SELECT 
    Segment,
    COUNT(*) as CustomerCount,
    SUM(TotalSpent) as TotalRevenue,
    AVG(TotalSpent) as AvgSpending
FROM (
    SELECT 
        CustomerID,
        Country,
        SUM(TotalAmount) as TotalSpent,
        COUNT(DISTINCT Invoice) as NumOrders,
        CASE 
            WHEN SUM(TotalAmount) >= 10000 THEN 'Whale C'
            WHEN SUM(TotalAmount) >= 2000 THEN 'Value C - Premium'
            WHEN SUM(TotalAmount) >= 500 THEN 'Value C - Regular'
            WHEN SUM(TotalAmount) >= 10 THEN 'Low C'
            ELSE 'Very Low'
        END as Segment
    FROM transactions
    WHERE strftime('%Y-%m', InvoiceDate) = '2011-12'
    GROUP BY CustomerID, Country
)
GROUP BY Segment
ORDER BY TotalRevenue DESC
"""
segment_summary = pd.read_sql_query(segment_summary_query, conn)
print(segment_summary.to_string(index=False))

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

print("\n Generating Pareto Chart... ")

custom_order = {'Whale C': 0, 'Value C - Premium': 1, 'Value C - Regular': 2, 'Low C': 3, 'Very Low': 4}
segment_summary['Rank'] = segment_summary['Segment'].map(custom_order)
segment_summary = segment_summary.sort_values('Rank')

fig, ax1 = plt.subplots(figsize=(12, 6))

color = 'tab:blue'
ax1.set_xlabel('Customer Segment', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Customers', color=color, fontsize=12, fontweight='bold')
bars = ax1.bar(segment_summary['Segment'], segment_summary['CustomerCount'], color=color, alpha=0.6)
ax1.tick_params(axis='y', labelcolor=color)
ax1.grid(axis='y', linestyle='--', alpha=0.5)

ax2 = ax1.twinx() 
color = 'tab:red'
ax2.set_ylabel('Total Revenue ($)', color=color, fontsize=12, fontweight='bold')
line = ax2.plot(segment_summary['Segment'], segment_summary['TotalRevenue'], color=color, marker='o', linewidth=3)
ax2.tick_params(axis='y', labelcolor=color)

ax2.yaxis.set_major_formatter(ticker.StrMethodFormatter('${x:,.0f}'))


plt.title('Pareto Analysis: Customer Count vs. Revenue', fontsize=16, fontweight='bold', pad=20)


for bar in bars:
    height = bar.get_height()
    ax1.annotate(f'{height}',
                 xy=(bar.get_x() + bar.get_width() / 2, height),
                 xytext=(0, 3), 
                 textcoords="offset points",
                 ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show() 

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import seaborn as sns

print("\n STARTING MACHINE LEARNING: K-MEANS CLUSTERING FOR CUSTOMER SEGMENTATION")
# PREPARE DATA FOR ML
ml_query = """
SELECT 
    CustomerID,
    CAST(julianday((SELECT MAX(InvoiceDate) FROM transactions)) - julianday(MAX(InvoiceDate)) AS Integer) as Recency,
    COUNT(DISTINCT Invoice) as Frequency,
    SUM(TotalAmount) as Monetary,
    CASE 
        WHEN SUM(TotalAmount) >= 10000 THEN 'Whale'
        WHEN SUM(TotalAmount) >= 2000 THEN 'Premium'
        WHEN SUM(TotalAmount) >= 500 THEN 'Regular'
        ELSE 'Low'
    END as Manual_Segment
FROM transactions
GROUP BY CustomerID
"""
df_ml = pd.read_sql_query(ml_query, conn)
df_ml = df_ml.dropna()

# UPGRADE 2: RFM SCORING AND SEGMENTATION
# UPGRADE 1: RFM SCORING
print("\n🔢 CALCULATING RFM SCORES (1-5 scale)...")

df_ml['R_Score'] = pd.qcut(df_ml['Recency'], q=5, labels=False, duplicates='drop') + 1
df_ml['R_Score'] = 6 - df_ml['R_Score']  # Reverse: lower recency = higher score

df_ml['F_Score'] = pd.qcut(df_ml['Frequency'], q=5, labels=False, duplicates='drop') + 1

df_ml['M_Score'] = pd.qcut(df_ml['Monetary'], q=5, labels=False, duplicates='drop') + 1

df_ml['RFM_Score'] = df_ml['R_Score'].astype(str) + df_ml['F_Score'].astype(str) + df_ml['M_Score'].astype(str)
def rfm_segment(row):
    r, f, m = int(row['R_Score']), int(row['F_Score']), int(row['M_Score'])
    
    if r >= 4 and f >= 4 and m >= 4:
        return 'Champions'
    elif r >= 4 and m >= 4:
        return 'Loyal Customers'
    elif r >= 4:
        return 'Promising'
    elif r <= 2 and f >= 3 and m >= 3:
        return 'At Risk'
    elif r <= 2 and f <= 2:
        return 'Lost'
    elif m >= 4:
        return 'Big Spenders'
    else:
        return 'Others'

df_ml['RFM_Segment'] = df_ml.apply(rfm_segment, axis=1)

print("\n📊 RFM SEGMENT DISTRIBUTION:")
rfm_distribution = df_ml['RFM_Segment'].value_counts()
print(rfm_distribution)

# K-MEANS CLUSTERING
print("\n🧠 TRAINING K-MEANS MODEL (4 Clusters)...")
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df_ml[['Recency', 'Frequency', 'Monetary']])

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_ml['Cluster_Label'] = kmeans.fit_predict(df_scaled)
print("✅ Model finished training. Clusters assigned.")

# UPGRADE 4: NAME THE CLUSTERS
print("\n INTERPRETING AI CLUSTERS...")

cluster_names = {}
for cluster_id in range(4):
    cluster_data = df_ml[df_ml['Cluster_Label'] == cluster_id]
    avg_r = cluster_data['Recency'].mean()
    avg_f = cluster_data['Frequency'].mean()
    avg_m = cluster_data['Monetary'].mean()
    
    if avg_r > 200:
        cluster_names[cluster_id] = 'Churned/Dormant'
    elif avg_f > 50 and avg_m > 50000:
        cluster_names[cluster_id] = 'Super Whales'
    elif avg_f > 15 and avg_m > 5000:
        cluster_names[cluster_id] = 'Loyal High-Value'
    elif avg_f < 5 and avg_m < 2000:
        cluster_names[cluster_id] = 'Average Active'
    else:
        cluster_names[cluster_id] = f'Cluster {cluster_id}'

df_ml['Cluster_Name'] = df_ml['Cluster_Label'].map(cluster_names)

cluster_summary = df_ml.groupby(['Cluster_Label', 'Cluster_Name'])[['Recency', 'Frequency', 'Monetary']].mean().round(2)
cluster_summary['Count'] = df_ml.groupby(['Cluster_Label', 'Cluster_Name']).size()
print("\n📈 AI Clusters Definition Summary:")
print(cluster_summary)

# COMPARISONS
comparison_manual = pd.crosstab(df_ml['Manual_Segment'], df_ml['Cluster_Label'])
print("\n🔍 Comparison: Manual Segments vs. AI Clusters")
print(comparison_manual)

comparison_rfm = pd.crosstab(df_ml['RFM_Segment'], df_ml['Cluster_Label'])
print("\n🔍 Comparison: RFM Segments vs. AI Clusters")
print(comparison_rfm)

# VISUALIZATIONS
# Heatmap: Manual vs AI
plt.figure(figsize=(10, 6))
sns.heatmap(comparison_manual, annot=True, fmt='d', cmap='Blues')
plt.title('Human vs. AI: Customer Segmentation Comparison', fontsize=14, fontweight='bold')
plt.xlabel('AI Cluster Label')
plt.ylabel('Manual Segment (Rule Based)')
plt.tight_layout()
plt.savefig('ml_vs_human_comparison.png')
print("✅ Comparison chart saved as 'ml_vs_human_comparison.png'")

# Heatmap: RFM vs AI
plt.figure(figsize=(12, 8))
sns.heatmap(comparison_rfm, annot=True, fmt='d', cmap='Greens')
plt.title('RFM Segments vs. AI Clusters', fontsize=14, fontweight='bold')
plt.xlabel('AI Cluster Label')
plt.ylabel('RFM Segment')
plt.tight_layout()
plt.savefig('rfm_vs_ai_comparison.png')
print("✅ RFM comparison chart saved as 'rfm_vs_ai_comparison.png'")

# UPGRADE 3: 3D VISUALIZATION
print("\n🎨 CREATING 3D CLUSTER VISUALIZATION...")
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

colors = ['red', 'blue', 'green', 'orange']
for cluster_id in range(4):
    cluster_data = df_ml[df_ml['Cluster_Label'] == cluster_id]
    ax.scatter(cluster_data['Recency'], 
               cluster_data['Frequency'], 
               cluster_data['Monetary'],
               c=colors[cluster_id],
               label=cluster_names[cluster_id],
               s=50, 
               alpha=0.6,
               edgecolors='black',
               linewidth=0.5)

ax.set_xlabel('Recency (Days)', fontsize=12, fontweight='bold', labelpad=10)
ax.set_ylabel('Frequency (Orders)', fontsize=12, fontweight='bold', labelpad=10)
ax.set_zlabel('Monetary ($)', fontsize=12, fontweight='bold', labelpad=10)
ax.set_title('K-Means Customer Clusters (3D RFM Space)', fontsize=16, fontweight='bold', pad=20)
ax.legend(loc='upper right', fontsize=10)

plt.tight_layout()
plt.savefig('3d_clusters.png', dpi=300)
plt.show()
print("✅ 3D visualization saved as '3d_clusters.png'")

# RFM SEGMENT VISUALIZATION
plt.figure(figsize=(12, 6))
rfm_counts = df_ml['RFM_Segment'].value_counts()
colors_rfm = plt.cm.viridis(range(len(rfm_counts)))
plt.bar(rfm_counts.index, rfm_counts.values, color=colors_rfm, edgecolor='black', linewidth=1.5)
plt.xlabel('RFM Segment', fontsize=12, fontweight='bold')
plt.ylabel('Number of Customers', fontsize=12, fontweight='bold')
plt.title('RFM Customer Segmentation Distribution', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)

for i, (segment, count) in enumerate(rfm_counts.items()):
    plt.text(i, count + 50, str(count), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('rfm_distribution.png')
plt.show()
print(" RFM distribution chart saved as 'rfm_distribution.png'")

conn.close()
print("\n ANALYSIS COMPLETE - All visualizations saved!")

print("ANALYSIS COMPLETE")
