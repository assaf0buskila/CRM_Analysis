# 🎯 Customer Segmentation & CRM Analysis System

An end-to-end data analytics project that combines **business intelligence**, **RFM analysis**, and **machine learning** to segment customers and derive actionable insights from e-commerce transaction data.

## 📊 Project Overview

This project analyzes over **500,000 transactions** from an online retail dataset spanning 2 years (2010-2011). It implements multiple segmentation strategies to identify high-value customers, at-risk accounts, and growth opportunities.

### Key Features

- **Automated Data Pipeline**: ETL process with data cleaning, validation, and SQL database creation
- **RFM Analysis**: Industry-standard Recency, Frequency, Monetary scoring system
- **Rule-Based Segmentation**: Manual customer categorization using business logic
- **Machine Learning Clustering**: K-Means unsupervised learning to discover natural customer segments
- **Comparative Analysis**: Side-by-side comparison of human intuition vs AI-driven insights
- **Professional Visualizations**: 3D cluster plots, Pareto charts, heatmaps, and distribution analysis

## 🛠️ Tech Stack

- **Python 3**
- **Pandas** - Data manipulation and analysis
- **SQLite** - Database management with optimized indexes
- **Scikit-learn** - Machine learning (K-Means, StandardScaler)
- **Matplotlib & Seaborn** - Data visualization
- **NumPy** - Numerical computing

## 📁 Project Structure

```
├── customerPro.py          # Main analysis script
├── crm.db                  # SQLite database (generated)
├── online_retail_II.csv    # Raw dataset
├── ml_vs_human_comparison.png
├── rfm_vs_ai_comparison.png
├── 3d_clusters.png
├── rfm_distribution.png
└── README.md
```

## Installation & Setup

### Prerequisites

```bash
pip install pandas matplotlib scikit-learn seaborn
```

Or with Anaconda:

```bash
conda install pandas matplotlib scikit-learn seaborn
```

### Dataset

Download the **Online Retail II** dataset from:
- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- [Kaggle](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci)

Place the CSV file in your project directory and update the path in `customerPro.py`.

## 💻 Usage

Run the main script:

```bash
python customerPro.py
```

The script will:
1. Load and clean the data (397k valid transactions from 541k total)
2. Create an optimized SQLite database
3. Perform multiple analyses (Whale, Metrics, Segmentation)
4. Train K-Means model and generate RFM scores
5. Create and save 4 professional visualizations

## 📈 Analysis Results

### Business Metrics
- **4,338 customers** analyzed
- **$8.9M total revenue** over 2 years
- **$2,054 average revenue per customer**
- **18,532 total orders** processed

### Customer Segments Identified

#### RFM-Based Segments:
- **Champions**: High recency, frequency, and monetary scores
- **Loyal Customers**: Regular buyers with strong engagement
- **At Risk**: Previously valuable customers showing decline
- **Lost**: ex-customers requiring re-engagement
- **Promising**: New customers with growth potential

#### AI-Discovered Clusters:
- **Cluster 0**: ex-customers (248 days avg recency, 1,061 customers)
- **Cluster 1**: Loyal High-Value (15 days recency, $12k spending, 211 customers)
- **Cluster 2**: Super Whales (7 days recency, $127k spending, 13 VIP customers)
- **Cluster 3**: Average Active (43 days recency, $1.3k spending, 3,053 customers)

## 🎨 Visualizations

### 1. Pareto Analysis
Customer count vs revenue by segment - demonstrates the 80/20 principle

### 2. 3D Cluster Visualization
Interactive 3D scatter plot showing customers in RFM space

### 3. Heatmaps
- Manual segmentation vs AI clusters
- RFM segments vs AI clusters

### 4. RFM Distribution
Bar chart showing customer distribution across RFM categories

## 🔍 Key Insights

1. **24% of customers are ex-customers** (Cluster 0) - prime targets for re-engagement campaigns
2. **Only 13 "Super Whale" customers** generate massive revenue - require VIP treatment
3. **70% are "Average Active"** customers - the bread and butter, need nurturing
4. **AI clustering revealed patterns** that pure monetary-based segmentation missed
5. **Recency matters as much as spending** - recent low-spenders are more valuable than dormant high-spenders

## 🎯 Business Applications

- **Marketing**: Targeted campaigns for each segment
- **Sales**: Prioritize high-value and at-risk customers
- **Product**: Understand buying patterns by segment
- **Strategy**: Allocate resources based on customer value
- **Retention**: Identify churn risk before it's too late

## 📊 Model Performance

- **K-Means Clustering**: 4 distinct customer groups identified
- **Standardized Features**: Ensures equal weight for R, F, M dimensions
- **Validated Results**: Cross-comparison with manual and RFM segmentation

## 🔮 Future Enhancements

- [ ] Predictive churn modeling with classification algorithms
- [ ] Customer Lifetime Value (CLV) prediction
- [ ] Time-series analysis for seasonality detection
- [ ] Product recommendation engine
- [ ] Interactive dashboard with Streamlit/Dash
- [ ] Real-time scoring API

## 📝 License

This project uses the **Online Retail II** dataset from UCI Machine Learning Repository, which is available for research purposes.

## 👤 Author

**Assaf buskila :)**

Connect with me on [LinkedIn] https://www.linkedin.com/in/assaf-buskila-11ab7a347/

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the dataset
- Scikit-learn documentation and community
- RFM segmentation methodology from marketing analytics best practices

---

⭐ **If you found this project useful, please consider giving it a star!**