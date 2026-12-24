# 📊 Customer Segmentation Using K-Means Clustering

## 📌 Project Overview

Customer Segmentation is a machine learning project that groups customers based on their demographics and purchasing behaviour using the **K-Means Clustering algorithm**.

The project analyses customer information such as age, annual income, number of orders, spending, and recency to identify different customer groups.

It uses silhouette scores to select an appropriate number of clusters and visualises the resulting customer segments.

The identified customer profiles help businesses understand customer behaviour and develop targeted marketing strategies.

## 🚀 Features

- **Customer Data Analysis:** Analyses customer demographics and buying behaviour.
- **Data Preprocessing:** Prepares customer data for clustering.
- **K-Means Clustering:** Groups similar customers into different clusters.
- **Optimal Cluster Selection:** Uses silhouette scores to identify a suitable number of clusters.
- **Customer Segmentation:** Identifies different customer groups.
- **Data Visualization:** Displays customer clusters using visual charts.
- **Business Insights:** Helps businesses understand customer purchasing patterns.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical calculations |
| Scikit-learn | K-Means clustering and silhouette score |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Jupyter Notebook | Development environment |

## 📂 Project Structure

```text
Customer-Segmentation/
│
├── customer_segmentation.ipynb
├── customer_data.csv
├── README.md
└── requirements.txt
```

## 📊 Customer Attributes

The project uses the following customer attributes:

| Attribute | Description |
|---|---|
| Age | Customer's age |
| Income | Customer's annual income |
| Orders | Number of orders placed |
| Spend | Total customer spending |
| Recency | Number of days since the last purchase |

## ⚙️ Machine Learning Algorithm

### K-Means Clustering

K-Means is an unsupervised machine learning algorithm that groups similar data points into clusters.

**Working Steps:**

1. Load the customer dataset.
2. Perform data cleaning and preprocessing.
3. Select relevant customer attributes.
4. Scale the numerical features.
5. Apply the K-Means clustering algorithm.
6. Calculate silhouette scores for different cluster counts.
7. Select the suitable number of clusters.
8. Visualise the customer groups.
9. Analyse the characteristics of each cluster.

## 📈 Customer Segments

The project identifies four types of customer profiles:

| Customer Segment | Description |
|---|---|
| High-Value Customers | Customers who spend more and contribute significant revenue. |
| Budget Customers | Customers who prefer lower spending. |
| Occasional Customers | Customers who purchase less frequently. |
| Lapsing Customers | Customers who have not purchased recently. |

## 📉 Model Evaluation

The **Silhouette Score** is used to evaluate the quality of customer clustering.

- A higher silhouette score indicates better-defined clusters.
- It helps compare different numbers of clusters.
- It helps identify a suitable cluster count.

## ⚙️ How to Run the Project

1. Download or clone the repository.
2. Install Python.
3. Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

4. Open Jupyter Notebook:

```bash
jupyter notebook
```

5. Open `customer_segmentation.ipynb`.
6. Run the notebook cells.
7. Explore the customer segments and visualisations.

## 💡 Business Applications

- Targeted marketing campaigns.
- Customer retention strategies.
- Identifying high-value customers.
- Personalised product recommendations.
- Improving customer engagement.
- Understanding customer purchasing behaviour.

## 🔮 Future Improvements

- Develop an interactive customer segmentation dashboard.
- Use additional customer behaviour features.
- Compare K-Means with other clustering algorithms.
- Build customer churn prediction models.
- Generate automated marketing recommendations.

## 🎯 Project Objective

The main objective of this project is to identify meaningful customer groups using machine learning.

By understanding customer demographics and purchasing behaviour, businesses can improve marketing strategies, increase customer retention, and make better business decisions.

## 👨‍💻 Author

**K. Devendra**

Project: Customer Segmentation Using K-Means Clustering

Domain: Data Analytics / Machine Learning
