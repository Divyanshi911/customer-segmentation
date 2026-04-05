# 🛍️ Customer Segmentation — ML Project

## 📌 Overview
An end-to-end machine learning project that segments customers
based on their spending behavior, income, and demographics
using clustering and classification models.

## 📂 Dataset
- Source: Kaggle — Customer Segmentation Dataset
- 2240 customers, 29 features

## 🔧 Tech Stack
- Python, Pandas, NumPy
- Scikit-Learn, Scipy
- Matplotlib, Seaborn

## 🚀 Project Steps
1. Data Loading & Exploration (EDA)
2. Data Preprocessing & Feature Engineering
3. Clustering Models — KMeans, Agglomerative, DBSCAN
4. PCA Visualization
5. Classification Models — Random Forest, KNN, SVM
6. Evaluation — Confusion Matrix, Feature Importance, Correlation Heatmap

## 📊 Models Used

### Clustering
| Model | Silhouette ↑ | Davies-Bouldin ↓ |
|-------|-------------|-----------------|
| KMeans (K=4) | 0.2389 | 1.4033 |
| Agglomerative | 0.2024 | 1.3126 |
| DBSCAN | -0.0965 | 1.3238 |

### Classification (on KMeans labels)
| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Random Forest |  0.9569   |  0.9569   |
| KNN | 0.8821 | 0.8811 |
| SVM | 0.9501 | 0.9503 |

## 🏷️ Customer Segments Found
| Cluster | Label |
|---------|-------|
| 0 | 👴 Older Loyal Shoppers |
| 1 | 💎 VIP High Spenders |
| 2 | 💤 Budget Customers |
| 3 | ⚡ Recently Active |

## ▶️ How to Run
pip install -r requirements.txt
python customer_segmentation.py
