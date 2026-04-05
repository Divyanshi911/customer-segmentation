# =============================================================================
# CUSTOMER SEGMENTATION - Complete ML Project
# Dataset: customer_segmentation.csv (2240 rows, 29 columns)
# =============================================================================
 
# ── IMPORTS ──────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage

from sklearn.decomposition import PCA

df = pd.read_csv("customer_segmentation.csv")

# print(df.shape)
# print()
# print(df.describe())
# print()
# print(df.head())
# print()
# print(df.columns.to_list())
# print()
# print(df.dtypes)
# print()
# print(df.isnull().sum())
# print()
# print(df.duplicated().sum())
# print()


spend_cols = ['MntWines', 'MntFruits', 'MntMeatProducts',
              'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']

df['TotalSpend'] = df[spend_cols].sum(axis=1)

df['Age'] = 2025 - df['Year_Birth']

# # --- Plot 1: Age Distribution ---
# plt.figure(figsize=(8, 5))
# plt.hist(df['Age'], bins=25, color='steelblue', edgecolor='black')
# plt.title("Age Distribution")
# plt.xlabel("Age")
# plt.ylabel("Count")
# plt.show()

# # --- Plot 1: Income Distribution ---
# plt.figure(figsize=(8, 5))
# plt.hist(df['Income'], bins=25, color='coral', edgecolor='black')
# plt.title("Income Distribution")
# plt.xlabel("Income")
# plt.ylabel("Count")
# plt.show()


# # --- Plot 3: Total Spend Distribution ---
# plt.figure(figsize=(8, 5))
# plt.hist(df['TotalSpend'], bins=25, color='mediumseagreen', edgecolor='black')
# plt.title("Total Spending Distribution")
# plt.xlabel("Total Spend")
# plt.ylabel("Count")
# plt.show()

# # --- Plot 4: Education Counts ---
# plt.figure(figsize=(8, 5))
# df['Education'].value_counts().plot(kind='bar', color='orchid', edgecolor='black')
# plt.title("Education Level")
# plt.xlabel("Education")
# plt.ylabel("Count")
# plt.xticks(rotation=20)
# plt.show()

# # --- Plot 5: Marital Status Counts ---
# plt.figure(figsize=(8, 5))
# df['Marital_Status'].value_counts().plot(kind='bar', color='lightskyblue', edgecolor='black')
# plt.title("Marital Status")
# plt.xlabel("Marital Status")
# plt.ylabel("Count")
# plt.xticks(rotation=20)
# plt.show()

# --- Plot 6: Income vs Total Spend scatter ---
# plt.figure(figsize=(8, 5))
# plt.scatter(df['Income'], df['TotalSpend'], alpha=0.4, color='darkorange', s=15)
# plt.title("Income vs Total Spend")
# plt.xlabel("Income")
# plt.ylabel("Total Spend")
# plt.show()

df_plot =df[df['Income'] < 200000].dropna(subset=['Income'])

plt.figure(figsize=(10,6))

scatter = plt.scatter(df_plot['Income'],df_plot['TotalSpend'],alpha=0.5,c=df_plot['TotalSpend'],cmap='YlOrRd',             # yellow → red gradient
            s=20,
            edgecolors='none')

plt.colorbar(scatter, label='TotalSpend')
plt.title('Income vs TotalSpend ', fontsize=16, fontweight='bold')
plt.xlabel("Annual Income", fontsize=13)
plt.ylabel('Total Spend', fontsize=13)

z = np.polyfit(df_plot['Income'].dropna(), df_plot['TotalSpend'], 1)
p = np.poly1d(z)
x_line = np.linspace(df_plot['Income'].min(), df_plot['Income'].max(), 100)
plt.plot(x_line, p(x_line), color='steelblue', linewidth=2,
         linestyle='--', label='Trend Line')

plt.legend()
plt.tight_layout()
plt.savefig("income_vs_spend_improved.png", dpi=150)
plt.show()

# --- Also print how many outliers we removed ---
removed = len(df) - len(df_plot)
print(f"Outliers removed for plot: {removed} customers with Income > 200,000")

# --dropping useless cols--

df.drop(columns=['ID', 'Z_CostContact', 'Z_Revenue', 'Dt_Customer'],inplace=True)
print("Shape : ",df.shape)

#------creating useful columns---------

df['Age'] = 2026 - df['Year_Birth']
df['TotalSpend'] = df[spend_cols].sum(axis=1)
df['TotalPurchases'] = (df['NumDealsPurchases'] + df['NumWebPurchases'] +
                        df['NumCatalogPurchases'] + df['NumStorePurchases'])
df['TotalAcceptedCmp'] = (df['AcceptedCmp1'] + df['AcceptedCmp2'] +
                          df['AcceptedCmp3'] + df['AcceptedCmp4'] +
                          df['AcceptedCmp5'])
df['HasChild'] = (df['Kidhome'] + df['Teenhome']).apply (lambda x : 1 if x>0  else 0)

df.drop(columns=['Year_Birth'],inplace=True)

print("   New columns added: Age, TotalSpend, TotalPurchases, TotalAcceptedCmp, HasChild")

# ----------Handling Missing values --------------
df['Income'] = pd.to_numeric(df['Income'], errors='coerce')  # fix type
print(f"   Missing Income before fill: {df['Income'].isnull().sum()}")
df['Income'].fillna(df['Income'].median(), inplace=True)
print(f"   Missing Income after fill : {df['Income'].isnull().sum()}")

#------------Removing outliers -----------------
before = len(df)
df = df[df['Income'] < 200000]
df = df[df['Age'] < 100]
print(f"\n Removed {before - len(df)} outlier rows")
print(f"   Shape now: {df.shape}")

#---------------Encoding Categorical values ----------------
print(f"\n   Education values    : {df['Education'].unique()}")
print(f"   Marital_Status values: {df['Marital_Status'].unique()}")

print(f"   Rows before cleaning Marital_Status: {len(df)}")
df = df[~df['Marital_Status'].isin(['Absurd', 'YOLO', 'Alone'])]
print(f"   Rows after  cleaning Marital_Status: {len(df)}")

le_edu = LabelEncoder()
le_mar = LabelEncoder()

df['Education'] = le_edu.fit_transform(df['Education'])
df['Marital_Status'] = le_mar.fit_transform(df['Marital_Status'])
print(f"   Education mapping    : {dict(zip(le_edu.classes_, le_edu.transform(le_edu.classes_)))}")
print(f"   Marital_Status mapping: {dict(zip(le_mar.classes_, le_mar.transform(le_mar.classes_)))}")

# ── 6. FINAL CHECK ───────────────────────────────────────────────
print(f"\n Final Shape: {df.shape}")
print(f"   Missing values: {df.isnull().sum().sum()}")
print(f"\nFirst 3 rows of clean data:")
print(df.head(3))

#-------------select feature and scale --------------
cluster_features = ['Income', 'TotalSpend', 'Age', 'TotalPurchases', 'Recency', 'TotalAcceptedCmp']

X = df[cluster_features].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f" Data scaled | Shape: {X_scaled.shape}")

#------------------elbow and silhouette------------------
print("\nK  | WCSS        | Silhouette")
print("-" * 35)
wcss       = []
sil_scores = []

for k in range(2,11):
    km = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    km.fit(X_scaled)
    w = km.inertia_
    s = silhouette_score(X_scaled, km.labels_)
    wcss.append(w)
    sil_scores.append(s)
    print(f"K={k} | {w:10.0f}  | {s:.4f}")

#-----------------------------plotting----------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(range(2, 11), wcss, marker='o', color='royalblue', linewidth=2, markersize=8)
axes[0].set_title("Elbow Method", fontsize=14, fontweight='bold')
axes[0].set_xlabel("K"); axes[0].set_ylabel("WCSS")
axes[0].grid(True, linestyle='--', alpha=0.5)

axes[1].plot(range(2, 11), sil_scores, marker='s', color='darkorange', linewidth=2, markersize=8)
axes[1].set_title("Silhouette Score", fontsize=14, fontweight='bold')
axes[1].set_xlabel("K"); axes[1].set_ylabel("Silhouette Score")
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig("elbow_silhouette.png", dpi=150)
plt.show()

#after careful consideration choosing K=4
K=4
print("=" * 45)
print("MODEL 1: K-MEANS")
print("=" * 45)

kmeans = KMeans(n_clusters=K, init='k-means++', random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)
df['KMeans_Cluster'] = kmeans_labels

km_sil = silhouette_score(X_scaled,kmeans_labels)
km_db = davies_bouldin_score(X_scaled,kmeans_labels)
print(f"Silhouette Score : {km_sil:.4f}  (higher is better)")
print(f"Davies-Bouldin   : {km_db:.4f}  (lower is better)")
print(f"Cluster sizes    : {dict(pd.Series(kmeans_labels).value_counts().sort_index())}")

#---------------Agglomerative Clustering ----------------

print("\n" + "=" * 45)
print("MODEL 2: AGGLOMERATIVE CLUSTERING")
print("=" * 45)

agglo = AgglomerativeClustering(n_clusters=K, linkage="ward")
agglo_labels = agglo.fit_predict(X_scaled)
df['Agglo_Cluster'] = agglo_labels

ag_sil = silhouette_score(X_scaled, agglo_labels)
ag_db  = davies_bouldin_score(X_scaled, agglo_labels)
print(f"Silhouette Score : {ag_sil:.4f}")
print(f"Davies-Bouldin   : {ag_db:.4f}")
print(f"Cluster sizes    : {dict(pd.Series(agglo_labels).value_counts().sort_index())}")

# Dendrogram (on 200 sample subset — full data is too slow)
print("\nGenerating Dendrogram...")
sample_idx = np.random.choice(len(X_scaled), size=200, replace=False)
linked = linkage(X_scaled[sample_idx], method='ward')
plt.figure(figsize=(12, 5))
dendrogram(linked, truncate_mode='level', p=5, color_threshold=10)
plt.title("Dendrogram — Agglomerative Clustering", fontsize=14, fontweight='bold')
plt.xlabel("Samples")
plt.ylabel("Distance")
plt.tight_layout()
plt.savefig("dendrogram.png", dpi=150)
plt.show()
print(" Dendrogram saved → dendrogram.png")

#-----------------------DCSCAN---------------------

print("\n" + "=" * 45)
print("MODEL 3: DBSCAN")
print("=" * 45)
dbscan = DBSCAN(eps=0.8, min_samples=10)
dbscan_labels = dbscan.fit_predict(X_scaled)
df['DBSCAN_Cluster'] = dbscan_labels

n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
n_noise    = (dbscan_labels == -1).sum()
print(f"Clusters found   : {n_clusters}")
print(f"Noise points (-1): {n_noise}")

if n_clusters > 1:
    mask   = dbscan_labels != -1
    db_sil = silhouette_score(X_scaled[mask], dbscan_labels[mask])
    db_db  = davies_bouldin_score(X_scaled[mask], dbscan_labels[mask])
    print(f"Silhouette Score : {db_sil:.4f}")
    print(f"Davies-Bouldin   : {db_db:.4f}")
else:
    db_sil, db_db = 0, 999
    print("  DBSCAN couldn't form enough clusters with these settings")


#--------------comparison ----------------------
print("\n" + "=" * 45)
print(" CLUSTERING MODEL COMPARISON")
print("=" * 45)
print(f"{'Model':<25} {'Silhouette ':<16} {'Davies-Bouldin '}")
print("-" * 55)
print(f"{'KMeans':<25} {km_sil:<16.4f} {km_db:.4f}")
print(f"{'Agglomerative':<25} {ag_sil:<16.4f} {ag_db:.4f}")
if n_clusters > 1:
    print(f"{'DBSCAN':<25} {db_sil:<16.4f} {db_db:.4f}")
else:
    print(f"{'DBSCAN':<25} {'N/A':<16} N/A")


pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

var1  = pca.explained_variance_ratio_[0] * 100
var2  = pca.explained_variance_ratio_[1] * 100
total = var1 + var2
print(f"PCA Component 1 explains: {var1:.1f}% of variance")
print(f"PCA Component 2 explains: {var2:.1f}% of variance")
print(f"Total variance captured : {total:.1f}%")

# ── PLOT ALL 3 SIDE BY SIDE ───────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Clustering Comparison (PCA 2D View)", fontsize=16, fontweight='bold')

colors  = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']

# --- Plot 1: KMeans ---
for i in range(K):
    mask = kmeans_labels == i
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=colors[i], label=f'Cluster {i}',
                    alpha=0.6, s=25, edgecolors='none')
axes[0].set_title(f"K-Means (K=4)\nSilhouette: 0.2389", fontweight='bold', fontsize=12)
axes[0].set_xlabel(f"PCA 1 ({var1:.1f}% variance)")
axes[0].set_ylabel(f"PCA 2 ({var2:.1f}% variance)")
axes[0].legend(fontsize=9)

# --- Plot 2: Agglomerative ---
for i in range(K):
    mask = agglo_labels == i
    axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=colors[i], label=f'Cluster {i}',
                    alpha=0.6, s=25, edgecolors='none')
axes[1].set_title(f"Agglomerative (K=4)\nSilhouette: 0.2024", fontweight='bold', fontsize=12)
axes[1].set_xlabel(f"PCA 1 ({var1:.1f}% variance)")
axes[1].set_ylabel(f"PCA 2 ({var2:.1f}% variance)")
axes[1].legend(fontsize=9)

# --- Plot 3: DBSCAN ---
unique_labels = sorted(set(dbscan_labels))
for i, lbl in enumerate(unique_labels):
    mask  = dbscan_labels == lbl
    color = 'black' if lbl == -1 else colors[i % len(colors)]
    name  = ' Noise' if lbl == -1 else f'Cluster {lbl}'
    axes[2].scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=color, label=name,
                    alpha=0.4 if lbl == -1 else 0.6,
                    s=10 if lbl == -1 else 25,
                    edgecolors='none')
axes[2].set_title(f"DBSCAN\nSilhouette: -0.0965", fontweight='bold', fontsize=12)
axes[2].set_xlabel(f"PCA 1 ({var1:.1f}% variance)")
axes[2].set_ylabel(f"PCA 2 ({var2:.1f}% variance)")
axes[2].legend(fontsize=9)

plt.tight_layout()
plt.savefig("pca_clusters.png", dpi=150)
plt.show()
print(" PCA plot saved → pca_clusters.png")

#-----------PCA captured 45.9% + 17.1% = 63% of total variance — meaning this 2D view shows about 63% of the real picture.-------------

# ── PROFILE: what does each cluster look like? ────────────────────
df['Cluster'] = kmeans.fit_predict(X_scaled)
profile = df.groupby('Cluster')[
    ['Income', 'TotalSpend', 'Age',
     'TotalPurchases', 'Recency', 'TotalAcceptedCmp', 'HasChild']
].mean().round(1)

profile['Size'] = df['Cluster'].value_counts().sort_index()

print("=" * 70)
print("CLUSTER PROFILES")
print("=" * 70)
print(profile.to_string())

# ── AUTO LABEL each cluster ───────────────────────────────────────
print("\n" + "=" * 70)
print("BUSINESS LABELS")
print("=" * 70)

labels = {}
for cluster in range(4):
    inc = profile.loc[cluster, 'Income']
    spd = profile.loc[cluster, 'TotalSpend']
    age = profile.loc[cluster, 'Age']
    kid = profile.loc[cluster, 'HasChild']

    if inc > 60000 and spd > 1000:
        label = " High Income, High Spender"
    elif inc > 60000 and spd <= 1000:
        label = " High Income, Low Spender"
    elif inc <= 60000 and spd > 1000:
        label = "  Mid Income, High Spender"
    else:
        label = " Low Income, Low Spender"

    labels[cluster] = label
    print(f"Cluster {cluster}: {label}")
    print(f"   Income: {inc:,.0f} | Spend: {spd:.0f} | Age: {age:.0f} | HasChild: {kid:.2f} | Size: {int(profile.loc[cluster, 'Size'])}")

# ── SPENDING BREAKDOWN per cluster ───────────────────────────────
spend_profile = df.groupby('Cluster')[spend_cols].mean().round(1)

spend_profile.plot(kind='bar', figsize=(12, 6),
                   colormap='tab10', edgecolor='black')
plt.title("Average Spending by Category per Cluster",
          fontsize=14, fontweight='bold')
plt.xlabel("Cluster")
plt.ylabel("Avg Spend (€)")
plt.xticks(rotation=0)
plt.legend(loc='upper right', fontsize=9)
plt.tight_layout()
plt.savefig("spend_by_cluster.png", dpi=150)
plt.show()
print("\n Spend breakdown saved → spend_by_cluster.png")

# ── RADAR CHART: cluster personality ─────────────────────────────

features_radar = ['Income', 'TotalSpend', 'Age',
                  'TotalPurchases', 'Recency', 'TotalAcceptedCmp']

# Normalize 0-1 for radar
radar_data = profile[features_radar].copy()
radar_data = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min())

angles = np.linspace(0, 2 * np.pi, len(features_radar), endpoint=False).tolist()
angles += angles[:1]  # close the circle

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
colors_radar = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']

for i in range(4):
    values = radar_data.loc[i].tolist()
    values += values[:1]
    ax.plot(angles, values, color=colors_radar[i], linewidth=2, label=f'Cluster {i}')
    ax.fill(angles, values, color=colors_radar[i], alpha=0.1)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(features_radar, fontsize=11)
ax.set_title("Cluster Personality Radar Chart",
             fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
plt.savefig("radar_chart.png", dpi=150)
plt.show()
print(" Radar chart saved → radar_chart.png")

#------------------------Features (X) = Income, Age, TotalSpend, etc.----------------------------
#----------------------------Target  (y)  = Cluster number (0, 1, 2, 3)---------------------------

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score,classification_report

#-------------------------cluster first (get y lables)----------------------------------------------
X_cluster = StandardScaler().fit_transform(df[cluster_features].values)
df['Cluster'] = kmeans.fit_predict(X_cluster)


# ── DEFINE X AND y FOR CLASSIFICATION ────────────────────────────
# X = all meaningful features
# y = cluster labels from KMeans

clf_features = ['Income','TotalSpend','Age','TotalPurchases',
                'Recency','TotalAcceptedCmp','Education','Marital_Status',
                'Kidhome','Teenhome','HasChild','Complain','Response']

X = df[clf_features].values
y = df['Cluster'].values

X_scaled = StandardScaler().fit_transform(X)

#--------------------------------------------train-test-split-----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled,y,test_size=0.2,random_state=42,stratify=y)
print(f"  Train size : {X_train.shape[0]} samples")
print(f"   Test  size : {X_test.shape[0]} samples")
print(f"   Features   : {len(clf_features)}")

#-----------------------------Random Forest-------------------------------------------------------------
rf = RandomForestClassifier(n_estimators=100,random_state=42)
rf.fit(X_train,y_train)
rf_pred = rf.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)
rf_f1 = f1_score(y_test,rf_pred, average ='weighted')
print(f"Accuracy : {rf_acc:.4f}")
print(f"F1 Score : {rf_f1:.4f}")

#--------------------------K-Nearest Neighbors-----------------------

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

knn_acc = accuracy_score(y_test, knn_pred)
knn_f1 = f1_score(y_test, knn_pred, average='weighted')
print(f"Accuracy : {knn_acc:.4f}")
print(f"F1 Score : {knn_f1:.4f}")

#-------------------------------SVM------------------------------------

svm = SVC(kernel='rbf', random_state=42)
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)

svm_acc = accuracy_score(y_test, svm_pred)
svm_f1 = f1_score(y_test, svm_pred, average='weighted')
print(f"Accuracy : {svm_acc:.4f}")
print(f"F1 Score : {svm_f1:.4f}")

#----------------------------------------Comparison Table----------------------------------
print("\n" + "=" * 50)
print(" CLASSIFICATION MODEL COMPARISON")
print("=" * 50)
print(f"{'Model':<20} {'Accuracy':<15} {'F1 Score'}")
print("-" * 50)
print(f"{'Random Forest':<20} {rf_acc:<15.4f} {rf_f1:.4f}")
print(f"{'KNN':<20} {knn_acc:<15.4f} {knn_f1:.4f}")
print(f"{'SVM':<20} {svm_acc:<15.4f} {svm_f1:.4f}")

best = max([('Random Forest', rf_acc), ('KNN', knn_acc), ('SVM', svm_acc)],
           key=lambda x: x[1])
print(f"\n Best Model: {best[0]} with Accuracy: {best[1]:.4f}")

#------------------------------Confusion Matrix----------------------------------------------------

from sklearn.metrics import confusion_matrix

fig, axes = plt.subplots(1,3, figsize=(18,5))
fig.suptitle('Confusion_Matrix', fontsize = 16, fontweight='bold')

models = [
    ('Random_Forest', rf_pred),
    ('KNN', knn_pred),
    ('SVM', svm_pred)
]

for ax, (model_name, preds) in zip(axes, models):
    cm = confusion_matrix(y_test, preds)

    sns.heatmap(
        cm,
        annot=True,           # show numbers inside boxes
        fmt='d',              # integer format
        cmap='Blues',         # blue color scale
        ax=ax,
        xticklabels=[f'Cluster {i}' for i in range(4)],
        yticklabels=[f'Cluster {i}' for i in range(4)],
        linewidths=0.5
    )
    ax.set_title(f"{model_name}", fontsize=13, fontweight='bold')
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual",    fontsize=11)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.show()
print("Confusion matrices saved → confusion_matrices.png")

#---------------correlation----------------------------

corr_features = ['Income', 'TotalSpend', 'Age', 'TotalPurchases',
                 'Recency', 'TotalAcceptedCmp', 'HasChild',
                 'Kidhome', 'Teenhome', 'Education',
                 'Marital_Status', 'Response', 'Complain']

corr_matrix = df[corr_features].corr().round(2)

plt.figure(figsize=(12,9))
sns.heatmap( corr_matrix,
    annot=True,           # show numbers
    fmt='.2f',            # 2 decimal places
    cmap='coolwarm',      # blue=negative, red=positive correlation
    center=0,             # white = no correlation
    linewidths=0.5,
    annot_kws={'size': 9}
)

plt.title("Feature Correlation Heatmap", fontsize=15, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(fontsize=10)
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()


#--------------------------------feature importance plot--------------------------------------------------

clf_features = ['Income', 'TotalSpend', 'Age', 'TotalPurchases',
                'Recency', 'TotalAcceptedCmp', 'Education',
                'Marital_Status', 'Kidhome', 'Teenhome',
                'HasChild', 'Complain', 'Response']

importances = rf.feature_importances_  # from your trained RF model
indices     = np.argsort(importances)  # sort from low to high

plt.figure(figsize=(10, 7))
plt.barh(
    range(len(indices)),
    importances[indices],
    color='steelblue',
    edgecolor='black'
)
plt.yticks(range(len(indices)), [clf_features[i] for i in indices], fontsize=12)
plt.xlabel("Importance Score", fontsize=13)
plt.title("Feature Importance — Random Forest", fontsize=15, fontweight='bold')
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
print(" Feature importance saved → feature_importance.png")

# ── PRINT THE RANKING ─────────────────────────────────────────────
print("\n Feature Ranking (most to least important):")
sorted_idx = np.argsort(importances)[::-1]
for rank, i in enumerate(sorted_idx, 1):
    print(f"{rank:>2}. {clf_features[i]:<20} {importances[i]:.4f}")