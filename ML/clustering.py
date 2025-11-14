#%%
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

#%%
data = load_iris()
X = data.data

# K-mean clustering (K=3, Iris 데이터셋에 3개의 종이 존재하므로)
# (모르면 여러개로 나눠야 함 -> 여기서는 정답이 이미 3개로 나누는 데이터)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
y_kmeans = kmeans.fit_predict(X) # 클러스터 할당

# 데이터프레임 반환 (시각화를 위해)
df = pd.DataFrame(X, columns=data.feature_names)
df['Cluster'] = y_kmeans # 클러스터 라벨 추가

# 새로운 샘플 데이터
new_data = np.array([[5.1, 3.5, 1.4, 0.2], # Setosa 범위
                     [6.5, 3.0, 5.2, 2.0], # Virginica 범위
                     [5.8, 2.7, 4.1, 1.0]]) # Versicolor 범위

# 새로운 데이터의 클러스터 예측
new_clusters = kmeans.predict(new_data)

# 새로운 데이터 추가 (시각화를 위해 첫 번째, 두 번째 특성만 사용)
new_df = pd.DataFrame(new_data, columns=data.feature_names)
new_df['Cluster'] = new_clusters

# 클러스터링 결과 시각화
plt.figure(figsize=(8,6))
sns.scatterplot(x=df['sepal length (cm)'], y=df['sepal width (cm)'], hue=df['Cluster'], palette='Set1', alpha=0.6)
sns.scatterplot(x=new_df['sepal length (cm)'], y=new_df['sepal width (cm)'], color='black', marker='X', s=200, label="New Data")

plt.title("K-Means Clustering on Iris Dataset (New Data Included)")
plt.legend
plt.show()
# %%
