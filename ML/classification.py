#%%
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

#%%
# LogisticRegression

# 데이터셋 로드 (Iris 데이터셋 사용)
data = load_iris()
X = data.data # feature
y = data.target # target

# 데이터를 학습용 및 테스트용으로 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 로지스틱 회귀 모델 학습
model = LogisticRegression(max_iter=200) # 최대 반복 횟수
model.fit(X_train, y_train)

# 예측 수행
y_pred = model.predict(X_test)

# 모델 평가
accuracy = accuracy_score(y_test, y_pred) # 정확도 계산
print(f"Accuracy: {accuracy * 100:.2f}%")

#%%
# Decision Tree

# 데이터셋 로드 (Iris 데이터셋 사용)
data = load_iris()
X = data.data # feature
y = data.target # target

# 데이터를 학습용 및 테스트용으로 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 결정트리 모델 학습
model = DecisionTreeClassifier(random_state=42) # 결정트리 모델 생성
model.fit(X_train, y_train)

# 예측 수행
y_pred = model.predict(X_test)

# 모델 평가
accuracy = accuracy_score(y_test, y_pred) # 정확도 계산
print(f"Accuracy: {accuracy * 100:.2f}%")

#%%
# KNN(K-Nearest Neighbors)

# 데이터셋 로드 (Iris 데이터셋 사용)
data = load_iris()
X = data.data # feature
y = data.target # target

# 데이터를 학습용 및 테스트용으로 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 결정트리 모델 학습
model = KNeighborsClassifier(n_neighbors=5) # K=5로 설정(일반적으로 홀수로 설정)
model.fit(X_train, y_train)

# 예측 수행
y_pred = model.predict(X_test)

# 모델 평가
accuracy = accuracy_score(y_test, y_pred) # 정확도 계산
print(f"Accuracy: {accuracy * 100:.2f}%")
# %%
