#%%
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_digits

# 데이터 로드
data = load_digits()
X = data.data # feature
y = data.target # target

# 데이터를 학습용 및 테스트용으로 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# SVM 모델 학습 (선형 커널 사용)
model= SVC(kernel='linear', random_state=42) # 선형 커널 SVM 모델 생성
model.fit(X_train, y_train)

# 예측 수행
y_pred = model.predict(X_test)

# 모델 평가
accuracy = accuracy_score(y_test, y_pred)

# 결과 출력
print(f"Accuracy: {accuracy * 100:.2f}%")

#%%

# 데이터 로드
data = load_digits()
X = data.data # feature
y = data.target # target

# 데이터를 학습용 및 테스트용으로 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# SVM 모델 학습 (다항 커널 사용)
model= SVC(kernel='poly', random_state=42) # 선형 커널 SVM 모델 생성
model.fit(X_train, y_train)

# 예측 수행
y_pred = model.predict(X_test)

# 모델 평가
accuracy = accuracy_score(y_test, y_pred)

# 결과 출력
print(f"Accuracy: {accuracy * 100:.2f}%")
# %%

# 데이터 로드
data = load_digits()
X = data.data # feature
y = data.target # target

# 데이터를 학습용 및 테스트용으로 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# SVM 모델 학습 (방사 기저 커널 사용)
model= SVC(kernel='rbf', random_state=42) # 선형 커널 SVM 모델 생성
model.fit(X_train, y_train)

# 예측 수행
y_pred = model.predict(X_test)

# 모델 평가
accuracy = accuracy_score(y_test, y_pred)

# 결과 출력
print(f"Accuracy: {accuracy * 100:.2f}%")
