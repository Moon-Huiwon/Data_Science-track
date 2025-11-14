#%%
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import fetch_california_housing
import pandas as pd

#%%
# 단일 회귀

# 캘리포니아 주택 가격 데이터셋 로드
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names) # 독립 변수 feature
y = data.target # 종속 변수 target

# HouseAge 특성만 선택
X_house_size = X[['HouseAge']]

# 데이터를 학습용 및 테스트용 데이터로 분할
X_train, X_test, y_train, y_test = train_test_split(
    X_house_size, y, test_size=0.3, random_state=42
)

# 선형 회귀 모델 학습
model = LinearRegression()
model.fit(X_train, y_train)

# 예측 수행
y_pred = model.predict(X_test)

# 모델 평가
mse = mean_squared_error(y_test, y_pred) # 평균 제곱 오차 계산
r2 = r2_score(y_test, y_pred) # 결정 계수 (R^2) 계산

# 결과 출력
print(f'Mean Squared Error (MSE): {mse:.2f}')
print(f'R^2 Score: {r2:.4f}')

#%%
# 다중 회귀

# 캘리포니아 주택 가격 데이터셋 로드
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names) # 독립 변수 feature
y = data.target # 종속 변수 target

# 데이터를 학습용 및 테스트용 데이터로 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 선형 회귀 모델 학습
model = LinearRegression()
model.fit(X_train, y_train)

# 예측 수행
y_pred = model.predict(X_test)

# 모델 평가
mse = mean_squared_error(y_test, y_pred) # 평균 제곱 오차 계산
r2 = r2_score(y_test, y_pred) # 결정 계수 (R^2) 계산

# 결과 출력
print(f'Mean Squared Error (MSE): {mse:.2f}')
print(f'R^2 Score: {r2:.4f}')

#%%
# 다항 회귀

# 캘리포니아 주택 가격 데이터셋 로드
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names) # 독립 변수 feature
df['MedHouseVal'] = data.target

# 특정 특성 선택 (가구당 평균 방 개수)
X = df[['AveRooms']] # 독립 변수 (특징)
y = df[['MedHouseVal']] # 종속 변수 (주택 가격)

# 데이터를 학습용 및 테스트용 데이터로 분할
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 다항 특성 변환 (차수=2)
poly = PolynomialFeatures(degree=2) # X를 [1, X, X^2] 형태로 변환
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# 다항 회귀 모델 학습
model = LinearRegression()
model.fit(X_train_poly, y_train)

# 예측 수행
y_pred = model.predict(X_test_poly)

# 모델 평가
mse = mean_squared_error(y_test, y_pred) # 평균 제곱 오차 계산
r2 = r2_score(y_test, y_pred) # 결정 계수 (R^2) 계산

# 결과 출력
print(f'Mean Squared Error (MSE): {mse:.2f}')
print(f'R^2 Score: {r2:.4f}')
# %%
