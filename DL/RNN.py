#%%
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import matplotlib
import os
import matplotlib.dates as mdates

# 한글 폰트 (윈도우: 'Malgun Gothic', 맥: 'AppleGothic')
font_name = 'Malgun Gothic'
plt.rc('font', family=font_name)
matplotlib.rcParams['axes.unicode_minus'] = False  # 마이너스 깨짐 방지
#%%
# 1. 데이터 준비 및 분할
# 데이터 수집

file_path = '..\data\AAPL'

df = pd.read_csv(file_path + '\AAPL.csv')
df = df[::-1].reset_index(drop=True)
close = df['Close'].values.reshape(-1, 1)
dates_all = df['Date']

N = len(close)
train_end = int(N * 0.70)
val_end = int(N * 0.85)

# 학습 70%, 검증 15%, 나머지 15%
# 과거 데이터를 학습에 사용하도록 (미래 데이터를 학습에 사용하지 않도록 주의)
close_train = close[:train_end]
close_val = close[train_end:val_end]
close_test = close[val_end:]


#%%
# 2. 정규화(Normalization)
scaler = MinMaxScaler()
scaler.fit(close_train)
close_scaled = scaler.transform(close)

#%%
# 3. 입력 시퀀스 생성 (Sliding window)
# window=10 : 10일 간격
def create_sequences_by_range(data_scaled, dates, start, end, window=10):
    X, y, dates_out = [], [], []
    for i in range(start, end - window):
        X.append(data_scaled[i:i+window]) # 10일간의 가격 시계열
        y.append(data_scaled[i+window]) # 그 다음날 가격
        dates_out.append(dates[i+window])
    return np.array(X), np.array(y), np.array(dates_out)

X_train, y_train, dates_train = create_sequences_by_range(close_scaled, dates_all, 0, train_end, 10)
X_val, y_val, dates_val = create_sequences_by_range(close_scaled, dates_all, train_end, val_end, 10)
X_test, y_test, dates_test = create_sequences_by_range(close_scaled, dates_all, val_end, N, 10)

#%%
# 4. Torch 텐서 및 배치화(DataLoader)
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=32, shuffle=False)

#%%
# 5. 모델 클래스 정의 (LSTM)
class LSTMModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=50, output_dim=1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        # LSTM 통과, x: (배치, 윈도우, 피처)
        h, _ = self.lstm(x)             # h: (배치, 윈도우, hidden_dim)
        last_hidden = h[:, -1, :]       # 마지막 시점만 꺼내기 (배치, hidden_dim)
        out = self.fc(last_hidden)      # (배치, output_dim)
        return out

model = LSTMModel()


#%%
# 6. 손실 함수 및 optimizer
# criterion = nn.L1Loss()    # MAE
criterion = nn.MSELoss()    # MSE
optimizer = optim.Adam(model.parameters(), lr=0.001)

#%%
# 7. 학습 루프
num_epochs = 30
train_losses, val_losses = [], []
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for Xb, yb in train_loader:
        optimizer.zero_grad()
        outs = model(Xb).squeeze(-1)
        loss = criterion(outs, yb.squeeze(-1))
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * Xb.size(0)
    train_losses.append(running_loss / len(X_train))

    # 검증
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for Xb, yb in val_loader:
            outs = model(Xb).squeeze(-1)
            loss = criterion(outs, yb.squeeze(-1))
            val_loss += loss.item() * Xb.size(0)
    val_losses.append(val_loss / len(X_val))

    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_losses[-1]:.5f} | Val Loss: {val_losses[-1]:.5f}")

#%%
# 8. 손실 곡선 시각화
plt.figure(figsize=(8,4))
plt.plot(train_losses, label='학습 손실(Train Loss)', color='deepskyblue')
plt.plot(val_losses, label='검증 손실(Validation Loss)', color='salmon')
plt.xlabel('Epoch', fontsize=13)
# plt.ylabel('평균절대오차 (MAE)', fontsize=13)
plt.ylabel('평균제곱오차 (MSE)', fontsize=13)
plt.title('학습/검증 손실 곡선(LSTM)', fontsize=15)
plt.legend(fontsize=11)
plt.grid(True)
plt.tight_layout()
plt.show()

#%%
# 9. 테스트 데이터 예측 및 결과 시각화
# 모델 예측 및 역변환
model.eval()
with torch.no_grad():
    y_pred = model(X_test).cpu().numpy().reshape(-1, 1) # numpy 변환을 cpu에서만 가능

# MinMaxScaler로 정규화했던 값을 원래 대로 되돌리기
y_test_inv = scaler.inverse_transform(y_test.cpu().numpy().reshape(-1, 1)) 
y_pred_inv = scaler.inverse_transform(y_pred)

# 날짜 정보 전처리
dates_test = pd.to_datetime(dates_test)

plt.figure(figsize=(12,6))
plt.plot(dates_test, y_test_inv, label='실제 종가', color='black')
plt.plot(dates_test, y_pred_inv, label='예측 종가', color='orange', linestyle='--')
plt.xlabel('날짜', fontsize=13)
plt.ylabel('AAPL 주가 (USD)', fontsize=13)
plt.title('테스트 : 실제 종가 vs 예측 종가', fontsize=16)
plt.legend(fontsize=12)
plt.grid(True, linestyle=':')

# x축 눈금: 년-월(YYYY-MM) 포맷
ax = plt.gca()
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))  # 1개월 간격
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


#%%
# model: 학습 완료된 LSTM 모델
def forecast_future_pytorch(model, data_scaled, window=10, steps=5):
    model.eval()
    # 최근 window 구간 데이터 준비
    # (batch_size, sequence_length, feature_dim)
    current_seq = torch.tensor(data_scaled[-window:], dtype=torch.float32).reshape(1, window, 1) # 10일에 대한 데이터가 같은 행에 존재해야하므로
    predictions = []
    for _ in range(steps):
        with torch.no_grad():
            # LSTM 모델로 다음 값 예측 (배치=1, 윈도우, 피처=1)
            next_pred = model(current_seq).item()
        
        predictions.append(next_pred)
        
        # 시퀀스 갱신
        # 예측값을 시퀀스에 추가(맨 뒤에 붙이고 맨 앞은 삭제)
        next_pred_tensor = torch.tensor([[next_pred]], dtype=torch.float32).reshape(1, 1, 1)
        current_seq = torch.cat([current_seq[:, 1:, :], next_pred_tensor], dim=1)
    
    return np.array(predictions).reshape(-1, 1)

# 모델, 데이터, scaler, window 등의 변수를 그대로 활용하세요
future_scaled = forecast_future_pytorch(model, close_scaled, window=10, steps=5)
future_prices = scaler.inverse_transform(future_scaled)
print("향후 5일 예측 (USD):", future_prices.ravel())

# 실제 미래 데이터 CSV 불러오기 (또는 yfinance 정상일 때)
df_future = pd.read_csv(file_path + "\AAPL_future.csv")  # 또는 직접 미래 구간만 추출
df_future = df_future[::-1].reset_index(drop=True)
real_future = df_future['Close'].head(5)

comparison = pd.DataFrame({
    "실제 종가": real_future.values.ravel(),
    "예측 종가": future_prices[:len(real_future)].ravel()
}, index=df_future['Date'].head(5))
print(comparison)

#%%
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
#%%
# 1. Sherlock 폴더 내 모든 txt 파일 불러오기
texts = []
root = '..\data\sherlock_holmes\sherlock'
max_files = 10 # 처리할 텍스트 파일 수 제한

for i, fname in enumerate(os.listdir(root)):
    if fname.endswith('.txt') and i < max_files:
        with open(os.path.join(root, fname), 'r', encoding='utf-8') as f:
            texts.append(f.read().lower())

combined_text = '\n'.join(texts)

# 2. 결과 파일로 저장
with open('sherlock.txt', 'w', encoding='utf-8') as f:
    f.write(combined_text)

print('sherlock.txt 파일 저장 완료')
# %%
# 3. 텍스트 읽기 및 소문자 변환
with open('sherlock.txt', 'r', encoding='utf-8') as f:
    text = f.read().lower()

sentences = [line.strip() for line in text.split('\n') if line.strip()]

#%%
# 4.직접 단어 토크나이저 만들기
# 단순 공백 토크나이징
word_counts = {}
for line in sentences:
    for word in line.split():
        word_counts[word] = word_counts.get(word, 0) + 1

# 단어 인덱스 생성 (1부터 시작)
vocab = sorted(word_counts.keys())
word2idx = {w: i+1 for i, w in enumerate(vocab)}  # 0 reserved for PAD
idx2word = {i: w for w, i in word2idx.items()}
total_words = len(word2idx) + 1 # 0은 패딩용

#%%
# 5. 시퀀스 생성
input_sequences = []
for line in sentences:
    token_list = [word2idx[word] for word in line.split() if word in word2idx]
    for i in range(1, len(token_list)):
        seq = token_list[:i+1]
        input_sequences.append(seq)

input_sequences = input_sequences[:50000]

# 시퀀스 길이 최대값
max_seq_len = max(len(seq) for seq in input_sequences)
#%%
# 6. 패딩 수행 및 feature/label 분리
X = []
labels = []
for seq in input_sequences:
    # 각 시퀀스 앞에 0(패딩 토큰)을 채워서 모두 동일한 길이
    padded = np.pad(seq, (max_seq_len - len(seq), 0), 'constant')
    X.append(padded[:-1])         # 입력 시퀀스 (마지막 원소 제외)
    labels.append(padded[-1])     # 예측 대상 (마지막 원소)
X = np.array(X)
y = np.array(labels)

#%%
# 7. PyTorch Dataset, DataLoader 구성
class TextDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.LongTensor(X)
        self.y = torch.LongTensor(y)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = TextDataset(X, y)
batch_size = 128
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

#%%
# 8. LSTM 모델 정의
class MyLSTM(nn.Module):
    def __init__(self, total_words, embed_dim, lstm_hidden):
        super().__init__()
        self.embedding = nn.Embedding(total_words, embed_dim)
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, total_words)
    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # 마지막 타임스텝에서만 예측
        out = self.fc(out)
        return out

model = MyLSTM(total_words, 50, 64) # 단어 개수 / 임베딩 차원 / hidden state 차원

#%%
# 9. 손실함수, 옵티마이저
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001) # model.parameters(): 모델 안에 있는 모든 학습 가능한 파라미터(임베딩, LSTM, FC 등) 가져옴

#%%
# 10. 학습 루프
n_epochs = 100
losses = []
accuracies = []
for epoch in range(n_epochs):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for batch_x, batch_y in dataloader:
        optimizer.zero_grad()
        logits = model(batch_x) # 예측값
        loss = criterion(logits, batch_y) # loss 계산
        loss.backward() # gradient 계산
        optimizer.step() # parameter 업데이트
        total_loss += loss.item() * batch_x.size(0)
        pred = logits.argmax(dim=1) # 예측값에서 가장 확률 높은 클래스를 고른다.
        correct += (pred == batch_y).sum().item() # 예측이 맞은 개수
        total += batch_x.size(0) # 전체 배치 샘플 개수 누적
    losses.append(total_loss / total)
    accuracies.append(correct / total)
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {losses[-1]:.4f}, Acc: {accuracies[-1]:.4f}")

#%%
# 11. 학습 결과 시각화
plt.plot(losses, label='Train Loss')
plt.plot(accuracies, label='Train Accuracy')
plt.xlabel('Epoch')
plt.legend()
plt.show()

#%%
# 12. 단어 예측 함수
def predict_next_word(model, text_seed, word2idx, idx2word, max_seq_len):
    token_list = [word2idx.get(word, 0) for word in text_seed.lower().split()]  # 단어가 없으면 PAD(0)
    padded = np.pad(token_list, (max_seq_len - 1 - len(token_list), 0), 'constant')
    input_tensor = torch.from_numpy(np.array([padded]))
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        next_index = logits.argmax(dim=1).item()
    return idx2word.get(next_index, "<UNK>")

#%%
# 13. 테스트 예시
phrases = [
    "the detective was",
    "he looked at",
    "it was a",
    "the room was"
]
for phrase in phrases:
    print(f"{phrase} -> {predict_next_word(model, phrase, word2idx, idx2word, max_seq_len)}")
