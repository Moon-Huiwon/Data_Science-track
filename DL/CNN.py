#%%
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader, random_split, TensorDataset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

#%%
# 1. 데이터셋 로드 및 전처리
transform = transforms.Compose([
    transforms.ToTensor(),  # 이미지를 텐서로 변환 0-1 범위로 변환
    transforms.Normalize((0.5,), (0.5,))  # 이미지 정규화 (평균 0.5, 표준편차 0.5)
])

# Fashion-MNIST 데이터셋 로드
train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

#%%
# 2. 훈련 데이터를 train/validation 데이터로 분리

# 채널 차원 추가
X_train_full = train_dataset.data.unsqueeze(1).float()  # (60000, 28, 28) -> (60000, 1, 28, 28)
y_train_full = train_dataset.targets
X_test = test_dataset.data.unsqueeze(1).float()
y_test = test_dataset.targets

# 훈련 데이터를 train과 validation으로 분리
X_train, X_val, y_train, y_val = train_test_split(X_train_full.numpy(), y_train_full.numpy(), test_size=0.1, random_state=42)

#%%
# 3. X_train, X_val, y_train, y_val을 PyTorch Tensor로 변환
X_train_tensor = torch.tensor(X_train).float()
X_val_tensor = torch.tensor(X_val).float()
y_train_tensor = torch.tensor(y_train)
y_val_tensor = torch.tensor(y_val)

#%%
# 4. TensorDataset을 이용해 DataLoader 준비
# 텐서(X,y)를 묶어서 쌍으로 쉽게 접근 가능하도록 하기 위해 사용
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test, y_test)

# DataLoader: 배치 단위로 불러오도록 도와주는 "반복자"
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True) # 과적합 방지를 위해 shuffle=True
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

#%%
# 5. 모델 정의
class FashionMNISTModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        
        # 특징 추출 부분 (계산 편의를 위해 주석 부가)
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1), # (1,28,28) → (32,28,28)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0), # (32,28,28) → (32,14,14)
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1), # (32,14,14) → (64,14,14)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0), # (64,14,14) → (64,7,7)
        )

        # 분류기 부분 (출력 feature shape: 64*7*7)
        self.classifier = nn.Sequential(
            nn.Linear(in_features=64*7*7, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=num_classes)
        )

    def forward(self, x):
        x = self.features(x)                  # 특징 추출
        x = torch.flatten(x, start_dim=1)     # (배치, 64, 7, 7) → (배치, 3136)
        x = self.classifier(x)                # 분류
        return x


#%%
# 6. 모델 인스턴스화
model = FashionMNISTModel(num_classes=10)

# 7. 손실 함수와 최적화 방법 정의
criterion = nn.CrossEntropyLoss()   # 다중 클래스 분류이므로 CrossEntropyLoss
optimizer = optim.Adam(model.parameters(), lr=0.001)

#%%
# 8. 모델 훈련
num_epochs = 10

train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, labels in train_loader:
        optimizer.zero_grad()

        # 모델에 입력값 넣기
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 역전파 및 최적화
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    # 훈련 loss 및 정확도 기록
    train_losses.append(running_loss / len(train_loader))
    train_accuracies.append(100 * correct / total)

    # 검증 단계
    model.eval()  # 평가 모드로 전환
    correct = 0
    total = 0
    val_loss = 0.0
    with torch.no_grad():  # 평가 중에는 그래디언트 계산을 하지 않음
        for inputs, labels in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_losses.append(val_loss / len(val_loader))
    val_accuracies.append(100 * correct / total)

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {train_losses[-1]:.4f}, Accuracy: {train_accuracies[-1]:.2f}% | Val Loss: {val_losses[-1]:.4f}, Val Accuracy: {val_accuracies[-1]:.2f}%")

#%%
# 9. 훈련 손실 및 정확도 시각화
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.title('Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

#%%
# 10. 예측하기 (테스트 데이터셋)
model.eval()
preds = []
with torch.no_grad():
    for i in range(5):
        image = X_test[i:i+1]  # 1개의 이미지만 테스트
        output = model(image)
        _, pred_label = torch.max(output, 1)
        preds.append(pred_label.item())

# 예측 결과 시각화
class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
i = 0
for i in range(5):
    plt.imshow(X_test[i].squeeze(), cmap='gray')
    plt.title(f'Predicted: {class_names[preds[i]]}, True: {class_names[y_test[i]]}')
    plt.axis('off')
    plt.show()



#%%

# tensorflow - keras 버전
# (X_train_full, y_train_full), (X_test, y_test) = fasion_mnist.load_data()
# X_train_full = X_train_full / 255.0
# X_test = X_test / 255.0 
# X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.1, random_state=42)

# model = Sequential()

# model.add(Conv2D(32, (3,3), activation='relu', input_shape=(28, 28, 1)))
# model.add(MaxPooling2D(pool_size=(2,2)))
# model.add(MaxPooling2D(pool_size=(2,2)))
# model.add(Flatten())
# model.add(Dense(128, activation='relu'))
# model.add(Dense(10, activation='softmax'))

# model.summary()

# model.compile(optimizer='adam',
#               loss='sparse_categorical_crossentropy',
#               metrics=['accuracy'])

# history = model.fit(X_train, y_train, epochs=10,
#                     validation_date=(x_val, y_val))

# plt.plot(history.history['loss'], label='Train Loss')
# plt.plot(history.history['val_loss'], label='Validaion Loss')
# plt.legend()
# plt.grid(True)
# plt.show()

# class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
#                'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# preds = model.predict(X_test[:5])
# pred_labels = np.argmax(preds, axis=1)

# for i in range(5):
#     plt.imshow(X_test[i], cmap='gray')
#     plt.axis('off')
#     plt.show()
# %%
