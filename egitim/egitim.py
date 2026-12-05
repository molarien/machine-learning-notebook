import torch
import torch.nn as nn

# 1) Veri: x ve doğru cevaplar
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = torch.tensor([[3.0], [5.0], [7.0], [9.0]])

# 2) Üç nesne: model, loss, optimizer
model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 3) Eğitim döngüsü
for adim in range(1000):
    tahmin = model(x)
    loss = loss_fn(tahmin, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if adim % 100 == 0:
        print(adim, round(loss.item(), 4))

print("w:", model.weight.item(), "b:", model.bias.item())