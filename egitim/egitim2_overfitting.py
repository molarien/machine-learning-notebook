import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")
model = AutoModelForSequenceClassification.from_pretrained("dbmdz/bert-base-turkish-cased", num_labels=2)

# 1) Ders kitabı: cümle + doğru cevap (1 = olumlu, 0 = olumsuz)
cumleler = ["Bu film harikaydı", "Çok beğendim", "Muhteşem bir yapım", "Kesinlikle izleyin", "Oyunculuk süperdi",
            "Berbat bir filmdi", "Hiç beğenmedim", "Zaman kaybı", "Çok sıkıcıydı", "Asla izlemeyin"]
etiketler = torch.tensor([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])

girdi = tok(cumleler, padding=True, return_tensors="pt")

# 2) Öğretmen: hatalara göre ağırlıkları düzelten şey
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

# 3) Ders çalışma: kitabı 10 kez baştan sona oku
model.train()
for tur in range(30):
    cikti = model(**girdi, labels=etiketler)  # tahmin et + hatayı hesapla
    cikti.loss.backward()                     # hangi ağırlık ne kadar suçlu?
    optimizer.step()                          # ağırlıkları düzelt
    optimizer.zero_grad()                     # bir sonraki tur için sıfırla
    print(f"Tur {tur+1}, hata: {cikti.loss.item():.3f}")

# 4) Sınav: hiç görmediği cümleler
model.eval()
for c in ["Bayıldım bu filme", "Rezalet bir film"]:
    with torch.no_grad():
        olasilik = torch.softmax(model(**tok(c, return_tensors="pt")).logits, dim=-1)
    print(c, "→ olumlu:", round(olasilik[0][1].item(), 2))

