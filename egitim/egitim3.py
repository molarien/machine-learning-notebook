import torch
from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 1) Veriyi indir, nötrleri at, etiketleri sayıya çevir
ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset", split="train")
ds = ds.filter(lambda x: x["label"] != "Notr").shuffle(seed=42)
ds = ds.map(lambda x: {"y": 1 if x["label"] == "Positive" else 0})

dogrulama = ds.select(range(500))         # modele HİÇ gösterilmeyen kısım
kalan = ds.select(range(500, len(ds))) 

olumlu  = kalan.filter(lambda x: x["y"] == 1).select(range(1000))
olumsuz = kalan.filter(lambda x: x["y"] == 0).select(range(1000))
egitim  = concatenate_datasets([olumlu, olumsuz]).shuffle(seed=42)

tok = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")
model = AutoModelForSequenceClassification.from_pretrained("dbmdz/bert-base-turkish-cased", num_labels=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)

def paketler(veri, boyut=16):  # veriyi 16'lık küçük paketlere böl
    for i in range(0, len(veri), boyut):
        p = veri[i:i+boyut]
        yield tok(p["text"], padding=True, truncation=True, max_length=64, return_tensors="pt"), torch.tensor(p["y"])



en_iyi = 0                      # DIŞARIDA: turlar arasında hatırlanmalı

for tur in range(3):
    # --- Eğitim ---
    model.train()
    for girdi, y in paketler(egitim):
        loss = model(**girdi, labels=y).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    # --- Sınav ---
    model.eval()
    dogru = 0                   # İÇERİDE: her tur sıfırdan sayılmalı
    with torch.no_grad():
        for girdi, y in paketler(dogrulama):
            tahmin = model(**girdi).logits.argmax(dim=-1)
            dogru += (tahmin == y).sum().item()
    dogruluk = dogru / len(dogrulama)
    print(f"Tur {tur+1}: doğruluk {dogruluk:.3f}")

    # --- Early stopping ---    for tur'un içinde, sınavdan SONRA
    if dogruluk > en_iyi:
        en_iyi = dogruluk
        model.save_pretrained("en_iyi_model")
        print("Yeni en iyi, kaydedildi!")
    else:
        print("Gelişme yok, duruyorum.")
        break

model = AutoModelForSequenceClassification.from_pretrained("en_iyi_model")
model.eval()
for c in ["Bayıldım bu filme", "Rezalet bir film"]:
    with torch.no_grad():
        p = torch.softmax(model(**tok(c, return_tensors="pt")).logits, -1)
    print(c, "→ olumlu:", round(p[0][1].item(), 2))

