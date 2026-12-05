import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 1) Veriyi indir, nötrleri at, etiketleri sayıya çevir
ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset", split="train")
ds = ds.filter(lambda x: x["label"] != "Notr").shuffle(seed=42)
ds = ds.map(lambda x: {"y": 1 if x["label"] == "Positive" else 0})
egitim = ds.select(range(2000))          # modelin çalışacağı kısım
dogrulama = ds.select(range(2000, 2500)) # modele HİÇ gösterilmeyen kısım

tok = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")
model = AutoModelForSequenceClassification.from_pretrained("dbmdz/bert-base-turkish-cased", num_labels=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)

def paketler(veri, boyut=16):  # veriyi 16'lık küçük paketlere böl
    for i in range(0, len(veri), boyut):
        p = veri[i:i+boyut]
        yield tok(p["text"], padding=True, truncation=True, max_length=64, return_tensors="pt"), torch.tensor(p["y"])

for tur in range(3):
    # --- Eğitim ---
    model.train()
    for girdi, y in paketler(egitim):
        loss = model(**girdi, labels=y).loss
        loss.backward(); optimizer.step(); optimizer.zero_grad()

    # --- Validation: hiç görmediği veride sınav ---
    model.eval(); dogru = 0; val_loss = 0
    with torch.no_grad():
        for girdi, y in paketler(dogrulama):
            c = model(**girdi, labels=y)
            val_loss += c.loss.item()
            dogru += (c.logits.argmax(-1) == y).sum().item()
    print(f"Tur {tur+1} | eğitim hatası: {loss.item():.3f} | val hatası: {val_loss/32:.3f} | val doğruluk: %{100*dogru/500:.1f}")

model.eval()
for c in ["Bayıldım bu filme", "Rezalet bir film"]:
    with torch.no_grad():
        p = torch.softmax(model(**tok(c, return_tensors="pt")).logits, -1)
    print(c, "→ olumlu:", round(p[0][1].item(), 2))


"""
Tur 1 | eğitim hatası: 0.349 | val hatası: 0.192 | val doğruluk: %92.4
Tur 2 | eğitim hatası: 0.072 | val hatası: 0.207 | val doğruluk: %92.4
Tur 3 | eğitim hatası: 0.010 | val hatası: 0.264 | val doğruluk: %92.0
Bayıldım bu filme → olumlu: 0.96
Rezalet bir film → olumlu: 0.01
"""