import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix

# Aynı veri, aynı ayrım (seed=42 sayesinde aynı 500 cümle)
ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset", split="train")
ds = ds.filter(lambda x: x["label"] != "Notr").shuffle(seed=42)
ds = ds.map(lambda x: {"y": 1 if x["label"] == "Positive" else 0})
dogrulama = ds.select(range(2000, 2500))

tok = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")
model = AutoModelForSequenceClassification.from_pretrained("en_iyi_model")  # SENİN modelin

def paketler(veri, boyut=16):
    for i in range(0, len(veri), boyut):
        p = veri[i:i+boyut]
        yield tok(p["text"], padding=True, truncation=True, max_length=64, return_tensors="pt"), torch.tensor(p["y"])

model.eval()
tum_tahminler = []
tum_gercekler = []
with torch.no_grad():
    for girdi, y in paketler(dogrulama):
        tahmin = model(**girdi).logits.argmax(dim=-1)
        tum_tahminler.extend(tahmin.tolist())
        tum_gercekler.extend(y.tolist())

print(confusion_matrix(tum_gercekler, tum_tahminler))
print(classification_report(tum_gercekler, tum_tahminler, target_names=["olumsuz", "olumlu"]))