import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")  
model = AutoModelForSequenceClassification.from_pretrained("dbmdz/bert-base-turkish-cased", num_labels=2)
girdi = tok("Bu film harikaydı", return_tensors="pt")
cikti = model(**girdi)
print(cikti.logits)
print(torch.softmax(cikti.logits, dim=-1))
print(tok.tokenize("Bu film harikaydı"))
print(model.classifier.weight.shape)