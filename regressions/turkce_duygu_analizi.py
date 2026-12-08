from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

texts = [
    "ürün harika çok beğendim", "kargo hızlı geldi teşekkürler",
    "kalitesi çok iyi tavsiye ederim", "fiyatına göre mükemmel",
    "berbat bir ürün asla almayın", "kargo çok geç geldi",
    "kırık geldi iade ettim", "param çöpe gitti hiç beğenmedim",
]
labels = [1, 1, 1, 1, 0, 0, 0, 0]   # 1 = olumlu, 0 = olumsuz

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.25, random_state=0, stratify=labels)

'''
test_size=0.25: verinin %25'i teste ayrılıyor. 8 x 0.25 = 2 test, 6 eğitim cümlesi.

random_state=0: bölme rastgele yapılır. Bu sayı rastgeleliğin "tohumu" (seed)

stratify=labels: sınıf oranlarını korur. Verinin yarısı olumlu, yarısı olumsuz, bu yüzden test setine 1 olumlu + 1 olumsuz düşer.
'''

vec = TfidfVectorizer() # Bu sınıf her cümleyi bir sayı vektörüne dönüştürüyor.
X_train_vec = vec.fit_transform(X_train)
X_test_vec = vec.transform(X_test)

model = LogisticRegression(C=1.0)
model.fit(X_train_vec, y_train)  

print(model.predict(vec.transform(["ürün çok güzel", "rezalet bir kargo"])))