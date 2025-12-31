import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

print("Dosya okunuyor...")
df = pd.read_csv('OnlineNewsPopularity.csv')

df.columns = df.columns.str.strip()

print(f"Veri Seti Boyutu: {df.shape}")
threshold = df['shares'].median()
print(f"\nPopülerlik Sınırı (Medyan Paylaşım Sayısı): {threshold}")

df['is_popular'] = df['shares'].apply(lambda x: 1 if x > threshold else 0)

X = df.drop(['url', 'timedelta', 'shares', 'is_popular'], axis=1)
y = df['is_popular']

print(f"Modelde Kullanılan Özellik (Sütun) Sayısı: {X.shape[1]}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nPCA ile Boyut İndirgeme Yapılıyor...")
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

print(f"PCA Öncesi Sütun: {X.shape[1]}")
print(f"PCA Sonrası Sütun: {X_pca.shape[1]}")

print("K-Means ile Haberler Kümeleniyor...")
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_pca)

print("\nModel Eğitiliyor (Random Forest)...")

X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.20, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("-" * 30)
print(f"Doğruluk Oranı (Accuracy): %{acc * 100:.2f}")
print("-" * 30)
print(classification_report(y_test, y_pred))


# Grafik 1: Confusion Matrix (Hata Matrisi)
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Hata Matrisi: Popüler Haber Tahmini')
plt.xlabel('Tahmin Edilen (0: Sıradan, 1: Popüler)')
plt.ylabel('Gerçek Durum')
plt.show()

# Grafik 2: PCA Varyans
plt.figure(figsize=(10, 5))
plt.plot(np.cumsum(pca.explained_variance_ratio_), color='red')
plt.xlabel('Bileşen Sayısı')
plt.ylabel('Kümülatif Varyans (Bilgi Koruma)')
plt.title('PCA: %95 Bilgiye Kaç Sütunla Ulaştık?')
plt.grid(True)
plt.show()

# Grafik 3: Kümeleme Görseli
plt.figure(figsize=(10, 8))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', alpha=0.5, s=5)
plt.title('Haberlerin Gruplanması (K-Means Clustering)')
plt.xlabel('PCA Bileşeni 1')
plt.ylabel('PCA Bileşeni 2')
plt.colorbar(label='Haber Kümesi')
plt.show()