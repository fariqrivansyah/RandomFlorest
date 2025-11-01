# Import library
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Muat dataset
df = pd.read_csv("heart.csv")

# Tampilkan 5 baris pertama
print("🔹 5 data teratas:")
print(df.head())

# Informasi dasar dataset
print("\n🔹 Informasi dataset:")
print(df.info())

# Cek distribusi nilai target
print("\n🔹 Distribusi target:")
print(df['target'].value_counts())

# Visualisasi distribusi target
sns.countplot(x='target', data=df, palette='Set2')
plt.title('Distribusi Variabel Target (Penyakit Jantung)')
plt.xlabel('Target (0 = Tidak, 1 = Ya)')
plt.ylabel('Jumlah Data')
plt.show()
