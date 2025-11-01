# pipeline_full.py
# =================================================
# Pipeline lengkap sesuai permintaan
# =================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import OneHotEncoder

# -----------------------------
# Langkah 1: Load & ringkasan
# -----------------------------
df = pd.read_csv("heart.csv")
print("Shape:", df.shape)
print(df.head())
print("\nInfo:")
print(df.info())
print("\nDescriptive stats:")
print(df.describe())

# -----------------------------
# Langkah 2: EDA (Lebih detail)
# -----------------------------
# 2.a Distribusi target
plt.figure(figsize=(5,4))
sns.countplot(x='target', data=df)
plt.title('Distribusi Target')
plt.xlabel('Target (0 = Tidak, 1 = Berisiko)')
plt.show()

# 2.b Korelasi heatmap
plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap='coolwarm', square=True)
plt.title("Heatmap Korelasi Fitur")
plt.show()

# 2.c Visualisasikan hubungan beberapa fitur penting vs target
features_to_plot = ['age','trestbps','chol','thalach','oldpeak','cp','exang']
plt.figure(figsize=(12,8))
for i, feat in enumerate(features_to_plot, 1):
    plt.subplot(3,3,i)
    if df[feat].nunique() <= 10:  # categorical-ish
        sns.countplot(x=feat, hue='target', data=df)
    else:
        sns.boxplot(x='target', y=feat, data=df)
    plt.title(feat)
plt.tight_layout()
plt.show()

# -----------------------------
# Langkah 2b: Missing values
# -----------------------------
print("\nMissing values per column:")
print(df.isnull().sum())

# Jika ada missing values, contoh strategi:
# Untuk numeric -> isi median; untuk categorical -> isi modus.
if df.isnull().sum().sum() > 0:
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for c in numeric_cols:
        if df[c].isnull().sum() > 0:
            df[c].fillna(df[c].median(), inplace=True)
    # contoh: categorical fill mode (tidak diperlukan untuk heart.csv)
    # for c in df.select_dtypes(include=['object','category']).columns:
    #     df[c].fillna(df[c].mode()[0], inplace=True)

# -----------------------------
# Langkah 2c: Tangani kategori (jika ada)
# -----------------------------
# Pada heart.csv semua kolom sudah numeric. Jika ada kolom kategorikal string:
# contoh:
# cat_cols = df.select_dtypes(include=['object']).columns.tolist()
# if cat_cols:
#     df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# -----------------------------
# Langkah 3: Siapkan data untuk model
# -----------------------------
X = df.drop(columns=['target'])
y = df['target']

# Simpan urutan fitur (penting untuk deployment)
feature_order = X.columns.tolist()
print("\nUrutan fitur:", feature_order)

# Split (train-test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# -----------------------------
# Langkah 4: Pelatihan Model Decision Tree
# -----------------------------
# Model A: tanpa batasan (potensi overfit)
model_a = DecisionTreeClassifier(random_state=42)
model_a.fit(X_train, y_train)

# Model B: di-pruning (max_depth = 4)
model_b = DecisionTreeClassifier(max_depth=4, random_state=42)
model_b.fit(X_train, y_train)

# -----------------------------
# Langkah 5: Evaluasi & Perbandingan
# -----------------------------
def eval_model(name, model, X_tr, X_te, y_tr, y_te):
    y_tr_pred = model.predict(X_tr)
    y_te_pred = model.predict(X_te)
    print(f"\n=== Evaluasi {name} ===")
    print("Train acc:", accuracy_score(y_tr, y_tr_pred))
    print("Test acc :", accuracy_score(y_te, y_te_pred))
    print("\nClassification Report (Test):\n", classification_report(y_te, y_te_pred, target_names=['Tidak','Ya']))
    cm = confusion_matrix(y_te, y_te_pred)
    print("Confusion Matrix (Test):\n", cm)
    # visual CM
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Pred: Tidak','Pred: Ya'], yticklabels=['Aktual: Tidak','Aktual: Ya'])
    plt.title(f'Confusion Matrix - {name}')
    plt.show()
    return cm

cm_a = eval_model("Model A (No limit)", model_a, X_train, X_test, y_train, y_test)
cm_b = eval_model("Model B (max_depth=4)", model_b, X_train, X_test, y_train, y_test)

# Bandingkan ringkas
print("\nRingkasan akurasi:")
print("Model A - Train:", accuracy_score(y_train, model_a.predict(X_train)), 
      " Test:", accuracy_score(y_test, model_a.predict(X_test)))
print("Model B - Train:", accuracy_score(y_train, model_b.predict(X_train)), 
      " Test:", accuracy_score(y_test, model_b.predict(X_test)))

# -----------------------------
# Langkah 6: Visualisasi & Interpretasi (Fokus Model B)
# -----------------------------
# 6.a Visualisasi pohon (plot_tree)
plt.figure(figsize=(20,10))
plot_tree(model_b, feature_names=feature_order, class_names=['Tidak','Ya'], filled=True, rounded=True, fontsize=10)
plt.title("Decision Tree - Model B (max_depth=4)")
plt.show()

# 6.b Ekstrak aturan (export_text)
tree_rules = export_text(model_b, feature_names=list(feature_order))
print("\n--- Aturan (export_text) ---\n")
print(tree_rules)  # ini menampilkan aturan pohon sebagai teks

# Jika ingin memilih 2-3 jalur utama, kita bisa ambil beberapa baris awal dari export_text
print("\nContoh terjemahan aturan (3 jalur teratas) — interpretasikan sendiri dari teks export_text di atas.")
# Kamu dapat menyalin 2-3 jalur dari output export_text dan menuliskannya di laporan:
# Contoh template terjemahan:
# Jika cp <= 0.50 dan oldpeak > 2.5 maka PREDIKSI = Ya (Berisiko)
# Jika cp > 0.50 dan thalach > 150 maka PREDIKSI = Tidak (Tidak Berisiko)
# (Ganti ambang sesuai output export_text aktual)

# 6.c Feature importance visualization (Model B)
fi = pd.DataFrame({'Feature': feature_order, 'Importance': model_b.feature_importances_})
fi = fi.sort_values(by='Importance', ascending=False)
plt.figure(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=fi, palette='viridis')
plt.title('Feature Importance - Model B')
plt.show()
print("\n5 fitur teratas menurut Model B:")
print(fi.head())

# 6.d ROC curve untuk Model B (gunakan predict_proba)
y_proba_b = model_b.predict_proba(X_test)[:,1]
fpr, tpr, thr = roc_curve(y_test, y_proba_b)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
plt.plot([0,1],[0,1],'--', color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Model B')
plt.legend()
plt.grid(True)
plt.show()

# -----------------------------
# Langkah 7: Simpan Model Terbaik (Model B)
# -----------------------------
joblib.dump(model_b, "model_b.pkl")
print("\nModel B disimpan sebagai 'model_b.pkl'")

# Simpan juga urutan fitur agar deployment konsisten
joblib.dump(feature_order, "feature_order.pkl")
print("Urutan fitur disimpan sebagai 'feature_order.pkl'")
