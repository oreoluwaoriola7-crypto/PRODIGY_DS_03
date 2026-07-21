import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              confusion_matrix, classification_report, roc_curve, auc)

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 150
RANDOM_STATE = 42

# =========================================================
# 1. LOAD DATA
# =========================================================
df = pd.read_csv('bank-additional-full.csv', sep=';')
print(f"Shape: {df.shape}")
print(f"Target distribution:\n{df['y'].value_counts()}")
print(f"Class balance: {df['y'].value_counts(normalize=True).round(3).to_dict()}")

# =========================================================
# 2. PREPROCESSING
# =========================================================
# NOTE: 'duration' (last call duration) is a known leakage feature per the UCI
# dataset documentation -- it's only known AFTER a call ends, so it can't be
# used in a realistic pre-call prediction model. We drop it for the main model.
df_model = df.drop(columns=['duration'])

# Encode target
df_model['y'] = df_model['y'].map({'no': 0, 'yes': 1})

# Encode categorical features
cat_cols = df_model.select_dtypes(include='object').columns.tolist()
print(f"\nCategorical columns to encode: {cat_cols}")

df_encoded = df_model.copy()
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    encoders[col] = le

X = df_encoded.drop(columns=['y'])
y = df_encoded['y']

# Train/test split (stratified due to class imbalance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)
print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

# =========================================================
# 3. HYPERPARAMETER TUNING
# =========================================================
param_grid = {
    'max_depth': [4, 5, 6, 8, 10],
    'min_samples_split': [20, 50, 100],
    'min_samples_leaf': [10, 20, 50],
    'criterion': ['gini', 'entropy']
}

base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight='balanced')
grid_search = GridSearchCV(base_tree, param_grid, cv=5, scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train)

print(f"\nBest params: {grid_search.best_params_}")
print(f"Best CV F1 score: {grid_search.best_score_:.4f}")

best_tree = grid_search.best_estimator_

# =========================================================
# 4. EVALUATION
# =========================================================
y_pred = best_tree.predict(X_test)
y_proba = best_tree.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n" + "="*50)
print("TEST SET PERFORMANCE")
print("="*50)
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print("\n" + classification_report(y_test, y_pred, target_names=['No', 'Yes']))

# =========================================================
# 5. VISUALIZATIONS
# =========================================================
import os
os.makedirs('charts', exist_ok=True)

# --- Chart 1: Confusion Matrix ---
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
ax.set_title('Confusion Matrix', fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('charts/01_confusion_matrix.png')
plt.close()

# --- Chart 2: ROC Curve ---
fig, ax = plt.subplots(figsize=(6, 6))
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
ax.plot(fpr, tpr, color='#4C72B0', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random guess')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve', fontsize=13, fontweight='bold')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('charts/02_roc_curve.png')
plt.close()

# --- Chart 3: Feature Importance ---
fig, ax = plt.subplots(figsize=(9, 7))
importances = pd.Series(best_tree.feature_importances_, index=X.columns).sort_values(ascending=True)
importances = importances[importances > 0]
ax.barh(importances.index, importances.values, color='#55A868')
ax.set_title('Feature Importance (Decision Tree)', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig('charts/03_feature_importance.png')
plt.close()

# --- Chart 4: Decision Tree Visualization (top levels only, for readability) ---
fig, ax = plt.subplots(figsize=(22, 12))
plot_tree(best_tree, max_depth=3, feature_names=X.columns, class_names=['No', 'Yes'],
          filled=True, rounded=True, fontsize=9, ax=ax)
ax.set_title('Decision Tree (top 3 levels shown)', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('charts/04_decision_tree.png')
plt.close()

# --- Chart 5: Target class distribution ---
fig, ax = plt.subplots(figsize=(6, 5))
counts = df['y'].value_counts()
ax.bar(counts.index, counts.values, color=['#C44E52', '#55A868'])
for i, v in enumerate(counts.values):
    ax.text(i, v + 300, f'{v:,} ({v/len(df)*100:.1f}%)', ha='center', fontsize=10)
ax.set_title('Target Class Distribution (Subscribed to Term Deposit)', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Customers')
plt.tight_layout()
plt.savefig('charts/05_class_distribution.png')
plt.close()

print("\nAll charts saved to charts/")

# =========================================================
# 6. SAVE RESULTS SUMMARY
# =========================================================
with open('model_results.txt', 'w') as f:
    f.write("BANK MARKETING - DECISION TREE CLASSIFIER RESULTS\n")
    f.write("="*50 + "\n\n")
    f.write(f"Dataset shape: {df.shape}\n")
    f.write(f"Target distribution: {df['y'].value_counts().to_dict()}\n\n")
    f.write(f"Best hyperparameters: {grid_search.best_params_}\n")
    f.write(f"Best CV F1 score: {grid_search.best_score_:.4f}\n\n")
    f.write(f"Test Accuracy:  {acc:.4f}\n")
    f.write(f"Test Precision: {prec:.4f}\n")
    f.write(f"Test Recall:    {rec:.4f}\n")
    f.write(f"Test F1 Score:  {f1:.4f}\n")
    f.write(f"Test ROC AUC:   {roc_auc:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_pred, target_names=['No', 'Yes']))
    f.write("\nTop 10 Feature Importances:\n")
    f.write(importances.sort_values(ascending=False).head(10).to_string())

print("\nSaved model_results.txt")
