import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, classification_report, accuracy_score,
                             roc_curve, auc, roc_auc_score)
from sklearn.preprocessing import label_binarize
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "Autoimmune_Disorder_10k_with_All_Disorders.csv"
RANDOM_STATE = 42


df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
display(df.head())
display(df.info())
display(df.describe(include='all').T)

missing = df.isnull().sum().sort_values(ascending=False)
display(missing[missing > 0])

possible_target_names = ['disease', 'diagnosis', 'target', 'disorder', 'label']
target_col = None
for name in possible_target_names:
    for c in df.columns:
        if c.lower() == name:
            target_col = c
            break
    if target_col:
        break

if target_col is None:
    target_col = df.columns[-1]

print("Using target column:", target_col)

possible_id_cols = ['id', 'patient_id', 'patient', 'pid']
id_cols = [c for c in df.columns if c.lower() in possible_id_cols]
symptom_cols = [c for c in df.columns if c not in id_cols + [target_col]]

print("Sample symptom columns (first 15):", symptom_cols[:15])
print("Total features:", len(symptom_cols))

empty_cols = [c for c in df.columns if df[c].isnull().all()]
if empty_cols:
    print("Dropping empty columns:", empty_cols)
    df.drop(columns=empty_cols, inplace=True)

initial_len = len(df)
df.drop_duplicates(inplace=True)
print(f"Dropped {initial_len - len(df)} duplicated rows")

numeric_cols = df[symptom_cols].select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in symptom_cols if c not in numeric_cols]

print("Numeric symptom columns:", numeric_cols[:10])
print("Categorical symptom columns:", categorical_cols[:10])

num_imputer = SimpleImputer(strategy='median')
df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])

cat_imputer = SimpleImputer(strategy='most_frequent')
if categorical_cols:
    df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])

display(df[symptom_cols].isnull().sum().sum())


def apply_thresholds(df_in, threshold_map=None, method='median', percentile=75, auto_binarize=True):
    """
    - df_in: dataframe
    - threshold_map: dict mapping column->threshold value. If provided, used directly.
    - method: 'median'|'mean'|'percentile' used when threshold_map not provided.
    - percentile: percentile value if method == 'percentile'
    - auto_binarize: if True, numeric columns will be converted to binary based on thresholds.
    Returns new dataframe (copy).
    """
    df = df_in.copy()
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()

    thresholds = {}
    # Build thresholds
    for col in numeric:
        if threshold_map and col in threshold_map:
            thresholds[col] = threshold_map[col]
        else:
            if method == 'median':
                thresholds[col] = df[col].median()
            elif method == 'mean':
                thresholds[col] = df[col].mean()
            elif method == 'percentile':
                thresholds[col] = np.percentile(df[col].dropna(), percentile)
            else:
                thresholds[col] = df[col].median()

    if auto_binarize:
        for col, t in thresholds.items():
            # create binary column col+'_bin'
            df[col + "_bin"] = (df[col] >= t).astype(int)
        # Optionally drop original numeric columns after binarization:
        return df, thresholds
    else:
        return df, thresholds

# Example usage: auto thresholds using median and binarize numeric cols
df_thresh, thresholds = apply_thresholds(df, method='median', auto_binarize=True)
print("Example thresholds (first 10):", dict(list(thresholds.items())[:10]))


bin_cols = [c for c in df_thresh.columns if c.endswith('_bin')]
cat_cols = [c for c in df_thresh.columns if (c in categorical_cols)]

print("Bin cols used:", len(bin_cols))
print("Categorical cols used:", len(cat_cols))

X = df_thresh[bin_cols + cat_cols].copy()
y = df[target_col].copy()

le = LabelEncoder()
y_enc = le.fit_transform(y)
print("Classes:", list(le.classes_))


if cat_cols:
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

print("Final feature shape:", X.shape)

scaler = StandardScaler()
non_binary_cols = [c for c in X.columns if not set(X[c].unique()).issubset({0,1})]
if non_binary_cols:
    X[non_binary_cols] = scaler.fit_transform(X[non_binary_cols])
    print("Applied scaling to:", non_binary_cols[:10])


X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=RANDOM_STATE, stratify=y_enc)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

def plot_class_distribution(labels, title="Class distribution"):
    unique, counts = np.unique(labels, return_counts=True)
    plt.figure(figsize=(10,4))
    plt.bar([le.classes_[u] for u in unique], counts)
    plt.xticks(rotation=45, ha='right')
    plt.title(title)
    plt.tight_layout()
    plt.show()

plot_class_distribution(y_enc, title="Overall class distribution")
plot_class_distribution(y_train, title="Training set class distribution")

sm = SMOTE(random_state=RANDOM_STATE)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print("After SMOTE, class distribution in train:")
plot_class_distribution(y_train_res, title="Training set after SMOTE")


rf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight='balanced', n_jobs=-1)
rf.fit(X_train_res, y_train_res)

y_pred = rf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=le.classes_))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=le.classes_, yticklabels=le.classes_, cbar=False)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

feat_importances = pd.Series(rf.feature_importances_, index=X.columns)
topk = feat_importances.sort_values(ascending=False).head(30)

plt.figure(figsize=(8,10))
topk[::-1].plot(kind='barh')
plt.title('Top 30 Feature Importances (Random Forest)')
plt.tight_layout()
plt.show()

n_classes = len(le.classes_)
y_test_binarized = label_binarize(y_test, classes=range(n_classes))
y_score = rf.predict_proba(X_test) if hasattr(rf, "predict_proba") else None

if y_score is not None:
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    plt.figure(figsize=(10,8))
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_binarized[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        plt.plot(fpr[i], tpr[i], label=f"{le.classes_[i]} (AUC = {roc_auc[i]:.2f})")
    plt.plot([0, 1], [0, 1], linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (One-vs-Rest)')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()
else:
    print("Model has no predict_proba; can't plot ROC curves.")

model_out = "autoimmune_rf_model.joblib"
joblib.dump({
    'model': rf,
    'label_encoder': le,
    'thresholds': thresholds,
    'feature_columns': X.columns.tolist(),
    'scaler': scaler if non_binary_cols else None
}, model_out)
print("Saved model artifact to:", model_out)

def predict_from_symptom_row(row, model_data_path=model_out, threshold_map=None, method='median'):
    """
    row: single-row pd.Series or dict with symptom columns (same names as original CSV)
    Returns predicted disease label and probabilities.
    """
    artifacts = joblib.load(model_data_path)
    rf_model = artifacts['model']
    le = artifacts['label_encoder']
    thresholds = artifacts['thresholds']
    feature_columns = artifacts['feature_columns']
    scaler_saved = artifacts.get('scaler', None)

    # Convert to DataFrame
    r = pd.DataFrame([row])
    # Apply same thresholding rules: create bin columns
    for col, t in thresholds.items():
        if col in r.columns:
            r[col + "_bin"] = int(r[col]) >= t
        else:
            # If missing column, assume 0
            r[col + "_bin"] = 0

    # Keep only the feature columns
    Xr = r.reindex(columns=feature_columns, fill_value=0)
    # Scale if needed
    if scaler_saved and scaler_saved is not None:
        non_bin_cols = [c for c in Xr.columns if not set(Xr[c].unique()).issubset({0,1})]
        if non_bin_cols:
            Xr[non_bin_cols] = scaler_saved.transform(Xr[non_bin_cols])
    probs = rf_model.predict_proba(Xr)[0]
    pred_class = le.inverse_transform([np.argmax(probs)])[0]
    return pred_class, dict(zip(le.classes_, probs.round(4)))

# Example: assuming dataset has a column 'fever' you could do:
# example_row = {'fever': 101.2, 'fatigue': 1, 'some_symptom': 0}
# predict_from_symptom_row(example_row)


df = pd.read_csv("Autoimmune_Disorder_10k_with_All_Disorders.csv")

# Identify target column (update if your target column has a different name)
target_col = "Diagnosis"

# If Patient_ID column exists, use it, else use index
id_col = "Patient_ID" if "Patient_ID" in df.columns else None

# Feature columns = all except target (and ID if present)
feature_cols = [c for c in df.columns if c not in [target_col] + ([id_col] if id_col else [])]

# Pick a random patient
sample_idx = random.randint(0, len(df) - 1)
sample_row = df.loc[sample_idx, feature_cols]

# Show which row we're predicting for
if id_col:
    print(f" Predicting disorder for Patient_ID: {df.loc[sample_idx, id_col]}")
else:
    print(f" Predicting disorder for patient at index: {sample_idx}")

# Run model inference (using your trained model + predict_from_symptom_row function)
predicted_disorder, probabilities = predict_from_symptom_row(sample_row.to_dict())

# Display predictions
print("\n Predicted Autoimmune Disorder:", predicted_disorder)
print("\n Probability Distribution (Top 5):")
for disorder, prob in sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:5]:
    print(f"{disorder:40s}: {prob}")

# Optional: compare with actual
actual_disorder = df.loc[sample_idx, target_col]
print(f"\n Actual Disorder in dataset: {actual_disorder}")


