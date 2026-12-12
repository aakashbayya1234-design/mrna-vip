"""Module 1: leakage-safe cleaning, ML comparison, metrics and model persistence."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             accuracy_score, roc_curve, roc_auc_score)
from src.config import DATA_DIR, OUTPUT_DIR, FIGURES_DIR

REQUIRED_COLUMNS = ['Patient_ID','Age','Biomarker_Level','Pre_Existing_Conditions',
                    'Vaccine_Dose_mcg','Prior_Reaction_History','Reaction_Score']
NUMERIC = ['Age','Biomarker_Level','Vaccine_Dose_mcg','Pre_Existing_Conditions']
CATEGORICAL = ['Prior_Reaction_History']
FEATURES = NUMERIC + CATEGORICAL
TARGET = 'Reaction_Score'


def load_and_validate(path=DATA_DIR/'patient_records.csv'):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required column(s): {', '.join(missing)}")
    if df.empty:
        raise ValueError('Dataset contains no patient records.')
    if df[TARGET].isna().any() or not set(df[TARGET].unique()).issubset({0,1}):
        raise ValueError('Reaction_Score must be complete and contain only 0/1 labels.')
    return df[REQUIRED_COLUMNS].copy()


def build_pipeline(model):
    numeric_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')),
                             ('scaler', StandardScaler())])
    categorical_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                                 ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    prep = ColumnTransformer([('numeric', numeric_pipe, NUMERIC),
                              ('categorical', categorical_pipe, CATEGORICAL)])
    return Pipeline([('preprocess', prep), ('classifier', model)])


def run_training(data_path=DATA_DIR/'patient_records.csv'):
    df = load_and_validate(data_path)
    missing_before = df.isna().sum().astype(int).to_dict()
    # A clean copy is exported with full-data medians/mode for audit/EDA only.
    # Model imputation is fitted inside each training fold to prevent leakage.
    cleaned = df.copy()
    for c in NUMERIC:
        cleaned[c] = cleaned[c].fillna(cleaned[c].median())
    cleaned[CATEGORICAL[0]] = cleaned[CATEGORICAL[0]].fillna(cleaned[CATEGORICAL[0]].mode().iloc[0])
    cleaned.to_csv(DATA_DIR/'patient_records_clean.csv', index=False)

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        'logistic_regression': build_pipeline(LogisticRegression(max_iter=1500, class_weight='balanced')),
        'random_forest': build_pipeline(RandomForestClassifier(n_estimators=300, random_state=42,
                                                               class_weight='balanced', min_samples_leaf=2))
    }
    results, fitted = {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:,1]
        report = classification_report(y_test, pred, output_dict=True, zero_division=0)
        results[name] = {'accuracy': float(accuracy_score(y_test,pred)),
                         'f1': float(f1_score(y_test,pred)),
                         'roc_auc': float(roc_auc_score(y_test,prob)),
                         'classification_report': report,
                         'confusion_matrix': confusion_matrix(y_test,pred).tolist()}
        fitted[name] = model
        fig, ax = plt.subplots(figsize=(4.5,4))
        ax.imshow(confusion_matrix(y_test,pred), cmap='Blues')
        ax.set(title=f'{name.replace("_"," ").title()} — Confusion Matrix',
               xlabel='Predicted label', ylabel='True label', xticks=[0,1], yticks=[0,1])
        for (i,j),v in np.ndenumerate(confusion_matrix(y_test,pred)):
            ax.text(j,i,str(v),ha='center',va='center')
        fig.tight_layout(); fig.savefig(FIGURES_DIR/f'{name}_confusion_matrix.png',dpi=160); plt.close(fig)
    best_name = max(results, key=lambda n: results[n]['f1'])
    best = fitted[best_name]
    joblib.dump(best, OUTPUT_DIR/'risk_model.joblib')
    joblib.dump({'model_name':best_name,'features':FEATURES}, OUTPUT_DIR/'risk_model_metadata.joblib')
    # ROC arrays persisted for dashboard; all values are from held-out predictions.
    best_prob = best.predict_proba(X_test)[:,1]
    fpr,tpr,_ = roc_curve(y_test,best_prob)
    np.savez(OUTPUT_DIR/'roc_data.npz', fpr=fpr, tpr=tpr, auc=roc_auc_score(y_test,best_prob))
    summary = {'rows':len(df),'missing_before_imputation':missing_before,
               'class_balance':{str(k):int(v) for k,v in y.value_counts().sort_index().items()},
               'models':results,'selected_model':best_name,
               'selection_metric':'test-set F1; educational demonstration only'}
    (OUTPUT_DIR/'risk_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    # EDA: distribution, class balance, and numeric correlation.
    fig,ax=plt.subplots(figsize=(7,4)); ax.hist(df['Age'],bins=15); ax.set(title='Patient Age Distribution',xlabel='Age',ylabel='Records'); fig.tight_layout(); fig.savefig(FIGURES_DIR/'age_distribution.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(5,4)); y.value_counts().sort_index().plot(kind='bar',ax=ax); ax.set(title='Reaction Score Class Balance',xlabel='Reaction score (0=low, 1=high)',ylabel='Records'); fig.tight_layout(); fig.savefig(FIGURES_DIR/'class_balance.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5)); cleaned[NUMERIC+[TARGET]].corr().style if False else None
    corr=cleaned[NUMERIC+[TARGET]].corr(); im=ax.imshow(corr,cmap='coolwarm',vmin=-1,vmax=1); ax.set_xticks(range(len(corr)),corr.columns,rotation=45,ha='right'); ax.set_yticks(range(len(corr)),corr.columns); ax.set_title('Numeric Feature Correlation'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(FIGURES_DIR/'correlation_heatmap.png',dpi=150); plt.close(fig)
    return summary


def predict_patient(patient: dict):
    model_path=OUTPUT_DIR/'risk_model.joblib'
    if not model_path.exists(): run_training()
    model=joblib.load(model_path)
    row=pd.DataFrame([{k:patient.get(k) for k in FEATURES}])
    probability=float(model.predict_proba(row)[0,1])
    return {'risk_label':'High' if probability>=0.5 else 'Low',
            'risk_probability':probability,'predicted_class':int(probability>=0.5)}

if __name__=='__main__':
    print(json.dumps(run_training(),indent=2))
