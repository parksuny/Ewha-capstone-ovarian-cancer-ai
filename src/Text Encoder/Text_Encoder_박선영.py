#!/usr/bin/env python
# coding: utf-8

# In[259]:


import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, classification_report, recall_score, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier
# from catboost import CatBoostClassifier -> Catboost도 비교하고 싶었는데 안 깔려있음

df = pd.read_csv("/tf/nasw/dataset001/preprocessed/Tabular_final_master_dataset.csv")

print(df.shape)
print(df.columns.tolist())
print(df.head())

missing_pct_i = (df.isna().mean() * 100).sort_values(ascending=False)
missing_table_i = missing_pct_i.round(2).to_frame("missing_%")

print("\n==============================")
print("[컬럼별 결측률]")
print(missing_table_i)


# In[260]:


# 공통 함수 정의 (평가, 전처리)

# binary 평가 함수 
def evaluate_binary(y_true, y_pred, y_prob=None):
    metrics = {
        "accuracy": accuracy_score(y_true,t_pred),
        "f1": f1_score(y_true,y_pred),
        "recall": recall_score(y_true, y_pred),
        "sensitivity": recall_score(y_true,y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred)
    }

    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        if y_prob.ndim > 1:
            y_prob = y_prob[:,1]
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
    else:
        metrics["roc_auc"]=np.nan

    return metrics

#multi class 평가용 - stage 2
def evaluate_multiclass(y_true, y_pred):
    metrics = {
        "accuracy": accuracy_score(y_true,t_pred),
        "f1": f1_score(y_true,y_pred, average="macro"),
        "recall": recall_score(y_true, y_pred, average="macro"),
        "sensitivity": recall_score(y_true,y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "roc_auc": np.nan
    }

    return metrics

def sum_confusion_matrix(results_df):
    first_cm = np.array(results_df["confusion_matrix"].iloc[0], dtype=int)
    total_cm = np.zeros_like(first_cm)

    for cm in results_df["confusion_matrix"]:
        total_cm +=np.array(cm)
    return total_cm


# In[261]:


# 모델 사용 전 전처리
def split_num_cat(df,feature_cols):
    num_cols = df[feature_cols].select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [ c for c in feature_cols if c not in num_cols]
    return num_cols, cat_cols

def make_preprocessor(df, feature_cols, for_mlp=False):
    num_cols, cat_cols = split_num_cat(df, feature_cols)

    if for_mlp:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
    else:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])

    return preprocessor, num_cols, cat_cols


# In[262]:


print(df["FRST_DIAG_NM"].value_counts())


# In[312]:


# Stage별 dataset 정의

def make_stage1_df(df):

    out=df.copy()

    target_col="label" #0이면 양성종양, 1이면 암

    # 이 칼럼을 그냥 외워버리는 것 같아서 출생년도로 변경

    out["Birth_YM"] = out["Birth_YM"].astype(str).str.strip().str[:4]
    out["Birth_YM"] = pd.to_numeric(out["Birth_YM"], errors="coerce")

    exclude_cols = [
        "PT_ID", "fold", "split",
        target_col,
        "POSTOP_PATH", #수술 후 병리조직 검사 결과
        "RLPS_YN", # 질병 재발 여부
        "FRST_DIAG_YM", # 최초중증 진단 년월/양성종양 수술 년월
        "FRST_DIAG_NM", # 최초 진단명
        "FRST_OPRT_YM", # 최초 수술년월
        "FIGO_STAG", # 최초 수술 후 임상병기
        "tumor_type", # 수술 전 초음파/CT 결과
        "HTLG_TYPE_CMNT" # 조직 검사 결과
    ]

    feature_cols = [ c for c in out.columns if c not in exclude_cols]

    return out, feature_cols, target_col

def make_stage2_df(df):

    out=df[df["label"]==1].copy()

    target_col="tumor_type" # 수술 전 초음파/CT 결과

    exclude_cols = [
        "PT_ID", "fold", "split",
        "label",
        "POSTOP_PATH", #수술 후 병리조직 검사 결과
        "RLPS_YN", # 질병 재발 여부
        "FRST_DIAG_YM", # 최초중증 진단 년월/양성종양 수술 년월
        # FRST_DIAG_NM", # 최초 진단명
        "FRST_OPRT_YM", # 최초 수술년월
        "FIGO_STAG", # 최초 수술 후 임상병기
        "HTLG_TYPE_CMNT", # 조직 검사 결과
        target_col
    ]

    # XGBoost 특성때문에 재매핑이 필요함
    out[target_col] = pd.to_numeric(out[target_col], errors="coerce")
    out = out[out[target_col].notna()].copy()
    out[target_col] = out[target_col].astype(int)

    # 연속 정수로 재인코딩
    classes = sorted(out[target_col].unique())
    class_to_idx = {c:i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    out[target_col] = out[target_col].map(class_to_idx)

    feature_cols = [ c for c in out.columns if c not in exclude_cols]
    print("tumor type(0,1,3,4,7) -> (0,1,2,3,4)")
    print("stage 2 class mapping:", class_to_idx )
    return out, feature_cols, target_col

def make_stage3_df(df):

    out=df[df["label"]==1].copy()

    out["RLPS_YN"] = pd.to_numeric(out["RLPS_YN"], errors="coerce")
    out=out[out["RLPS_YN"].isin([0.0,1.0])].copy()
    out["RLPS_YN"] = out["RLPS_YN"].astype(int) # csv데이터에서는 모르는 값이 있어 변환이 불가했음


    target_col="RLPS_YN" #재발 여부 1:재발, 0:재발 X

    exclude_cols = [
        "PT_ID", "fold", "split",
        "label",
        # "POSTOP_PATH", #수술 후 병리조직 검사 결과
        target_col # 질병 재발 여부
    ]

    feature_cols = [ c for c in out.columns if c not in exclude_cols]

    return out, feature_cols, target_col


# dataset 생성
stage1_df, stage1_features, stage1_target = make_stage1_df(df)
stage2_df, stage2_features, stage2_target = make_stage2_df(df)
stage3_df, stage3_features, stage3_target = make_stage3_df(df)


print("Stage1:", stage1_df.shape, len(stage1_features), stage1_target)
print("Stage2:", stage2_df.shape, len(stage2_features), stage2_target)
print("Stage3:", stage3_df.shape, len(stage3_features), stage3_target)

print("===============================================================================================================================================")
print("\nStage1 features")
print(stage1_features)
print("\nStage1 target distribution")
print(stage1_df[stage1_target].value_counts(dropna=False))

print("===============================================================================================================================================")
print("\nStage2 features")
print(stage2_features)
print("\nStage2 target distribution")
print(stage2_df[stage2_target].value_counts(dropna=False))

print("===============================================================================================================================================")
print("\nStage3 features")
print(stage3_features)
print("\nStage3 target distribution")
print(stage3_df[stage3_target].value_counts(dropna=False))
print("===============================================================================================================================================")


# In[304]:


# stage2와 3에서 dataset1으로 돌릴 경우

def make_stage1_sub2df(df):

    out=df.copy()

    # stage2에선 "tumor_type", stage3에서는 "RLPS_YN"
    target_col="tumor_type" 


    # 이 칼럼을 그냥 외워버리는 것 같아서 출생년도로 변경

    out["Birth_YM"] = out["Birth_YM"].astype(str).str.strip().str[:4]
    out["Birth_YM"] = pd.to_numeric(out["Birth_YM"], errors="coerce")

    out["RLPS_YN"] = pd.to_numeric(out["RLPS_YN"], errors="coerce")
    out=out[out["RLPS_YN"].isin([0.0,1.0])].copy()
    out["RLPS_YN"] = out["RLPS_YN"].astype(int)

    out=df[df["label"]==1].copy()

    exclude_cols = [
        "PT_ID", "fold", "split",
        target_col,
        "POSTOP_PATH", #수술 후 병리조직 검사 결과
        "RLPS_YN", # 질병 재발 여부
        "FRST_DIAG_YM", # 최초중증 진단 년월/양성종양 수술 년월
        "FRST_DIAG_NM", # 최초 진단명
        "FRST_OPRT_YM", # 최초 수술년월
        "FIGO_STAG", # 최초 수술 후 임상병기
        "tumor_type", # 수술 전 초음파/CT 결과
        "HTLG_TYPE_CMNT" # 조직 검사 결과
    ]

    # XGBoost 특성때문에 재매핑이 필요함
    out[target_col] = pd.to_numeric(out[target_col], errors="coerce")
    out = out[out[target_col].notna()].copy()
    out[target_col] = out[target_col].astype(int)

    # 연속 정수로 재인코딩
    classes = sorted(out[target_col].unique())
    class_to_idx = {c:i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    out[target_col] = out[target_col].map(class_to_idx)

    feature_cols = [ c for c in out.columns if c not in exclude_cols]

    return out, feature_cols, target_col

# stage2와 3에서 dataset1으로 돌릴 경우

def make_stage1_sub3df(df):

    out=df.copy()

    # stage2에선 "tumor_type", stage3에서는 "RLPS_YN"
    target_col="RLPS_YN" #0이면 양성종양, 1이면 암 


    # 이 칼럼을 그냥 외워버리는 것 같아서 출생년도로 변경

    out["Birth_YM"] = out["Birth_YM"].astype(str).str.strip().str[:4]
    out["Birth_YM"] = pd.to_numeric(out["Birth_YM"], errors="coerce")

    out["RLPS_YN"] = pd.to_numeric(out["RLPS_YN"], errors="coerce")
    out=out[out["RLPS_YN"].isin([0.0,1.0])].copy()
    out["RLPS_YN"] = out["RLPS_YN"].astype(int)

    out=df[df["label"]==1].copy()

    exclude_cols = [
        "PT_ID", "fold", "split",
        target_col,
        "POSTOP_PATH", #수술 후 병리조직 검사 결과
        "RLPS_YN", # 질병 재발 여부
        "FRST_DIAG_YM", # 최초중증 진단 년월/양성종양 수술 년월
        "FRST_DIAG_NM", # 최초 진단명
        "FRST_OPRT_YM", # 최초 수술년월
        "FIGO_STAG", # 최초 수술 후 임상병기
        "tumor_type", # 수술 전 초음파/CT 결과
        "HTLG_TYPE_CMNT" # 조직 검사 결과
    ]

    # XGBoost 특성때문에 재매핑이 필요함
    out[target_col] = pd.to_numeric(out[target_col], errors="coerce")
    out = out[out[target_col].notna()].copy()
    out[target_col] = out[target_col].astype(int)

    # 연속 정수로 재인코딩
    classes = sorted(out[target_col].unique())
    class_to_idx = {c:i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}

    out[target_col] = out[target_col].map(class_to_idx)

    feature_cols = [ c for c in out.columns if c not in exclude_cols]

    return out, feature_cols, target_col

stage_sub2_df, stage_sub2_features, stage_sub2_target = make_stage1_sub2df(df)
stage_sub3_df, stage_sub3_features, stage_sub3_target = make_stage1_sub3df(df)


# In[264]:


# Binary 모델 학습 함수 정의

def train_xgb_binary(train_df, val_df, feature_cols, target_col):
    preprocessor, _, _= make_preprocessor(train_df, feature_cols, for_mlp=False)

    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])

    y_train = train_df[target_col].copy()
    y_val = val_df[target_col].copy()

    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale_pos_weight = neg/pos if pos > 0 else 1.0

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=scale_pos_weight
)

    model.fit(X_train, y_train)

    pred = model.predict(X_val)
    prob = model.predict_proba(X_val)[:, 1]

    return (preprocessor, model), evaluate_binary(y_val,pred, prob)

def train_rf_binary(train_df, val_df, feature_cols, target_col):
    preprocessor, _, _= make_preprocessor(train_df, feature_cols, for_mlp=False)

    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])

    y_train = train_df[target_col].copy()
    y_val = val_df[target_col].copy()

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_val)
    prob = model.predict_proba(X_val)[:, 1]

    return (preprocessor, model), evaluate_binary(y_val,pred, prob)

def train_mlp_binary(train_df, val_df, feature_cols, target_col):
    preprocessor, _, _= make_preprocessor(train_df, feature_cols, for_mlp=True)

    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])

    y_train = train_df[target_col].copy()
    y_val = val_df[target_col].copy()

    model = MLPClassifier(
        hidden_layer_sizes=(128,64),
        activation="relu",
        max_iter=300,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_val)
    prob = model.predict_proba(X_val)[:, 1]

    return (preprocessor, model), evaluate_binary(y_val,pred, prob)


# Multiclass 함수 정의 
def train_xgb_multiclass(train_df, val_df, feature_cols, target_col):
    preprocessor, _, _= make_preprocessor(train_df, feature_cols, for_mlp=False)

    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])

    le = LabelEncoder()
    y_train = train_df[target_col].copy()
    y_val = val_df[target_col].copy()

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42,

    )

    model.fit(X_train, y_train)

    pred = model.predict(X_val)

    return (preprocessor, model,le), evaluate_multiclass(y_val,pred)

def train_rf_multiclass(train_df, val_df, feature_cols, target_col):
    preprocessor, _, _= make_preprocessor(train_df, feature_cols, for_mlp=False)

    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])

    le = LabelEncoder()
    y_train = train_df[target_col].copy()
    y_val = val_df[target_col].copy()

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)
    pred = model.predict(X_val)


    return (preprocessor, model, le), evaluate_multiclass(y_val,pred)

def train_mlp_multiclass(train_df, val_df, feature_cols, target_col):
    preprocessor, _, _= make_preprocessor(train_df, feature_cols, for_mlp=True)

    X_train = preprocessor.fit_transform(train_df[feature_cols])
    X_val = preprocessor.transform(val_df[feature_cols])

    le = LabelEncoder()
    y_train = train_df[target_col].copy()
    y_val = val_df[target_col].copy()

    model = MLPClassifier(
        hidden_layer_sizes=(128,64),
        activation="relu",
        max_iter=300,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_val)

    return (preprocessor, model, le), evaluate_multiclass(y_val,pred)


# In[265]:


# 5 fold 방식

def run_5fold_binary(df_stage, feature_cols, target_col, model_name):
    results=[]

    for fold in sorted(df_stage["fold"].unique()):
        train_df = df_stage[(df_stage["fold"] == fold) & (df_stage["split"] =="train")].copy()
        val_df = df_stage[(df_stage["fold"] == fold) & (df_stage["split"] =="val")].copy()

        if model_name == "xgb":
            _, metrics = train_xgb_binary(train_df, val_df, feature_cols, target_col)
        elif model_name == "rf":
            _, metrics = train_rf_binary(train_df, val_df, feature_cols, target_col)
        elif model_name == "mlp":
            _, metrics = train_mlp_binary(train_df, val_df, feature_cols, target_col)
        else:
            raise ValueError("model_name must ne one of (xgb, rf, mlp)")

        results.append({
            "fold": fold,
            "roc_auc": metrics["roc_auc"],
            "f1": metrics["f1"],
            "recall": metrics["recall"],
            "confusion_matrix": metrics["confusion_matrix"]
        })

    results_df = pd.DataFrame(results)

    summary_df = results_df[["roc_auc", "f1", "recall"]].agg(["mean","std"]).T.reset_index()
    summary_df.columns = ["metric", "mean", "std"]

    return results_df, summary_df

def run_5fold_multiclass(df_stage, feature_cols, target_col, model_name):
    results=[]

    for fold in sorted(df_stage["fold"].unique()):
        train_df = df_stage[(df_stage["fold"] == fold) & (df_stage["split"] =="train")].copy()
        val_df = df_stage[(df_stage["fold"] == fold) & (df_stage["split"] =="val")].copy()

        if model_name == "xgb":
            _, metrics = train_xgb_multiclass(train_df, val_df, feature_cols, target_col)
        elif model_name == "rf":
            _, metrics = train_rf_multiclass(train_df, val_df, feature_cols, target_col)
        elif model_name == "mlp":
            _, metrics = train_mlp_multiclass(train_df, val_df, feature_cols, target_col)
        else:
            raise ValueError("model_name must ne one of (xgb, rf, mlp)")

        results.append({
            "fold": fold,
            "roc_auc": metrics["roc_auc"],
            "f1": metrics["f1"],
            "recall": metrics["recall"],
            "confusion_matrix": metrics["confusion_matrix"]
        })

    results_df = pd.DataFrame(results)

    summary_df = results_df[["roc_auc", "f1", "recall"]].agg(["mean","std"]).T.reset_index()
    summary_df.columns = ["metric", "mean", "std"]

    return results_df, summary_df


# In[266]:


# MLP 오류 확인용 코드

fold = 5

train_df = stage1_df[(stage1_df["fold"] == fold) & (stage1_df["split"] =="train")].copy()
val_df = stage1_df[(stage1_df["fold"] == fold) & (stage1_df["split"] =="val")].copy()

print("train shape:", train_df.shape)
print("val shape:", val_df.shape)
preprocessor, _, _= make_preprocessor(train_df, stage1_features, for_mlp=True)

X_train = preprocessor.fit_transform(train_df[stage1_features])
X_val = preprocessor.transform(val_df[stage1_features])

if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()
if hasattr(X_val, "toarray"):
    X_val = X_val.toarray()

print("X_train shape", X_train.shape)
print("X_cal shape:", X_val.shape)

print("X_train Nan 개수", np.isnan(X_train).sum())
print("X_val Nan 개수", np.isnan(X_val).sum())

print("X_train inf 개수:", np.isinf(X_train).sum())
print("X_val inf 개수:", np.isinf(X_val).sum())



# In[284]:


# 실행

# stage 1
stage1_results_xgb, stage1_summary_xgb = run_5fold_binary(
    stage1_df, stage1_features, stage1_target, model_name="xgb"
)

stage1_results_rf, stage1_summary_rf = run_5fold_binary(
    stage1_df, stage1_features, stage1_target, model_name="rf"
)

stage1_results_mlp, stage1_summary_mlp = run_5fold_binary(
    stage1_df, stage1_features, stage1_target, model_name="mlp"
)

print("Stage1 XGBoost")
print(stage1_summary_xgb)
print("==============================")
print("Stage1 RF")
print(stage1_summary_rf)
print("==============================")
print("Stage1 MLP")
print(stage1_summary_mlp)

xgb_total_cm = sum_confusion_matrix(stage1_results_xgb)
rf_total_cm = sum_confusion_matrix(stage1_results_rf)
mlp_total_cm = sum_confusion_matrix(stage1_results_mlp)

print("===============================")
print("XGB total confusion matrix")
print(xgb_total_cm)

print("RF total confusion matrix")
print(rf_total_cm)

print("MLP total confusion matrix")
print(mlp_total_cm)



# In[286]:


# 변수 중요도 확인 -> 누수 데이터 가능성
train_df = stage1_df[(stage1_df["fold"] == fold) & (stage1_df["split"] =="train")].copy()
val_df = stage1_df[(stage1_df["fold"] == fold) & (stage1_df["split"] =="val")].copy()

model, metrics = train_xgb_binary(train_df, val_df, stage1_features, stage1_target)
preprocessor, clf = model

feature_names = preprocessor.get_feature_names_out()
importances = clf.feature_importances_

imp_df = pd.DataFrame({
    "features": feature_names,
    "importance": importances
    }).sort_values("importance", ascending=False)

print(imp_df.head(30))


# In[269]:


# stage 2
stage2_results_xgb, stage2_summary_xgb = run_5fold_multiclass(
    stage2_df, stage2_features, stage2_target, model_name="xgb"
)

stage2_results_rf, stage2_summary_rf = run_5fold_multiclass(
    stage2_df, stage2_features, stage2_target, model_name="rf"
)

stage2_results_mlp, stage2_summary_mlp = run_5fold_multiclass(
    stage2_df, stage2_features, stage2_target, model_name="mlp"
)

print("Stage2 XGBoost")
print(stage2_summary_xgb)

print("\n===============================")
print("Stage2 RF")
print(stage2_summary_rf)

print("\n===============================")
print("Stage2 MLP")
print(stage2_summary_mlp)

xgb_total_cm_2 = sum_confusion_matrix(stage2_results_xgb)
rf_total_cm_2 = sum_confusion_matrix(stage2_results_rf)
mlp_total_cm_2 = sum_confusion_matrix(stage2_results_mlp)

print("===============================")
print("XGB total confusion matrix")
print(xgb_total_cm_2)

print("\n===============================")
print("RF total confusion matrix")
print(rf_total_cm_2)

print("\n===============================")
print("MLP total confusion matrix")
print(mlp_total_cm_2)



# In[280]:


# 변수 중요도 확인 -> 누수 데이터 가능성

train_df_2 = stage2_df[(stage2_df["fold"] == fold) & (stage2_df["split"] =="train")].copy()
val_df_2 = stage2_df[(stage2_df["fold"] == fold) & (stage2_df["split"] =="val")].copy()

model_2, metrics_2 = train_xgb_multiclass(train_df_2, val_df_2, stage2_features, stage2_target)
preprocessor_2, clf_2, le_2 = model_2

feature_names_2 = preprocessor_2.get_feature_names_out()
importances_2 = clf_2.feature_importances_

imp_df_2 = pd.DataFrame({
    "features": feature_names_2,
    "importance": importances_2
    }).sort_values("importance", ascending=False)

print(imp_df_2.head(20))


# In[313]:


# stage 3
stage3_results_xgb, stage3_summary_xgb = run_5fold_binary(
    stage3_df, stage3_features, stage3_target, model_name="xgb"
)

stage3_results_rf, stage3_summary_rf = run_5fold_binary(
    stage3_df, stage3_features, stage3_target, model_name="rf"
)

stage3_results_mlp, stage3_summary_mlp = run_5fold_binary(
    stage3_df, stage3_features, stage3_target, model_name="mlp"
)

print("Stage3 XGBoost")
print(stage3_summary_xgb)
print("===============================")

print("\nStage3 RF")
print(stage3_summary_rf)

print("===============================")
print("\nStage3 MLP")
print(stage3_summary_mlp)

xgb_total_cm_3 = sum_confusion_matrix(stage3_results_xgb)
rf_total_cm_3 = sum_confusion_matrix(stage3_results_rf)
mlp_total_cm_3 = sum_confusion_matrix(stage3_results_mlp)

print("\n===============================")
print("XGB total confusion matrix")
print(xgb_total_cm_3)

print("===============================")
print("RF total confusion matrix")
print(rf_total_cm_3)

print("===============================")
print("MLP total confusion matrix")
print(mlp_total_cm_3)


# In[315]:


# 변수 중요도 확인 -> 누수 데이터 가능성
train_df_3 = stage3_df[(stage3_df["fold"] == fold) & (stage3_df["split"] =="train")].copy()
val_df_3 = stage3_df[(stage3_df["fold"] == fold) & (stage3_df["split"] =="val")].copy()

model_3, metrics_3 = train_xgb_binary(train_df_3, val_df_3, stage3_features, stage3_target)
preprocessor_3, clf_3 = model_3

feature_names_3 = preprocessor_3.get_feature_names_out()
importances_3= clf_3.feature_importances_

imp_df = pd.DataFrame({
    "features": feature_names_3,
    "importance": importances_3
    }).sort_values("importance", ascending=False)

print(imp_df.head(30))


# In[305]:


# =============================================================
# stage1 dataset으로 돌려보기
# stage 2



stage2_results_xgb, stage2_summary_xgb = run_5fold_multiclass(
    stage_sub2_df, stage_sub2_features, stage_sub2_target, model_name="xgb"
)

stage2_results_rf, stage2_summary_rf = run_5fold_multiclass(
    stage_sub2_df, stage_sub2_features, stage_sub2_target, model_name="rf"
)

stage2_results_mlp, stage2_summary_mlp = run_5fold_multiclass(
    stage_sub2_df, stage_sub2_features, stage_sub2_target, model_name="mlp"
)

print("Stage2 XGBoost")
print(stage2_summary_xgb)

print("\n===============================")
print("Stage2 RF")
print(stage2_summary_rf)

print("\n===============================")
print("Stage2 MLP")
print(stage2_summary_mlp)

xgb_total_cm_2 = sum_confusion_matrix(stage2_results_xgb)
rf_total_cm_2 = sum_confusion_matrix(stage2_results_rf)
mlp_total_cm_2 = sum_confusion_matrix(stage2_results_mlp)

print("===============================")
print("XGB total confusion matrix")
print(xgb_total_cm_2)

print("\n===============================")
print("RF total confusion matrix")
print(rf_total_cm_2)

print("\n===============================")
print("MLP total confusion matrix")
print(mlp_total_cm_2)



# In[306]:


# 변수 중요도 확인 -> 누수 데이터 가능성
# stage_sub2_df, stage_sub2_features, stage_sub2_target

train_df_2 = stage_sub2_df[(stage_sub2_df["fold"] == fold) & (stage_sub2_df["split"] =="train")].copy()
val_df_2 = stage_sub2_df[(stage_sub2_df["fold"] == fold) & (stage_sub2_df["split"] =="val")].copy()

model_2, metrics_2 = train_xgb_multiclass(train_df_2, val_df_2, stage_sub2_features, stage_sub2_target)
preprocessor_2, clf_2, le_2 = model_2

feature_names_2 = preprocessor_2.get_feature_names_out()
importances_2 = clf_2.feature_importances_

imp_df_2 = pd.DataFrame({
    "features": feature_names_2,
    "importance": importances_2
    }).sort_values("importance", ascending=False)

print(imp_df_2.head(20))


# In[307]:


# =============================================================
# stage1 dataset으로 돌려보기

# stage 3
stage3_results_xgb, stage3_summary_xgb = run_5fold_binary(
    stage_sub3_df, stage_sub3_features, stage_sub3_target, model_name="xgb"
)

stage3_results_rf, stage3_summary_rf = run_5fold_binary(
  stage_sub3_df, stage_sub3_features, stage_sub3_target, model_name="rf"
)

stage3_results_mlp, stage3_summary_mlp = run_5fold_binary(
    stage_sub3_df, stage_sub3_features, stage_sub3_target, model_name="mlp"
)

print("Stage3 XGBoost")
print(stage3_summary_xgb)
print("===============================")

print("\nStage3 RF")
print(stage3_summary_rf)

print("===============================")
print("\nStage3 MLP")
print(stage3_summary_mlp)

xgb_total_cm_3 = sum_confusion_matrix(stage3_results_xgb)
rf_total_cm_3 = sum_confusion_matrix(stage3_results_rf)
mlp_total_cm_3 = sum_confusion_matrix(stage3_results_mlp)

print("\n===============================")
print("XGB total confusion matrix")
print(xgb_total_cm_3)

print("===============================")
print("RF total confusion matrix")
print(rf_total_cm_3)

print("===============================")
print("MLP total confusion matrix")
print(mlp_total_cm_3)


# In[308]:


# 변수 중요도 확인 -> 누수 데이터 가능성
#stage_sub3_df, stage_sub3_features, stage_sub3_target,

train_df_3 = stage_sub3_df[(stage_sub3_df["fold"] == fold) & (stage_sub3_df["split"] =="train")].copy()
val_df_3 = stage_sub3_df[(stage_sub3_df["fold"] == fold) & (stage_sub3_df["split"] =="val")].copy()

model_3, metrics_3 = train_xgb_binary(train_df_3, val_df_3, stage_sub3_features, stage_sub3_target)
preprocessor_3, clf_3 = model_3

feature_names_3 = preprocessor_3.get_feature_names_out()
importances_3= clf_3.feature_importances_

imp_df = pd.DataFrame({
    "features": feature_names_3,
    "importance": importances_3
    }).sort_values("importance", ascending=False)

print(imp_df.head(30))


# In[337]:


# step 3 cols들 csv 파일 생성


# unknown 행은 -1로 변경
def date_to_year(df, date_cols):

    new_df = df.copy()
    new_df["RLPS_YN"] = new_df["RLPS_YN"].replace(['NaN'], np.nan)
    new_df["RLPS_YN"] = new_df["RLPS_YN"].fillna(-1)
    new_df["RLPS_YN"] = new_df["RLPS_YN"].astype(int)

    unknown_tokens = {
        'Unknown', 'unknown', 'Missing', 'missing' , 'nan',
        'NaN', 'N/A', 'n/a','', 'none'
    }



    for col in date_cols:
        if col not in new_df.columns:
            print("[col] : 컬럼 없음")
            continue

        raw = new_df[col].astype(str).str.strip()
        temp = raw.where(~raw.isin(unknown_tokens), np.nan)

        parsed = pd.to_datetime(temp, errors='coerce', format='mixed')

        year_from_str = temp.astype(str).str.extract(r'(\d{4})')[0]


        year = parsed.dt.year.astype('Float64')
        year = year.fillna(pd.to_numeric(year_from_str, errors='coerce').astype('Float64'))
        year = year.fillna(-1)

        new_df[col] = year.astype('Int64')
        new_df["RLPS_YN"] = new_df["RLPS_YN"].astype(int)
        print(f"[done] {col} -> year만 남김")


    return new_df


# 날짜 변경 (연도만 남김)

date_cols = {
    'SONO_YM', 
    'FRST_OPRT_YM', 
    'CT_YM',
    'FRST_DIAG_YM', 
    'Birth_YM'
}

step3_df = date_to_year(df,date_cols)
print(step3_df.head(3))


# In[341]:


print(step3_df["RLPS_YN"].value_counts(dropna=False))
print("=================================")
print(step3_df["FRST_DIAG_NM"].value_counts(dropna=False))
print("=================================")
print(step3_df["FIGO_STAG"].value_counts(dropna=False))
print("=================================")
print(step3_df["HTLG_TYPE_CMNT"].value_counts(dropna=False))


# In[351]:


#-1 값과 제외 칼럼 제외 min-max scaling

from sklearn.preprocessing import MinMaxScaler

def minmax_scale_except_cols(df, exclude_cols=None, keep_minus1=True):

    new_df = df.copy()

    if exclude_cols is None:
        exclude_cols = []

    # 수치형 컬럼만 선택
    numeric_cols = new_df.select_dtypes(include=[np.number]).columns.tolist()

    # 제외 컬럼 빼기
    scale_cols = [ col for col in numeric_cols if col not in exclude_cols]

    scaler_dict = {}

    for col in scale_cols:

        new_df[col] = new_df[col].astype(float)

        scaler = MinMaxScaler()

        # -1은 결측으로 유지
        if keep_minus1:
            valid_mask = new_df[col] != -1

            # 유효값이 없을 때
            if valid_mask.sum() == 0:
                print("f[skip] {col} : scaling할 값이 없음")
                continue

            scaler.fit(new_df.loc[valid_mask, [col]])
            new_df.loc[valid_mask, col] = scaler.transform(new_df.loc[valid_mask,[col]]).flatten()
            new_df.loc[~valid_mask, col] = -1

        else :
            new_df[[col]] = scaler.fit_transfrom(new_df[[col]])

        scaler_dict[col] = scaler
        print(f"[done] {col}")


    return new_df, scale_cols, scaler_dict



# In[353]:


exclude_cols = [
    'RLPS_YN',
    'FRST_DIAG_NM',
    'FIGO_STAG',
    'HTLG_TYPE_CMNT',
    'PT_ID',
    'label',
    'fold',
    'split',
    'tumor_type'
]

scaled_df, scaled_cols, scaler_dict = minmax_scale_except_cols(
    step3_df,
    exclude_cols=exclude_cols,
    keep_minus1=True
)

print("scaled columns:", scaled_cols)
print(scaled_df.head())


# In[357]:


onehot_cols = ['FRST_DIAG_NM', 'FIGO_STAG', 'HTLG_TYPE_CMNT']

temp_df = scaled_df.copy()

for col in onehot_cols:
    if col in temp_df.columns:
        temp_df[col] = temp_df[col].astype(str)

encoded_df = pd.get_dummies(
    temp_df,
    columns=[col for col in onehot_cols if col in temp_df.columns],
    dummy_na=False
)

if 'RLPS_YN' in encoded_df.columns:
    cols = [c for c in encoded_df.columns if c!='RLPS_YN'] + ['RLPS_YN']
    encoded_df=encoded_df[cols]

print(encoded_df.head())
print("shape:", encoded_df[cols])



# In[358]:


encoded_df.to_csv('step3_scaled.csv', index=False, encoding='utf-8-sig')


# In[ ]:




