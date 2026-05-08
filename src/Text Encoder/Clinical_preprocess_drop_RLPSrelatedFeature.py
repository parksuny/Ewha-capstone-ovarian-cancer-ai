#!/usr/bin/env python
# coding: utf-8

# In[5]:


#!/usr/bin/env python
# coding: utf-8

# In[86]:


import os
import json
import re
from pathlib import Path


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------
# -- 0) 초기 설정
# ------------------------

BASE_DIR = Path("/tf/nasw/dataset001/Other/메타데이터")

# 결측으로 처리할 토큰
MISSING_TOKENS = {"NC", "NP", "NA", "N/A", "na", "n/a", "x", "X", "?",""}

# 데이터 개수 확인
emr_dir_cancer = BASE_DIR/"암"/"EMR"
emr_dir_benign = BASE_DIR/"양성종양"/"EMR"
json_files_cancer = list(emr_dir_cancer.rglob("*.json"))
json_files_benign = list(emr_dir_benign.rglob("*.json"))

print("-- 데이터 개수 확인 --")
print("================================")
print("암 json 파일 개수:", len(json_files_cancer))
print("양성종양 json 파일 개수:", len(json_files_benign))
print("================================")

#샘플 데이터 확인
cancer_files = sorted(emr_dir_cancer.rglob("*.json"))
sample_file = cancer_files[0]
print("샘플 파일:", sample_file)

with open(sample_file, "r", encoding="utf-8") as f:
    sample_json=json.load(f)

print("\n[샘플 json 전체]")
print(sample_json)

print("\n[키 목록]")
for k in sample_json.keys():
    print(k)


# In[87]:


# 전처리 전 결측치 비율
"""
i_data = pd.DataFrame(rows)

missing_pct_i = (i_data.isna().mean() * 100).sort_values(ascending=False)
missing_table_i = missing_pct_i.round(2).to_frame("missing_%")

print("[컬럼별 결측률]")
print(missing_table_i)

# 재발 여부 비율 확인용 코드
#i_data = pd.DataFrame(rows)

print("\n==============================")
print(i_data["RLPS_YN"].value_counts())
"""

# In[88]:


# ========================
# 1) 데이터 라벨링 및 전처리
# ========================

LABEL_MAP = {
    "암" : 1,
    "양성종양": 0
}

TARGET_FIELDS = {
    "PT_ID",
    "Birth_YM",
    "POSTOP_PATH",
    "HTLG_TYPE_CMNT",
    "FND",
    "SONO_YM",
    "CT_YM",
    "FRST_DIAG_YM",
    "FRST_DIAG_NM",
    "DIAG_ATT_AGE",
    "PT_height",
    "PT_weight",
    "PT_GVD",
    "PT_Para",
    "CA_125",
    "FRST_OPRT_YM",
    "FIGO_STAG",
    "LAST_DT",
    "LAST_FLUP_STUS_CD",
    "FLUP_DRTN",
    "DEAD_YN",
    "RLPS_YN",
    "RLPS_DIAG_YM",
    "RECU_DRTN"
}

# 숫자 필드
NUMERIC_FIELDS = {
    "POSTOP_PATH",
    "DIAG_ATT_AGE",
    "PT_height",
    "PT_weight",
    "PT_GVD",
    "PT_Pata",
    "CA_125",
    "FLUP_DRIN",
    "RECU_DRIN"
}

def normalize_missing(v):
    if pd.isna(v):
        return np.nan
    if isinstance(v,str):
        s=v.strip()
        if s in MISSING_TOKENS:
            return np.nan
        return s
    return v

rows=[]

# == 현재 데이터 폴더가 나눠져있어 암과 양성종양의 구분이 json 파일 내 X
# 추가로 label을 제작 : 암 -> 1, 양성 종양 -> 0

# --------------------------------
# 암 -> Label -> 1
# --------------------------------
for json_file in json_files_cancer:
    with open(json_file,"r",encoding="utf-8") as f:
        js = json.load(f)

    row = {}

    for field in TARGET_FIELDS:
        row[field] = normalize_missing(js.get(field, np.nan))

    row["label"] = 1
    row["class_name"] = "암"

    rows.append(row)

# --------------------------------
# 양성종양-> Label -> 0
# --------------------------------
for json_file in json_files_benign:
    with open(json_file,"r",encoding="utf-8") as f:
        js = json.load(f)

    row = {}

    for field in TARGET_FIELDS:
        row[field] = normalize_missing(js.get(field, np.nan))

    row["label"] = 0
    row["class_name"] = "양성종양"

    rows.append(row)

# -----------------
# Dataframe 생성
# -----------------
data = pd.DataFrame(rows)




# In[89]:


print(data.shape)

print("\nlabel 분포")
print(data["label"].value_counts())

print("\nclass_name 분포")
print(data["class_name"].value_counts())

print("\n샘플")
print(data.head())

# 데이터 누락 확인
print(len(rows),"=",len(json_files_cancer) + len(json_files_benign))


# In[90]:


# 컬럼별 결측치 확인
missing_pct = (data.isna().mean() * 100).sort_values(ascending=False)
missing_table = missing_pct.round(2).to_frame("missing_%")

print("[컬럼별 결측률]")
print(missing_table)


# In[91]:


# 결측치 처리
threshold = 90 # 질병 연월, 기간에 대한 변수 제거
drop_cols = missing_pct[missing_pct > threshold].index.tolist()
print("제거할 컬럼:", drop_cols)

data=data.drop(columns=drop_cols)

# 수치형 결측 -> 중앙값 처리
for col in NUMERIC_FIELDS:
    if col in data.columns:
        data[col]=data[col].fillna(data[col].median())

# 범주형 데이터 -> Unknown
categorical_cols = data.select_dtypes(include=["object"]).columns.tolist()

for col in categorical_cols:
    data[col] = data[col].fillna("Unknown")

print(data.isna().sum().sort_values(ascending=False).head(20))



# In[80]:


data.to_csv("emr_after_missing_handling.csv", index=False, encoding="utf-8-sig")
missing_table.to_csv("missing_table.csv",encoding="utf-8-sig")

# 현재 emr_after_missing_handling.csv는 결측치 처리 + 90%이상 결측 칼럼 제거 + class 분류된 csv
# 누수 데이터는 들어있다.


# In[92]:


# 데이터 분할 기준 확인
split_metadata_path = "/tf/nasw/dataset001/preprocessed/split_metadata/split_metadata.csv"

split_df = pd.read_csv(split_metadata_path)

print(split_df.head())
print("columns:",split_df.columns.tolist())
print("shape:",split_df.shape)

print("fold unique:")
print(split_df["fold"].unique())

print("split unique:")
print(split_df["split"].unique())

print("value counts by fold:")
print(split_df["fold"].value_counts().sort_index())

print("value counts by split:")
print(split_df["split"].value_counts().sort_index())


# In[93]:


# data 5 fold로 split
# data에 90%이상 결측치 칼럼은 제외된 상태

data["PT_ID"]=data["PT_ID"].astype(str)
split_df["patient_id"]=split_df["patient_id"].astype(str)

print("총 행 수:",len(split_df))
print("고유 patient 수:", split_df["patient_id"].nunique())

print("fold/split 분포")
print(split_df.groupby(["fold", "split"])["patient_id"].count().unstack(fill_value=0))

def get_fold_data(data, split_df, fold_num):

    fold_df = split_df[split_df["fold"] == fold_num].copy()

    train_ids = fold_df.loc[fold_df["split"] == "train", "patient_id"].tolist()
    val_ids = fold_df.loc[fold_df["split"] == "val", "patient_id"].tolist()

    train_data = data[data["PT_ID"].isin(train_ids)].copy()
    val_data = data[data["PT_ID"].isin(val_ids)].copy()


    return train_data, val_data


for fold_num in sorted(split_df["fold"].unique()):
    train_df, val_df = get_fold_data(data,split_df, fold_num)

    print(
            f"\nFold {fold_num}"
            f"\n train shape: {train_df.shape}, patients: {train_df['PT_ID'].nunique()}"
            f"\n val shape: {val_df.shape}, patients: {val_df['PT_ID'].nunique()}"
    )

matched_ids = set(data["PT_ID"]) & set(split_df["patient_id"])
print("매칭된 patient 수:", len(matched_ids))

unmatched_ids = set(data["PT_ID"]) - set(split_df["patient_id"])
print("매칭이 누락된 patient 수:", len(unmatched_ids))



# In[94]:


# leakage 칼럼 제거
leakage_cols = [
    "RLPS_DIAG_YM", #첫번째 재발 진단 년월, 이미 결측치 때문에 제거됨
    "RECU_DRTN", #재발까지의 기간, 이미 결측치 때문에 제거됨
    "DEAD_YN", #사망 여부
    "FLUP_DRTN", #치료 평가기간
    "LAST_DT", #마지막 병원 방문 상태
    "LAST_FLUP_STUS_CD" #환자의 마지막 병원 방문 시 상태
]


# In[128]:


# fold와 split이 포함된 형태로 저장

split_df["patient_id"] = split_df["patient_id"].astype(str)
data["PT_ID"] = data["PT_ID"].astype(str)

merged_df = data.merge(
    split_df,
    left_on="PT_ID",
    right_on="patient_id",
    how="inner"
)

print(merged_df["RLPS_YN"].value_counts())

# split.csv에도 기존 data와 중복된 칼럼 존재
# 없애고 다시 저장
merged_df = merged_df.drop(columns=["patient_id", "label_y", "class_name_y"])

merged_df = merged_df.rename(columns={ "label_x":"label", "class_name_x":"class_name"})

model_base_df = merged_df.drop(
    columns=leakage_cols,
    errors="ignore"
).copy()

print(model_base_df.shape)
print(model_base_df.columns.tolist())

print(merged_df["FND"].value_counts())
print(merged_df["tumor_type"].value_counts())

model_base_df["PT_ID"] = model_base_df["PT_ID"].astype(str)
model_base_df["fold"] = model_base_df["fold"].astype(int)

drop_cols = [
    'class_name', 
    'missing_count', 
    #'recurrence', 
    'n_slices',
    'FND']

model_base_df = model_base_df.drop(columns=[c for c in drop_cols if c in model_base_df.columns])

model_base_df["RLPS_YN"] = model_base_df["RLPS_YN"].map({"Y":1, "N":0})

print(merged_df["FND"].value_counts())
print(model_base_df.columns.tolist())


# In[129]:


save_dir = Path("/tf/nasw/dataset001/preprocessed")
save_dir.mkdir(parents=True, exist_ok=True)

save_path = save_dir/"Tabular_final_master_dataset.csv"

model_base_df.to_csv(
    save_path,
    index=False,
    encoding="utf-8-sig"
)

print("저장 완료:", save_dir)


# In[56]:

"""
print(merged_df[["label_x", "label_y"]].head())


# In[57]:


print("data_columns:")
print(data.columns.tolist())

print("split_df columns:")
print(split_df.columns.tolist())

# split.csv에도 label이 있어서 현재 중복 상태
# label_y를 없애고 다시 저장


# In[ ]:
"""





# In[4]:


print("\nlabel 분포")
print(model_base_df["recurrence"].value_counts())
print(model_base_df["RLPS_YN"].value_counts())


# In[ ]:




