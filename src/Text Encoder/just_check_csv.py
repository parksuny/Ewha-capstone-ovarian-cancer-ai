#!/usr/bin/env python
# coding: utf-8

# In[6]:


import pandas as pd
import numpy as np

df1 = pd.read_csv("/tf/nasw/dataset001/preprocessed/stage1_clinical_dataset.csv")
df3 = pd.read_csv("/tf/nasw/dataset001/preprocessed/stage3_clinical_dataset.csv")

print(df1.columns.tolist())
print("*"*50)
print(df3.columns.tolist())


# In[8]:


print(df1["recurrence"].value_counts(dropna=False).sort_index())
print(df3["recurrence"].value_counts(dropna=False).sort_index())


# In[ ]:




