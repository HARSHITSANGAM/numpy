# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %%
df=pd.read_csv("data.csv")
df.head(5)

# %%
df.describe().T

# %%
df.info()

# %%
df['Unnamed: 32']

# %%
pd.Series([np.nan, np.nan]).dtype
#shows the data type of nan(not a number) or null values

# %%
df=df.drop(columns=['id','Unnamed: 32'])
#it will drop the columns virtually not in original dataset 
# to drop the columns in original , we just need to store it into df=df.drop(columns=['id','Unnamed: 32'])#

# %%
df['diagnosis'].value_counts()

# %%
df.head()

# %% [markdown]
# # maping of dataset 

# %%
df['diagnosis']=df['diagnosis'].map({"M":1,"B":0})
df["diagnosis"].value_counts()

# %%
malignant=df[
    (df['diagnosis']=='M')& 
    (df['radius_mean']<=10.0)
    ]
print(malignant)

# %%
df.isnull().sum()

# %%
df.describe().T

# %% [markdown]
# # abnormalities or extreme values in 
# 1.area_se 75 percentile 45.9 then max=542.2
# 2.perimeter.se 75 percentile 3.35 to max=21.98
# 3.area_worst

# %%
for col in df.columns:
    plt.figure(figsize=(6, 8))   # Correct way
    sns.boxplot(x=df[col])       # Correct spelling
    plt.title(col)
    plt.show()

# %%
plt.figure(figsize=(6, 4))   # Correct way
sns.boxplot(x='diagnosis',y ='concavity_worst',data=df)       # Correct spelling

plt.show()

# %%

df.skew().sort_values(ascending=False)


# %%
for col in df.columns:
    plt.figure(figsize=(6,4))
    sns.histplot(data=df, x=col,hue='diagnosis', element="step")
    plt.title(col)
    plt.show()

# %%
plt.figure(figsize=(6,4))
sns.histplot(df['area_se'],kde=True)
plt.title("area_se-original")
plt.show()

# %% [markdown]
# # create list of skewed columns

# %%
df.skew()

# %%
df.skew()[df.skew()>2]

# %%
skewed_col=df.skew()[df.skew()>2].index
skewed_col

# %% [markdown]
# # feature engineering means skewiing(squezing) the data or losing its outliers and extra values and focus on concentrated values to train the model

# %%
df[skewed_col].apply(lambda x:np.log1p)

# %%
df[skewed_col]=df[skewed_col].apply(lambda x:np.log1p(x))

# %%
df[skewed_col].skew()

# %% [markdown]
# # cancavity_se should be less than 3.00 becuase of that we used log1p to exclude the outliers

# %%
plt.figure(figsize=(6,3))
sns.histplot(df['concavity_se'],kde=True)
plt.title("concavity_se after log")
plt.show()

# %%
plt.figure(figsize=(6,3))
sns.histplot(df['area_se'],kde=True)
plt.title("area_se after log")
plt.show()

# %%
plt.figure(figsize=(6,3))
sns.histplot(x=df['diagnosis'],y=df['concavity_se'],data=df)

plt.show()

# %%
plt.figure(figsize=(6,3))
sns.boxplot(x="diagnosis",y="concavity_se",data=df)

plt.show()

# %% [markdown]
# # drop the diagnosis from main dataset and keep it in y axis so that we can perform the selection sklearn on datset by separating the dataset

# %%
X=df.drop("diagnosis",axis=1)
y=df["diagnosis"]

# %%
X.head()

# %%
y

# %% [markdown]
# # model delection is used to separating(split) data for prediction and performing things

# %%
from sklearn.model_selection import train_test_split

# %%
X_train,X_test,y_train,y_test=train_test_split(X, y, test_size=0.33, random_state=42)

# %%
X_train.shape

# %%
y_train.shape

# %%
y_test.shape

# %%
X_test.shape

# %%
print(X_train.shape,y_train.shape)

# %% [markdown]
# ## standard scaling 

# %%
from sklearn.preprocessing import StandardScaler

# %%
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)#transforming and actual mean and variance calculation
X_test_scaled=scaler.transform(X_test)#it is also transforming but doesn't know how X_train's mean and was calculated 

X_train_scaled.shape,X_test_scaled.shape

# %% [markdown]
# # '.fit()'--> calculates mean and standard deviation from training only
# # transform()--> applies learned parameters

# %% [markdown]
# ### Test data never influences training statistics

# %% [markdown]
# ## Low Variance Threshold

# %%
from sklearn.feature_selection import VarianceThreshold

# %%
selector=VarianceThreshold(0.01)
X_train_var=selector.fit_transform(X_train_scaled)
X_test_var=selector.transform(X_test_scaled)
X_train_var.shape

# %%
selector=VarianceThreshold(1.0)
X_train_var=selector.fit_transform(X_train_scaled)
X_test_var=selector.transform(X_test_scaled)
X_train_var.shape

# %% [markdown]
# ## Correlation baed feature removal

# %% [markdown]
# ## This dataset is famous for multicollineaarity

# %%
corr_matrix=pd.DataFrame(X_train_scaled,columns=X.columns).corr().abs()
print(corr_matrix)

# %%
upper= corr_matrix.where(np.triu(np.ones(corr_matrix.shape),k=1).astype(bool))
to_drop=[col for col in upper.columns if any(upper[col]>0.9)]
to_drop

# %%
X_train_corr=pd.DataFrame(X_train_scaled,columns=X.columns).drop(columns=to_drop)
X_test_corr=pd.DataFrame(X_test_scaled,columns=X.columns).drop(columns=to_drop)




# %% [markdown]
# # TREE Based Feature importance

# %%


