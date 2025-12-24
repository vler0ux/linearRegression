import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler  

dataset_url = "https://raw.githubusercontent.com/OpenClassrooms-Student-Center/8063076-Initiez-vous-au-Machine-Learning/master/data/advertising.csv"

df = pd.read_csv(dataset_url)
print(df.head())

# fig, ax = plt.subplots(1,3, figsize = (15,5))

# plt.subplot(1,3,1)
# sns.regplot(x = df[['tv']],y  =  df.ventes)
# plt.ylabel('ventes')
# plt.xlabel('TV')
# plt.title('ventes = a * tv  + b')
# plt.grid()
# sns.despine()

# plt.subplot(1,3,2)
# sns.regplot(x = df[['radio']],y  =  df.ventes)
# plt.ylabel('ventes')
# plt.xlabel('radio')
# plt.title('ventes = a * radio + b')
# plt.grid()
# sns.despine()

# plt.subplot(1,3,3)
# res = sns.regplot(x = df[['journaux']],y  =  df.ventes)
# plt.ylabel('ventes')
# plt.xlabel('journaux')
# plt.title('ventes = a * journaux + b')
# plt.grid()
# sns.despine()

# plt.tight_layout()
# plt.show()


print(f"Le graphe montre que : tv est plus prédictive des ventes que radio  radio est plus prédictive que journaux. L'observation est confirmée par les coefficients de corrélation :{df.corr()}")

# la régréssion linéaire multiple
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split    
X = df[['tv','radio','journaux']]
y = df.ventes

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test) 

print(f"Les coefficients de la régréssion linéaire multiple sont : TV : {model.coef_[0]}, radio : {model.coef_[1]}, journaux : {model.coef_[2]}")


print(f"RMSE: {mean_squared_error(y_test, y_pred)}")
print(f"RMSE: {mean_absolute_percentage_error(y_test, y_pred)}")




# Creer la variable quadratique tv^2
df['tv2'] = df.tv**2

variables = ['tv','radio','journaux','tv2']



# Instancier le Scaler
scaler = MinMaxScaler()

# et l'appliquer 
data_array = scaler.fit_transform(df[variables])

# transformer le array en dataframe (c'est plus friendly)
df_scaled = pd.DataFrame(data_array,  columns = variables)

# verifier que les min et max des variables sont tous 0 et 1
print(df_scaled.describe().loc[['min','max']])



# scindons les donnees en test et train
X = df_scaled[variables]
y = df.ventes

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)



# entrainons le modele
reg = LinearRegression()
reg.fit(X_train, y_train)

# Prediction sur le test set
y_pred_test = reg.predict(X_test)

# Scores
print(f"-- Regression ventes ~ radio + journaux + tv + tv^2")
print(f"\tRMSE: {mean_squared_error(y_test, y_pred_test)}")
print(f"\tMAPE: {mean_absolute_percentage_error(y_test, y_pred_test)}")
