import keras
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r'breast_cancer.csv')
df.info()
sns.countplot(df.diagnosis.value_counts())
# data seems to be balanced.

b_len = int(df.diagnosis.value_counts()[0])
m_len = int(df.diagnosis.value_counts()[1])

print(f'benign percentage : {(b_len/len(df.diagnosis))*100}')
print(f'malign percentage : {(m_len/len(df.diagnosis))*100}')
#but the percentage says different it is imbalanced.

df.describe().T
df.drop(['id'], axis = 1, inplace = True)
df.info()
df.isnull().sum()
df.isna().sum()
#no null values
df.duplicated(keep = 'first').sum()
#no duplicated values

df.drop('Unnamed: 32', axis = 1, inplace = True)
df.info()

for i in df.select_dtypes(exclude = 'object').columns:
    print('skew :',df[i].skew())
    print('kertosis :', df[i].kurt())
    print('----------------------')

    
#max data is skewed and leptokurtic

x = df.drop('diagnosis', axis = 1)
y = df['diagnosis']

from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder().fit(y.values.reshape(-1,1))
y_new = ohe.transform(y.values.reshape(-1,1)).toarray()
y_new = pd.DataFrame(y_new, columns = ['B', 'M'])
y_new.value_counts()

count = 0
for i in x.columns:
    if x[i].any() < 0:
        count += 1
        
    print(f'{i} : {count}')

from scipy.stats import yeojohnson

x_transform = x.copy()
for col in x.columns:
    x_transform[col]= yeojohnson(x_transform[col])[0]
    

for i in x_transform.columns:
    print('skew :',x_transform[i].skew())
    print('kertosis :', x_transform[i].kurt())
    print('----------------------')
    

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_transform)
x_scaled = pd.DataFrame(x_scaled, columns = scaler.get_feature_names_out())
x_scaled.describe().T

for i in x_scaled.columns:
    print('skew :',x_scaled[i].skew())
    print('kertosis :', x_scaled[i].kurt())
    print('----------------------')
    

def outliers(col):
    Q1 = col.quantile(0.25)
    Q3 = col.quantile(0.75)
    IQR = Q3-Q1
    lower_bound = Q1 - 3.0*IQR
    upper_bound = Q3 + 3.0*IQR
    return lower_bound, upper_bound

for i in x_scaled.columns:
    lb, ub = outliers(x_scaled[i])
    print(f'{i} : {len(x_scaled[x_scaled[i] > ub]) + len(x_scaled[x_scaled[i] < lb])/len(x_scaled) * 100}')

sns.heatmap(x_scaled.corr(), annot = True, cmap = 'coolwarm', fmt = '.2f')
plt.show()

from sklearn.decomposition import PCA
pca = PCA(n_components = 0.95)
x_pca = pca.fit_transform(x_scaled)
x_pca = pd.DataFrame(x_pca, columns = [f'pc{i}' for i in range(1, x_pca.shape[1]+1)])
x_pca.shape
x_pca.info()

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x_pca, y_new, test_size = 0.2, random_state = 42)

from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping
from keras.metrics import Accuracy, Precision, Recall

model = Sequential()
model.add(Dense(30, activation = 'relu', input_shape = (x_train.shape[1],)))
model.add(Dropout(0.2))
model.add(Dense(15, activation = 'relu'))
model.add(Dropout(0.2))
model.add(Dense(2, activation = 'sigmoid'))

model.compile(optimizer = Adam(learning_rate = 0.001), loss = 'BinaryCrossentropy', metrics = ['accuracy'])
model.summary()
early_stopping = EarlyStopping(monitor = 'val_loss', patience = 5, restore_best_weights = True)

history = model.fit(x_train, y_train, validation_split = 0.2, epochs = 100, batch_size = 32, callbacks = [early_stopping])



y_pred = model.predict(x_test)
y_pred = (y_pred >= 0.5).astype(int)
y_pred

y_test = y_test.values.astype(int)

from sklearn.metrics import classification_report, confusion_matrix
report = classification_report(y_test, y_pred, target_names = ['B', 'M'], output_dict = True)
print(report)
report['B']['recall']
fig, ax = plt.subplots()
sns.heatmap(confusion_matrix(y_test.argmax(axis = 1), y_pred.argmax(axis = 1)), annot = True, fmt = 'd', cmap = 'Blues', ax = ax)
ax.set_xlabel('Predicted labels')
ax.set_ylabel('True labels')
ax.set_title('Confusion Matrix')
plt.show()



model.save('breast_cancer_model.h5')

import keras
model = keras.models.load_model('breast_cancer_model.h5')
model.evaluate(x_test, y_test)

import mlflow

mlflow.set_tracking_uri('http://localhost:5000')
mlflow.set_experiment('Breast Cancer Prediction')



with mlflow.start_run(run_name = 'keras_mlp_model'):
    
    mlflow.log_metric('accuracy', 0.98)
    mlflow.log_metric('recall-B', report['B']['recall'])
    mlflow.keras.log_model(model, 'keras_mlp')
    
run_id = '5665c5dc582c4fd8afe443a092064788'
model_uri = f'runs:/{run_id}/keras_mlp'
mlflow.register_model(model_uri, name = 'Breast_Cancer')

model_name = 'Breast_cancer'
model_version = 1
model_uri = f'models:/{model_name}/{model_version}'
loaded_model = mlflow.keras.load_model(model_uri)
loaded_model.evaluate(x_test, y_test)




