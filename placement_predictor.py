import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score
from mlxtend.plotting import plot_decision_regions
import pickle
import seaborn as sns

df = pd.read_csv(r'C:\Users\Rohan\OneDrive\Desktop\Machine Learning\college_student_placement_dataset.csv')
df.info()
df.shape
df = df.iloc[:,[1,3,9]]
df.head()
placement_numeric = df['Placement'].map({'No':0,'Yes':1})
sns.scatterplot(data=df, x='CGPA', y='IQ', hue='Placement')
X = df.iloc[:,[0,1]]
Y = placement_numeric
Y.shape
X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)
scaler = StandardScaler() 
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = LogisticRegression()
model.fit(X_train,Y_train)
Y_pred = model.predict(X_test)
accuracy = accuracy_score(Y_test,Y_pred)
print("Accuracy:",accuracy)
y_numeric = Y.values
X_scale_for_plot = scaler.fit_transform(X)
class IntegerPredictingModel(object):
  def __init__(self, original_model):
    self.original_model = original_model
    self.classes_ = np.array([0,1])

  def predict(self,X):
    return self.original_model.predict(X)

  def predict_proba(self, X):
    return self.original_model.predict_proba(X)

wrapped_model = IntegerPredictingModel(model)
plot_decision_regions(X=X_scale_for_plot,y=y_numeric,clf=wrapped_model)
plt.xlabel('CGPA')
plt.ylabel('IQ')
plt.show()
pickle.dump(model, open('modrl.pkl', 'wb'))
