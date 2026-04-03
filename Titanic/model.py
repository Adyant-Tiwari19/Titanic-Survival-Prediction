import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

train_data = pd.read_csv("train.csv")
test_data = pd.read_csv("test.csv")
train_data['Age'] = train_data['Age'].fillna(train_data['Age'].median())
test_data['Age'] = test_data['Age'].fillna(test_data['Age'].median())
test_data['Fare'] = test_data['Fare'].fillna(test_data['Fare'].median())

train_data['Sex'] = train_data['Sex'].map({'male' : 0 , 'female' : 1})
test_data['Sex'] = test_data['Sex'].map({'male' : 0 , 'female' : 1})

features = ['Pclass' , 'Sex' , 'Age' , 'SibSp' , 'Parch' , 'Fare']
X = train_data[features].to_numpy()
y = train_data['Survived'].to_numpy()

X_testing_data = test_data[features].to_numpy()

X_train , X_test , y_train , y_test = train_test_split(X , y , test_size=0.2 , random_state=42)

scaler = StandardScaler()
X_train_norm = scaler.fit_transform(X_train)
X_test_norm = scaler.transform(X_test)

model = LogisticRegression(max_iter= 10000)
model.fit(X_train_norm,y_train)

accuracy = model.score(X_test_norm,y_test)
print(f'{accuracy*100 :.2f}')

print('----------------------------')
print(test_data.isnull().sum())
print('----------------------------')

X_testing_data_norm = scaler.transform(X_testing_data)

predict = model.predict(X_testing_data_norm)
submission = pd.DataFrame({'PassengerId' : test_data['PassengerId'] , 'Survived' : predict})
submission.to_csv("submissions.csv" , index=False)