import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pickle

data = {
'gender':[1,1,0,1,1,0,1,0,1,1,0,1],
'married':[1,1,1,0,1,0,1,1,0,1,1,0],
'dependents':[0,1,2,0,1,0,2,1,0,3,2,0],
'education':[1,1,1,1,0,1,1,0,1,1,1,0],
'self_employed':[0,0,1,0,0,1,0,0,1,0,0,1],

'income':[25000,40000,60000,80000,30000,50000,70000,90000,20000,100000,65000,45000],

'co_income':[0,10000,15000,0,12000,0,8000,5000,0,0,7000,9000],

'loan_amount':[200000,150000,100000,250000,300000,180000,220000,120000,350000,90000,200000,270000],

'loan_term':[360,360,360,360,360,360,360,360,360,360,180,360],

'credit':[1,1,1,1,0,1,1,0,1,1,1,0],

'approved':[1,1,1,1,0,1,1,0,0,1,1,0]
}

df = pd.DataFrame(data)

X = df.drop("approved", axis=1)
y = df["approved"]

model = Pipeline([
('scaler', StandardScaler()),
('logistic', LogisticRegression(class_weight="balanced", max_iter=5000))
])

model.fit(X,y)

pickle.dump(model, open("model.pkl","wb"))

print("Model retrained successfully with scaling")