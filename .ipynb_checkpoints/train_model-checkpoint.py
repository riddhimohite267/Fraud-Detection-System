import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import pickle

#Generate data
n = 1000
amount = np.random.uniform(10, 50000, n)
hour = np.random.randint(0, 24, n)
num_transactions = np.random.randint(1, 20, n)
is_foreign = np.random.choice([0,1], size=n, p=[0.9, 0.1])

is_fraud = (
    ((amount > 20000) & (hour < 6) & (num_transactions > 10)) |
    (is_foreign == 1)
).astype(int)

df = pd.DataFrame({
    'amount': amount,
    'hour': hour,
    'num_transactions': num_transactions,
    'is_foreign': is_foreign,
    'is_fraud': is_fraud
})

X = df[['amount','hour','num_transactions','is_foreign']]
y = df['is_fraud']

model = RandomForestClassifier(class_weight='balanced')
model.fit(X, y)

#Save model
with open("fraud_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")

#with open("features.pkl", "rb") as f:
#    features = pickle.load(f)

#with open("encoders.pkl", "rb") as f:
 #   encoders = pickle.load(f)