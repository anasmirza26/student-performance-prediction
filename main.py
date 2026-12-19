# Major Project
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

df=pd.read_csv('student_data.csv')
print("Refer This: \n")
print(df[['health','studytime','paid','nursery','G1','G2']].head(5))

le1=LabelEncoder()
le2=LabelEncoder()
df['paid']=le1.fit_transform(df['paid'])
df['nursery']=le2.fit_transform(df['nursery'])

X=df[['health','studytime','paid','nursery','G1','G2']]
y=df['G3']

scaler=StandardScaler()
X=scaler.fit_transform(X)

a = [
    float(input("Health(1-5): ")),
    float(input("Studytime(1-4): ")),
    le1.transform([input("Paid (yes/no): ")])[0],
    le2.transform([input("Nursery (yes/no): ")])[0],
    float(input("G1(1-20): ")),
    float(input("G2(1-20): "))
]

# Prediction
a = scaler.transform([a])
model=LinearRegression()
model.fit(X,y)

b=model.predict(a)
if b[0]<0:
    b=0
    print(f"The pridicted G3 can be expected as:{b}")
elif b[0]>=20:
    b=20
    print(f"The pridicted G3 can be expected as:{b}")
else:
    print(f"The pridicted G3 can be expected as:{b[0]}")
y_pred=model.predict(X)

mae=mean_absolute_error(y,y_pred)
mse=mean_squared_error(y,y_pred)
rmse=np.sqrt(mse)
r2=r2_score(y,y_pred)
print('mae: ',round(mae,2))
print('mse: ',round(mse,2))
print('rmse: ',round(rmse,2))
print(f"The r score is: {r2}")

# histogram
plt.figure(figsize=(10,6))
plt.hist(df['G3'],bins=10,color='yellow',edgecolor='red')
plt.title('Distribution of Final Score and Number of Students')
plt.xlabel('G3')
plt.ylabel('Number of Students')
plt.grid(True)

# Scatterplot

# Actual vs Predicted Scatterplot

plt.figure(figsize=(10, 6))

plt.scatter(y, y_pred, color='blue', label='Predicted vs Actual')

plt.plot([0, 20], [0, 20], color='red', label='Perfect Prediction Line')

plt.title("Actual Scores vs Predicted Scores")
plt.xlabel("Actual G3 Scores")
plt.ylabel("Predicted G3 Scores")

plt.legend()
plt.grid(True)
plt.show()
