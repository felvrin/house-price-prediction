import pandas as pd
file_path = r'C:\Users\mary\Desktop\melb_data.csv'
data = pd.read_csv(file_path)
# print(data.describe(include='all'))
data = data.dropna(axis=0)
y = data.Price

features = ['Rooms', 'Bathroom', 'Landsize', 'Lattitude', 'Longtitude']
X = data[features]
print(X.describe())

from sklearn.tree import DecisionTreeRegressor
model = DecisionTreeRegressor(random_state=1)
model.fit(X,y)
print(X.head())
print(model.predict(X.head()))