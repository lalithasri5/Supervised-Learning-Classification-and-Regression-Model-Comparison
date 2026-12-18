import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1], [2], [3], [4]], dtype=float)
y = np.array([7, 9, 11, 13], dtype=float)
model = LinearRegression().fit(X, y)
new_rows = np.array([[5], [6]], dtype=float)
print('Input shape:', new_rows.shape)
print('Predictions:', model.predict(new_rows))
print('Coefficient:', model.coef_)
print('Intercept:', model.intercept_)
