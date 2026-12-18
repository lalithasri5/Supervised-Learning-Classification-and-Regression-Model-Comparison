from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, mean_absolute_error

X, y = load_iris(return_X_y=True)
a, b, c, d = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
for estimator in [LogisticRegression(max_iter=1000), KNeighborsClassifier(5), SVC()]:
    model = make_pipeline(StandardScaler(), estimator).fit(a, c)
    print(type(estimator).__name__, accuracy_score(d, model.predict(b)))

X, y = load_diabetes(return_X_y=True)
a, b, c, d = train_test_split(X, y, random_state=42)
for model in [LinearRegression(), make_pipeline(PolynomialFeatures(2), LinearRegression())]:
    model.fit(a, c)
    print('MAE:', mean_absolute_error(d, model.predict(b)))
