import pandas as pd
df = pd.read_csv("heart.csv")
df = df.drop(columns=["slope"])
df = df.drop(columns=["ca"])
X = df.drop(columns=["target"])
y = df["target"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X_train_scaled = sc.fit_transform(X_train)
X_test_scaled = sc.transform(X_test)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
import joblib
joblib.dump(model,'model.pickel')
joblib.dump(sc,'scaler.pickel')