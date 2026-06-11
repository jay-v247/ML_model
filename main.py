import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("winequality-red.csv")

# Create target
df["target"] = (df["quality"] >= 7).astype(int)

X = df.drop(["quality", "target"], axis=1)
y = df["target"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Models
models = {
    "LR": Pipeline([
        ("scaler", StandardScaler()),
        ("kbest", SelectKBest(f_classif)),
        ("clf", LogisticRegression(max_iter=5000))
    ]),

    "RF": Pipeline([
        ("scaler", StandardScaler()),
        ("kbest", SelectKBest(f_classif)),
        ("clf", RandomForestClassifier(random_state=42))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("kbest", SelectKBest(f_classif)),
        ("clf", SVC())
    ])
}

# Parameter grids
params = {
    "LR": {
        "kbest__k": [5, 8, 10],
        "clf__C": [0.1, 1, 10]
    },

    "RF": {
        "kbest__k": [5, 8, 10],
        "clf__n_estimators": [100, 200]
    },

    "SVM": {
        "kbest__k": [5, 8, 10],
        "clf__C": [0.1, 1, 10]
    }
}

best_model = None
best_score = 0

for name in models:

    grid = GridSearchCV(
        models[name],
        params[name],
        cv=5,
        scoring="accuracy"
    )

    grid.fit(X_train, y_train)

    pred = grid.predict(X_test)
    acc = accuracy_score(y_test, pred)

    print(name, "Accuracy:", acc)

    if acc > best_score:
        best_score = acc
        best_model = grid.best_estimator_

# Save best model
joblib.dump(best_model, "best_model_rf.pkl")

print("\nBest Accuracy:", best_score)