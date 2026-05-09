from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def train_models(X_train, y_train, X_test, y_test):


    models = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000),
            "params": {"C": [0.1, 1, 10]}
        },
        "SVM": {
            "model": SVC(probability=True),
            "params": {"C": [0.1, 1, 10], "kernel": ["linear"]}
        },
        "KNN": {
            "model": KNeighborsClassifier(),
            "params": {"n_neighbors": [3, 5, 7]}
        },
        "Decision Tree": {
            "model": DecisionTreeClassifier(),
            "params": {"max_depth": [None, 5, 10]}
        },
        "Random Forest": {
            "model": RandomForestClassifier(),
            "params": {"n_estimators": [50, 100]}
        }
    }

    results = []
    trained_models = {}

    for name, config in models.items():

        grid = GridSearchCV(
            config["model"],
            config["params"],
            cv=3,
            scoring="f1",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob)
        })

        trained_models[name] = best_model

    return results, trained_models
