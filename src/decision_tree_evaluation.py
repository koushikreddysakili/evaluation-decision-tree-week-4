import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score
)
wine = load_wine()

X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("WINE DATASET INFORMATION")
print("Total samples:", X.shape[0])
print("Total features:", X.shape[1])
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("\nCLASS DISTRIBUTION")

print("Original:", np.bincount(y))
print("Training:", np.bincount(y_train))
print("Testing:", np.bincount(y_test))

# Split training data into training and development sets
X_train, X_dev, y_train, y_dev = train_test_split(
    X_train,
    y_train,
    test_size=0.25,
    random_state=42,
    stratify=y_train
)

# Compare different tree depths
depths = [1, 3, 5, None]

results = []

print("\nDECISION TREE DEPTH COMPARISON")

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    dev_predictions = model.predict(X_dev)

    train_accuracy = accuracy_score(y_train, train_predictions)
    dev_accuracy = accuracy_score(y_dev, dev_predictions)

    results.append({
        "Tree Depth": str(depth),
        "Training Accuracy": train_accuracy,
        "Development Accuracy": dev_accuracy
    })

    print("\nTree Depth:", depth)
    print("Training Accuracy:", train_accuracy)
    print("Development Accuracy:", dev_accuracy)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/depth_comparison.csv",
    index=False
)

print("\nDepth comparison saved successfully.")

# Decision Tree Grid Search

print("\nDECISION TREE GRID SEARCH")

parameters = {
    "max_depth": [1, 3, 5, None],
    "min_samples_leaf": [1, 2, 4]
}

# Use stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

tree = DecisionTreeClassifier(random_state=42)

grid_search = GridSearchCV(
    estimator=tree,
    param_grid=parameters,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation Macro F1:", grid_search.best_score_)

best_model = grid_search.best_estimator_

dev_predictions = best_model.predict(X_dev)

dev_accuracy = accuracy_score(y_dev, dev_predictions)

print("Development Accuracy:", dev_accuracy)

grid_results = pd.DataFrame(grid_search.cv_results_)

grid_results.to_csv(
    "outputs/grid_search_results.csv",
    index=False
)

print("Grid search results saved successfully.")


print("\nFINAL TEST EVALUATION")
print("---------------------")

test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)

macro_f1 = f1_score(
    y_test,
    test_predictions,
    average="macro"
)

print("Selected Model:", best_model)
print("Test Accuracy:", test_accuracy)
print("Test Macro F1:", macro_f1)

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1, 2]
)

print("\nCONFUSION MATRIX")
print(cm)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        test_predictions,
        target_names=wine.target_names
    )
)

# Identify incorrect predictions
wrong_predictions = np.where(
    y_test != test_predictions
)[0]

print("\nINCORRECT PREDICTIONS")

print("Number of errors:", len(wrong_predictions))

for index in wrong_predictions:
    print(
        "Actual:",
        wine.target_names[y_test[index]],
        "| Predicted:",
        wine.target_names[test_predictions[index]]
    )

test_results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": test_predictions
})

test_results.to_csv(
    "outputs/test_predictions.csv",
    index=False
)

cm_df = pd.DataFrame(
    cm,
    index=wine.target_names,
    columns=wine.target_names
)

cm_df.to_csv("outputs/confusion_matrix.csv")

print("\nTest results and confusion matrix saved successfully.")

print("\nREGRESSION METRICS")

actual_values = np.array([3, 5, 7, 9])
predicted_values = np.array([2, 5, 8, 10])

mae = mean_absolute_error(
    actual_values,
    predicted_values
)

mse = mean_squared_error(
    actual_values,
    predicted_values
)

rmse = np.sqrt(mse)

r2 = r2_score(
    actual_values,
    predicted_values
)

print("Actual Values:", actual_values)
print("Predicted Values:", predicted_values)

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

regression_results = pd.DataFrame({
    "Actual": actual_values,
    "Predicted": predicted_values
})

regression_results.to_csv(
    "outputs/regression_predictions.csv",
    index=False
)

print("Regression results saved successfully.")