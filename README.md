# Week 4 – Evaluation and Decision Tree

## 1. Project Overview

This project focuses on evaluating a Decision Tree classification model using the Wine dataset from Scikit-learn.

Different tree depths are compared to understand model performance. Grid Search with Stratified Cross-Validation is used to select suitable hyperparameters.

The project also demonstrates basic regression evaluation using a small numerical example.

## 2. Objectives

- Load and explore the Wine dataset.
- Perform stratified training, development, and testing splits.
- Compare Decision Tree models with different depths.
- Perform hyperparameter tuning using GridSearchCV.
- Evaluate the selected model using a held-out test dataset.
- Generate a confusion matrix and classification report.
- Calculate regression evaluation metrics.
- Perform basic and boundary testing.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Python unittest

## 4. Dataset Information

### Classification Dataset

Dataset: Wine Dataset

Source: Built-in Scikit-learn dataset (`load_wine()`).

- Total samples: 178
- Features: 13
- Classes: 3

The dataset was divided using stratified sampling.

| Dataset | Samples |
|---|---:|
| Training | 106 |
| Development | 36 |
| Testing | 36 |
| Total | 178 |

The initial split allocated 80% for training and 20% for testing. The initial training portion was then divided into training and development sets.

The test dataset was kept separate from model tuning.

### Regression Example

A small numerical example was created manually.

Actual values:

`[3, 5, 7, 9]`

Predicted values:

`[2, 5, 8, 10]`

## 5. Decision Tree Depth Comparison

Four Decision Tree configurations were compared.

| Tree Depth | Training Accuracy | Development Accuracy |
|---|---:|---:|
| 1 | 0.6604 | 0.6667 |
| 3 | 1.0000 | 0.9167 |
| 5 | 1.0000 | 0.9167 |
| None | 1.0000 | 0.9167 |

### Observation

- Depth 1 produced lower training and development accuracy, indicating underfitting.
- Deeper trees achieved perfect training accuracy.
- Their development accuracy was higher than the shallow tree.
- Perfect training accuracy does not necessarily mean better performance on unseen data.

## 6. Hyperparameter Tuning

GridSearchCV was used to identify a suitable Decision Tree configuration.

Parameters tested:

- `max_depth`: 1, 3, 5, None
- `min_samples_leaf`: 1, 2, 4

Cross-validation: 5-fold StratifiedKFold.

### Best Configuration

- Maximum depth: 5
- Minimum samples per leaf: 1
- Best cross-validation Macro F1: 0.86096
- Development accuracy: 0.91667

## 7. Final Test Evaluation

The selected model was evaluated using the held-out test dataset.

| Metric | Result |
|---|---:|
| Test Accuracy | 0.88889 |
| Test Macro F1 | 0.89484 |

### Confusion Matrix

| Actual / Predicted | Class 0 | Class 1 | Class 2 |
|---|---:|---:|---:|
| Class 0 | 11 | 1 | 0 |
| Class 1 | 2 | 12 | 0 |
| Class 2 | 0 | 1 | 9 |

### Per-Class Results

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Class 0 | 0.85 | 0.92 | 0.88 |
| Class 1 | 0.86 | 0.86 | 0.86 |
| Class 2 | 1.00 | 0.90 | 0.95 |

### Error Analysis

The model made four incorrect predictions.

For example, one sample belonging to Class 1 was predicted as Class 0.

This indicates that the model may have found similar feature patterns between these two classes. Further feature-level analysis would be needed to understand the exact reason for this error.

## 8. Regression Evaluation

Regression metrics were calculated using the manually created numerical example.

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.75 |
| Root Mean Squared Error (RMSE) | 0.8660 |
| R² Score | 0.85 |

### Observation

- MAE measures the average absolute prediction error.
- RMSE gives more weight to larger errors.
- R² measures how well the predictions represent the variation in actual values.

The example demonstrates how regression metrics are calculated.

## 9. Unit Testing

The Python unittest framework was used.

Command:

```powershell
py -m unittest discover -s tests -v
```

Test results:

- Total test cases: 4
- Passed: 4
- Failed: 0

The tests checked:

1. Prediction output shape.
2. Valid predicted classes.
3. Empty input handling.
4. Single-sample prediction.

All four tests passed successfully.

See `TEST_REPORT.md` for the detailed test report.

## 10. Project Structure

```text
Evaluation and Decision Tree Week 4/
│
├── src/
│   └── decision_tree_evaluation.py
│
├── outputs/
│   ├── dataset_split_summary.txt
│   ├── depth_comparison.csv
│   ├── grid_search_results.csv
│   ├── test_predictions.csv
│   ├── confusion_matrix.csv
│   └── regression_predictions.csv
│
├── tests/
│   └── test_decision_tree.py
│
├── PLAN.md
├── TEST_REPORT.md
└── README.md
```

## 11. How to Run the Project

### Step 1: Install Dependencies

```powershell
py -m pip install numpy pandas scikit-learn
```

### Step 2: Run the Main Python Program

```powershell
py src/decision_tree_evaluation.py
```

### Step 3: Run Unit Tests

```powershell
py -m unittest discover -s tests -v
```

## 12. Limitations

- The Wine dataset contains only 178 samples.
- Decision Trees can be sensitive to training data and hyperparameter choices.
- The regression example uses only four manually created observations.
- The results may differ with different dataset splits or random seeds.
- The regression example is intended for metric demonstration, not real-world prediction.

## 13. Conclusion

This project demonstrates the evaluation and tuning of a Decision Tree classification model.

Different tree depths were compared, and GridSearchCV selected a suitable configuration. The final model achieved 88.89% test accuracy and a Macro F1 score of approximately 0.89484.

The project also demonstrates regression metrics and basic unit testing.

All four unit tests passed successfully.