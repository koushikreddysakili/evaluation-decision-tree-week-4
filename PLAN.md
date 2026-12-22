# Week 4 – Decision Tree Evaluation and Model Comparison

## 1. Objective

Evaluate Decision Tree classification models using different tree depths and compare their performance. Select a suitable model using validation results and evaluate it on unseen test data.

## 2. Input Data

### Classification
- Dataset: Built-in Wine dataset from Scikit-learn.
- Features: 13 chemical measurements.
- Target: Three wine categories (0, 1 and 2).
- Split: Stratified training and testing split.

### Regression
- Dataset: Small manually created numerical dataset.
- Input: Actual numerical values and predicted values.
- Target: Calculate regression evaluation metrics.

## 3. Expected Outputs

- Training and development accuracy.
- Comparison of Decision Tree depths 1, 3 and 5.
- Depth and leaf-size grid results.
- Selected Decision Tree configuration.
- Final confusion matrix.
- Macro F1-score.
- Per-class precision and recall.
- At least one incorrect classification.
- Regression MAE, RMSE and R2 score.
- Generated CSV result files.

## 4. Algorithms and Techniques

- Decision Tree Classifier.
- Stratified train-test split.
- Stratified K-Fold cross-validation.
- Grid Search.
- Confusion Matrix.
- Macro F1-score.
- Regression evaluation metrics.

## 5. Order of Operations

1. Prepare project folders.
2. Load the Wine dataset.
3. Split the dataset using stratified sampling.
4. Train shallow and unrestricted Decision Trees.
5. Compare tree depths 1, 3 and 5.
6. Perform depth and leaf-size experiments.
7. Select the best configuration using training data cross-validation.
8. Evaluate the selected model on held-out test data.
9. Generate confusion matrix and per-class scores.
10. Identify and explain one classification error.
11. Calculate regression metrics using a small numerical example.
12. Perform boundary testing.
13. Save actual results and document observations.

## 6. Dependencies

- Python
- NumPy
- Pandas
- Scikit-learn

## 7. Data Provenance

The Wine dataset is obtained from Scikit-learn's built-in datasets. The regression example uses manually created numerical values for educational purposes.

## 8. Expected Deliverables

- Python source code.
- Unit tests.
- README documentation.
- Test report.
- Generated CSV output files.
- GitHub repository.