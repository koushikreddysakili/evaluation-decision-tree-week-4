# Test Report – Week 4: Evaluation and Decision Tree

## 1. Testing Summary

- Testing Framework: Python unittest
- Total Test Cases: 4
- Passed: 4
- Failed: 0
- Overall Result: SUCCESS

## 2. Test Cases

| Test ID | Test Case | Input | Expected Behavior | Actual Behavior | Result |
|---|---|---|---|---|---|
| TC01 | Prediction Shape | First 10 Wine samples | Return 10 predictions | Returned 10 predictions | PASS |
| TC02 | Valid Classes | First 10 Wine samples | Predictions must belong to classes 0, 1, or 2 | All predictions were valid | PASS |
| TC03 | Empty Input | Empty array with 13 features | Raise ValueError | ValueError was raised | PASS |
| TC04 | Single Prediction | First Wine sample | Return exactly one prediction | Returned one prediction | PASS |

## 3. Test Execution

Command:

```powershell
py -m unittest discover -s tests -v
```

Output:

```text
Ran 4 tests in 0.012s

OK
```

## 4. Conclusion

All four test cases passed successfully. The tests verified prediction output size, valid class labels, empty input handling, and single-sample prediction.

The decision tree implementation passed all the defined basic and boundary tests.
