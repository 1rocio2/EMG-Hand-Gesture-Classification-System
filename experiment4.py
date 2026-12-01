# STEP 4: BASELINE ACCURACY

svm_predictions = svm_model.predict(X_test_scaled)
rf_predictions = rf_model.predict(X_test_exp)

svm_baseline = accuracy_score(y_test_exp, svm_predictions)
rf_baseline = accuracy_score(y_test_exp, rf_predictions)

print("BASELINE RESULTS")
print("----------------")
print(f"SVM accuracy: {svm_baseline * 100:.2f}%")
print(f"Random Forest accuracy: {rf_baseline * 100:.2f}%")
