# STEP 6: RUN THE NOISE EXPERIMENT

results = []

for noise in noise_levels:

    # Add noise to the test features
    noisy_test_scaled = X_test_scaled + (noise * base_noise)

    # SVM predictions
    svm_predictions = svm_model.predict(noisy_test_scaled)

    # Random Forest predictions
    noisy_test_original = svm_scaler.inverse_transform(noisy_test_scaled)
    rf_predictions = rf_model.predict(noisy_test_original)

    # Calculate accuracy
    svm_accuracy = accuracy_score(y_test_exp, svm_predictions)
    rf_accuracy = accuracy_score(y_test_exp, rf_predictions)

    results.append({
        "Noise level": noise,
        "SVM accuracy (%)": svm_accuracy * 100,
        "Random Forest accuracy (%)": rf_accuracy * 100
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))
