# STEP 3: TRAIN THE MODELS

svm_scaler = StandardScaler()

X_train_scaled = svm_scaler.fit_transform(X_train_exp)
X_test_scaled = svm_scaler.transform(X_test_exp)

svm_model = SVC(kernel="rbf", C=2.0, gamma="scale")
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

svm_model.fit(X_train_scaled, y_train_exp)
rf_model.fit(X_train_exp, y_train_exp)

print("Both models have been trained!")
