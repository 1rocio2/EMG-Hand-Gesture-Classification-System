# STEP 2: DIVIDE THE DATA

X_train_exp, X_test_exp, y_train_exp, y_test_exp = train_test_split(
    X_features,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Training trials:", len(X_train_exp))
print("Testing trials:", len(X_test_exp))
