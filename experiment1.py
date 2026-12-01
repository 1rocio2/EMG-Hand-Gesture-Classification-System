# MY OWN EXPERIMENT: TESTING THE EFFECT OF NOISE

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Preparing my experiment...")
print("Feature data:", X_features.shape)
print("Gesture labels:", len(y))
