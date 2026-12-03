
# IRIS FLOWER CLASSIFICATION - MODEL COMPARISON

# 1. Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# 2. Load Iris Dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

print("Iris Dataset Loaded Successfully!")
print("Total Records:", len(X))
print("Total Flower Species:", len(iris.target_names))

# 3. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Feature Scaling and Model Initialization
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    )
}

# 5. Train and Evaluate Models
results = {}

print("\n========== MODEL ACCURACY ==========")

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results[name] = accuracy * 100

    print(f"\n{name}: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    ))

# 6. Model Comparison Table
comparison = pd.DataFrame(
    list(results.items()),
    columns=["Model", "Accuracy (%)"]
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# 7. Accuracy Comparison Graph
plt.figure(figsize=(9, 5))

plt.bar(
    comparison["Model"],
    comparison["Accuracy (%)"]
)

plt.title("Iris Flower Classification - Model Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 110)
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

# 8. Find Best Model
best_model = max(results, key=results.get)

print("\n========== BEST MODEL ==========")
print("Best Model:", best_model)
print("Best Accuracy:", round(results[best_model], 2), "%")

# 9. Project Conclusion
print("\n========== PROJECT CONCLUSION ==========")
print("Iris Flower Classification Completed Successfully!")
print("Three Machine Learning Models were compared.")
print("The best performing model is:", best_model)
print("Model accuracy comparison completed successfully!")
