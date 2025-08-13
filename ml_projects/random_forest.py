import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.datasets import load_iris, make_regression, load_wine
import matplotlib.pyplot as plt

def random_forest_classification():
    print("Random Forest Classification Example:")
    print("=" * 40)
    
    wine = load_wine()
    X, y = wine.data, wine.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=wine.target_names))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nTop 5 Feature Importances:")
    feature_importance = list(zip(wine.feature_names, model.feature_importances_))
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    for feature, importance in feature_importance[:5]:
        print(f"{feature}: {importance:.4f}")
    
    return model

def random_forest_regression():
    print("\n\nRandom Forest Regression Example:")
    print("=" * 40)
    
    X, y = make_regression(n_samples=1000, n_features=10, n_informative=5, 
                          noise=0.1, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    print("\nTop 5 Feature Importances:")
    feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
    feature_importance = list(zip(feature_names, model.feature_importances_))
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    for feature, importance in feature_importance[:5]:
        print(f"{feature}: {importance:.4f}")
    
    return model

def hyperparameter_tuning():
    print("\n\nRandom Forest Hyperparameter Tuning:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf = RandomForestClassifier(random_state=42)
    
    grid_search = GridSearchCV(
        rf, 
        param_grid, 
        cv=5, 
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("Best parameters:")
    for param, value in grid_search.best_params_.items():
        print(f"  {param}: {value}")
    print(f"\nBest cross-validation score: {grid_search.best_score_:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    
    return best_model

def feature_importance_analysis():
    print("\n\nFeature Importance Analysis:")
    print("=" * 40)
    
    wine = load_wine()
    X, y = wine.data, wine.target
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Get feature importances
    importances = model.feature_importances_
    feature_names = wine.feature_names
    
    # Sort features by importance
    indices = np.argsort(importances)[::-1]
    
    print("Feature ranking:")
    for i in range(min(10, len(indices))):  # Top 10 features
        print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
    
    return model, importances, feature_names, indices

def out_of_bag_score():
    print("\n\nOut-of-Bag Score Analysis:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # Enable out-of-bag scoring
    model = RandomForestClassifier(
        n_estimators=100,
        oob_score=True,
        random_state=42
    )
    
    model.fit(X, y)
    
    print(f"Out-of-bag score: {model.oob_score_:.4f}")
    
    # Compare with cross-validation
    from sklearn.model_selection import cross_val_score
    cv_scores = cross_val_score(model, X, y, cv=5)
    print(f"Cross-validation score (mean): {cv_scores.mean():.4f}")
    print(f"Cross-validation score (std): {cv_scores.std():.4f}")
    
    return model

def partial_dependence_analysis():
    print("\n\nPartial Dependence Analysis:")
    print("=" * 40)
    
    from sklearn.inspection import partial_dependence
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Calculate partial dependence for first two features
    features_to_plot = [0, 1]  # sepal length and sepal width
    
    for feature_idx in features_to_plot:
        pd_result = partial_dependence(model, X, features=[feature_idx])
        print(f"\nPartial dependence calculated for feature: {iris.feature_names[feature_idx]}")
        print(f"PD values shape: {pd_result['average'].shape}")

def plot_feature_importance(importances, feature_names, indices, top_n=10):
    plt.figure(figsize=(10, 6))
    top_indices = indices[:top_n]
    plt.bar(range(top_n), importances[top_indices])
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.title(f'Top {top_n} Feature Importances')
    plt.xticks(range(top_n), [feature_names[i] for i in top_indices], rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

def learning_curve_analysis():
    print("\n\nLearning Curve Analysis:")
    print("=" * 40)
    
    from sklearn.model_selection import learning_curve
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=5, n_jobs=-1, 
        train_sizes=np.linspace(0.1, 1.0, 10)
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    print("Training set sizes and corresponding scores:")
    for size, train_score, val_score in zip(train_sizes, train_mean, val_mean):
        print(f"Size: {size:.0f}, Train Score: {train_score:.4f}, Val Score: {val_score:.4f}")

if __name__ == "__main__":
    classification_model = random_forest_classification()
    regression_model = random_forest_regression()
    tuned_model = hyperparameter_tuning()
    importance_model, importances, feature_names, indices = feature_importance_analysis()
    oob_model = out_of_bag_score()
    partial_dependence_analysis()
    learning_curve_analysis()
    
    # Uncomment to visualize feature importance
    # plot_feature_importance(importances, feature_names, indices)