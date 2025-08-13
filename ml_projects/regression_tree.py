import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.datasets import make_regression
import matplotlib.pyplot as plt

def create_regression_data():
    X, y = make_regression(n_samples=1000, n_features=1, noise=20, random_state=42)
    return X, y

def regression_tree_example():
    X, y = create_regression_data()
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = DecisionTreeRegressor(random_state=42, max_depth=5)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    return model, X_test, y_test, y_pred

def plot_results(X_test, y_test, y_pred):
    plt.figure(figsize=(10, 6))
    plt.scatter(X_test, y_test, alpha=0.6, label='Actual')
    plt.scatter(X_test, y_pred, alpha=0.6, label='Predicted')
    plt.xlabel('Feature')
    plt.ylabel('Target')
    plt.legend()
    plt.title('Regression Tree: Actual vs Predicted')
    plt.show()

def feature_importance_example():
    from sklearn.datasets import load_boston
    
    # Using a different dataset for feature importance demonstration
    X, y = make_regression(n_samples=1000, n_features=5, noise=0.1, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = DecisionTreeRegressor(random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    print("\nFeature Importance:")
    for i, importance in enumerate(model.feature_importances_):
        print(f"Feature {i+1}: {importance:.4f}")

if __name__ == "__main__":
    model, X_test, y_test, y_pred = regression_tree_example()
    feature_importance_example()
    # plot_results(X_test, y_test, y_pred)  # Uncomment to visualize results