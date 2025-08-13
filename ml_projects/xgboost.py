import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.datasets import load_iris, make_regression, load_boston
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not installed. Run: pip install xgboost")

def xgboost_classification():
    if not XGBOOST_AVAILABLE:
        return None
        
    print("XGBoost Classification Example:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = xgb.XGBClassifier(
        random_state=42,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nFeature Importance:")
    for i, importance in enumerate(model.feature_importances_):
        print(f"{iris.feature_names[i]}: {importance:.4f}")
    
    return model

def xgboost_regression():
    if not XGBOOST_AVAILABLE:
        return None
        
    print("\n\nXGBoost Regression Example:")
    print("=" * 40)
    
    X, y = make_regression(n_samples=1000, n_features=5, noise=0.1, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = xgb.XGBRegressor(
        random_state=42,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")
    print(f"R² Score: {r2:.4f}")
    
    print("\nFeature Importance:")
    for i, importance in enumerate(model.feature_importances_):
        print(f"Feature {i+1}: {importance:.4f}")
    
    return model

def xgboost_with_validation():
    if not XGBOOST_AVAILABLE:
        return None
        
    print("\n\nXGBoost with Validation Curves:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    model = xgb.XGBClassifier(
        random_state=42,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        early_stopping_rounds=10
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Accuracy with early stopping: {accuracy:.4f}")
    print(f"Best iteration: {model.best_iteration}")
    print(f"Best validation score: {model.best_score:.4f}")
    
    return model

def hyperparameter_tuning():
    if not XGBOOST_AVAILABLE:
        return None
        
    print("\n\nXGBoost Hyperparameter Tuning:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    param_grid = {
        'max_depth': [3, 4, 5],
        'learning_rate': [0.01, 0.1, 0.2],
        'n_estimators': [50, 100, 200]
    }
    
    model = xgb.XGBClassifier(random_state=42)
    
    grid_search = GridSearchCV(
        model, 
        param_grid, 
        cv=3, 
        scoring='accuracy',
        n_jobs=-1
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
    if not XGBOOST_AVAILABLE:
        return
        
    print("\n\nFeature Importance Analysis:")
    print("=" * 40)
    
    X, y = make_regression(n_samples=1000, n_features=10, n_informative=5, 
                          n_redundant=2, noise=0.1, random_state=42)
    
    feature_names = [f'feature_{i}' for i in range(X.shape[1])]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = xgb.XGBRegressor(random_state=42, n_estimators=100)
    model.fit(X_train, y_train)
    
    # Different types of feature importance
    importance_types = ['weight', 'gain', 'cover']
    
    for imp_type in importance_types:
        print(f"\nFeature Importance ({imp_type}):")
        importance_dict = model.get_booster().get_score(importance_type=imp_type)
        
        # Sort by importance
        sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        
        for feature, importance in sorted_importance[:5]:  # Top 5 features
            print(f"  {feature}: {importance:.4f}")

def xgboost_with_custom_objective():
    if not XGBOOST_AVAILABLE:
        return
        
    print("\n\nXGBoost Advanced Features:")
    print("=" * 40)
    
    X, y = make_regression(n_samples=1000, n_features=5, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Using DMatrix for better performance
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)
    
    params = {
        'objective': 'reg:squarederror',
        'max_depth': 3,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'random_state': 42
    }
    
    # Train with evaluation
    evals = [(dtrain, 'train'), (dtest, 'eval')]
    model = xgb.train(
        params, 
        dtrain, 
        num_boost_round=100,
        evals=evals,
        early_stopping_rounds=10,
        verbose_eval=False
    )
    
    y_pred = model.predict(dtest)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"MSE with DMatrix: {mse:.4f}")
    print(f"R² Score with DMatrix: {r2:.4f}")
    print(f"Best iteration: {model.best_iteration}")

def plot_feature_importance(model, feature_names=None):
    try:
        import matplotlib.pyplot as plt
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            importance_dict = model.get_booster().get_score(importance_type='gain')
            importances = [importance_dict.get(f'f{i}', 0) for i in range(len(feature_names or []))]
        
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(len(importances))]
        
        plt.figure(figsize=(10, 6))
        indices = np.argsort(importances)[::-1]
        
        plt.bar(range(len(importances)), importances[indices])
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.title('XGBoost Feature Importance')
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        print("Matplotlib not available for plotting")

if __name__ == "__main__":
    if not XGBOOST_AVAILABLE:
        print("Please install XGBoost to run this example:")
        print("pip install xgboost")
    else:
        classification_model = xgboost_classification()
        regression_model = xgboost_regression()
        validation_model = xgboost_with_validation()
        tuned_model = hyperparameter_tuning()
        feature_importance_analysis()
        xgboost_with_custom_objective()
        
        # Uncomment to plot feature importance
        # if classification_model:
        #     iris = load_iris()
        #     plot_feature_importance(classification_model, iris.feature_names)