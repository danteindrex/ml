import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC, SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.datasets import load_iris, make_regression, make_classification, make_circles
import matplotlib.pyplot as plt

def svm_linear_classification():
    print("SVM Linear Classification Example:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features for SVM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = SVC(kernel='linear', random_state=42)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print(f"\nNumber of support vectors: {model.n_support_}")
    print(f"Support vector indices: {len(model.support_)}")
    
    return model, scaler

def svm_rbf_classification():
    print("\n\nSVM RBF Kernel Classification:")
    print("=" * 40)
    
    # Create a non-linear dataset
    X, y = make_circles(n_samples=500, factor=0.3, noise=0.1, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = SVC(kernel='rbf', gamma='scale', C=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Number of support vectors: {model.n_support_}")
    
    return model, X, y, scaler

def svm_polynomial_classification():
    print("\n\nSVM Polynomial Kernel Classification:")
    print("=" * 40)
    
    X, y = make_classification(n_samples=500, n_features=2, n_redundant=0, 
                             n_informative=2, n_clusters_per_class=1, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = SVC(kernel='poly', degree=3, gamma='scale', C=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Number of support vectors: {model.n_support_}")
    
    return model

def svm_regression():
    print("\n\nSVM Regression (SVR) Example:")
    print("=" * 40)
    
    X, y = make_regression(n_samples=500, n_features=1, noise=20, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    
    # Try different kernels
    kernels = ['linear', 'rbf', 'poly']
    best_model = None
    best_score = float('inf')
    
    for kernel in kernels:
        model = SVR(kernel=kernel, gamma='scale', C=1.0)
        model.fit(X_train_scaled, y_train_scaled)
        
        y_pred_scaled = model.predict(X_test_scaled)
        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\n{kernel.upper()} kernel:")
        print(f"  MSE: {mse:.4f}")
        print(f"  R²: {r2:.4f}")
        print(f"  Support vectors: {len(model.support_)}")
        
        if mse < best_score:
            best_score = mse
            best_model = model
    
    return best_model, scaler_X, scaler_y

def hyperparameter_tuning():
    print("\n\nSVM Hyperparameter Tuning:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Parameter grid for grid search
    param_grid = [
        {
            'kernel': ['linear'],
            'C': [0.1, 1, 10, 100]
        },
        {
            'kernel': ['rbf'],
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
        },
        {
            'kernel': ['poly'],
            'C': [0.1, 1, 10],
            'degree': [2, 3, 4],
            'gamma': ['scale', 'auto']
        }
    ]
    
    svm = SVC(random_state=42)
    
    grid_search = GridSearchCV(
        svm, 
        param_grid, 
        cv=5, 
        scoring='accuracy',
        n_jobs=-1,
        verbose=0
    )
    
    grid_search.fit(X_train_scaled, y_train)
    
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("Best parameters:")
    for param, value in grid_search.best_params_.items():
        print(f"  {param}: {value}")
    print(f"\nBest cross-validation score: {grid_search.best_score_:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    
    return best_model, scaler

def svm_with_probability():
    print("\n\nSVM with Probability Estimates:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Enable probability estimates
    model = SVC(kernel='rbf', probability=True, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    print("\nSample probability predictions:")
    for i in range(min(5, len(y_test))):
        print(f"Sample {i}: True={iris.target_names[y_test[i]]}, "
              f"Pred={iris.target_names[y_pred[i]]}")
        print(f"  Probabilities: {dict(zip(iris.target_names, y_proba[i]))}")
    
    return model

def multiclass_vs_binary():
    print("\n\nMulticlass vs Binary Classification:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    # Binary classification (class 0 vs rest)
    y_binary = (y == 0).astype(int)
    
    X_train, X_test, y_train_multi, y_test_multi = train_test_split(X, y, test_size=0.2, random_state=42)
    _, _, y_train_binary, y_test_binary = train_test_split(X, y_binary, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Multiclass SVM
    multi_svm = SVC(kernel='rbf', random_state=42)
    multi_svm.fit(X_train_scaled, y_train_multi)
    multi_pred = multi_svm.predict(X_test_scaled)
    multi_accuracy = accuracy_score(y_test_multi, multi_pred)
    
    # Binary SVM
    binary_svm = SVC(kernel='rbf', random_state=42)
    binary_svm.fit(X_train_scaled, y_train_binary)
    binary_pred = binary_svm.predict(X_test_scaled)
    binary_accuracy = accuracy_score(y_test_binary, binary_pred)
    
    print(f"Multiclass accuracy: {multi_accuracy:.4f}")
    print(f"Binary accuracy: {binary_accuracy:.4f}")
    print(f"Multiclass support vectors: {multi_svm.n_support_}")
    print(f"Binary support vectors: {binary_svm.n_support_}")

def plot_svm_decision_boundary(model, X, y, scaler=None, title="SVM Decision Boundary"):
    if X.shape[1] != 2:
        print("Can only plot decision boundary for 2D data")
        return
    
    plt.figure(figsize=(10, 8))
    
    if scaler:
        X_scaled = scaler.transform(X)
    else:
        X_scaled = X
    
    # Create a mesh
    h = 0.01
    x_min, x_max = X_scaled[:, 0].min() - 1, X_scaled[:, 0].max() + 1
    y_min, y_max = X_scaled[:, 1].min() - 1, X_scaled[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Predict on mesh
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(mesh_points)
    Z = Z.reshape(xx.shape)
    
    # Plot
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.Set1)
    scatter = plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y, cmap=plt.cm.Set1)
    
    # Plot support vectors
    if hasattr(model, 'support_vectors_'):
        plt.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1],
                   s=100, facecolors='none', edgecolors='black', linewidth=2)
    
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.colorbar(scatter)
    plt.show()

if __name__ == "__main__":
    linear_model, linear_scaler = svm_linear_classification()
    rbf_model, X_circles, y_circles, rbf_scaler = svm_rbf_classification()
    poly_model = svm_polynomial_classification()
    svr_model, svr_scaler_x, svr_scaler_y = svm_regression()
    tuned_model, tuned_scaler = hyperparameter_tuning()
    prob_model = svm_with_probability()
    multiclass_vs_binary()
    
    # Uncomment to visualize decision boundary for circles dataset
    # plot_svm_decision_boundary(rbf_model, X_circles, y_circles, rbf_scaler, "SVM RBF Decision Boundary")