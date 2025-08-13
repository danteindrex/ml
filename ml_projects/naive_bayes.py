import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.datasets import load_iris, make_classification, fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import matplotlib.pyplot as plt

def gaussian_naive_bayes():
    print("Gaussian Naive Bayes Example:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = GaussianNB()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClass priors:")
    for i, prior in enumerate(model.class_prior_):
        print(f"{iris.target_names[i]}: {prior:.4f}")
    
    print("\nSample predictions with probabilities:")
    for i in range(min(5, len(y_test))):
        print(f"True: {iris.target_names[y_test[i]]}, "
              f"Pred: {iris.target_names[y_pred[i]]}")
        print(f"  Probabilities: {dict(zip(iris.target_names, y_proba[i]))}")
    
    return model

def multinomial_naive_bayes_text():
    print("\n\nMultinomial Naive Bayes for Text Classification:")
    print("=" * 40)
    
    # Sample text data
    documents = [
        "I love machine learning and data science",
        "Python is great for data analysis",
        "Machine learning models are powerful",
        "I enjoy working with algorithms",
        "Data science is fascinating",
        "Sports are exciting and fun",
        "I love watching football games",
        "Basketball is my favorite sport",
        "Tennis matches are thrilling",
        "Soccer is popular worldwide"
    ]
    
    labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]  # 0: tech, 1: sports
    label_names = ['Technology', 'Sports']
    
    # Vectorize text data
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(documents)
    
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.3, random_state=42)
    
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    
    print("\nTest predictions:")
    test_indices = X_test.toarray()
    for i, (true_label, pred_label, proba) in enumerate(zip(y_test, y_pred, y_proba)):
        print(f"True: {label_names[true_label]}, Pred: {label_names[pred_label]}")
        print(f"  Confidence: {max(proba):.4f}")
    
    # Show most informative features
    feature_names = vectorizer.get_feature_names_out()
    print("\nMost informative features:")
    
    for class_idx, class_name in enumerate(label_names):
        top_features = np.argsort(model.feature_log_prob_[class_idx])[-5:]
        print(f"\n{class_name} class:")
        for feature_idx in reversed(top_features):
            print(f"  {feature_names[feature_idx]}: {model.feature_log_prob_[class_idx][feature_idx]:.4f}")
    
    return model, vectorizer

def bernoulli_naive_bayes():
    print("\n\nBernoulli Naive Bayes Example:")
    print("=" * 40)
    
    # Create binary features dataset
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                             n_redundant=2, n_classes=2, random_state=42)
    
    # Convert to binary features (0 or 1)
    X_binary = (X > X.mean(axis=0)).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X_binary, y, test_size=0.2, random_state=42)
    
    model = BernoulliNB()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Number of features: {X_binary.shape[1]}")
    print(f"Feature probabilities shape: {model.feature_log_prob_.shape}")
    
    return model

def compare_naive_bayes_variants():
    print("\n\nComparing Naive Bayes Variants:")
    print("=" * 40)
    
    # Create dataset
    X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                             n_redundant=2, n_classes=3, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Gaussian NB (for continuous features)
    gaussian_nb = GaussianNB()
    gaussian_nb.fit(X_train, y_train)
    gaussian_pred = gaussian_nb.predict(X_test)
    gaussian_accuracy = accuracy_score(y_test, gaussian_pred)
    
    # Multinomial NB (for count features)
    # Convert to non-negative integers
    X_train_count = np.abs(X_train * 100).astype(int)
    X_test_count = np.abs(X_test * 100).astype(int)
    
    multinomial_nb = MultinomialNB()
    multinomial_nb.fit(X_train_count, y_train)
    multinomial_pred = multinomial_nb.predict(X_test_count)
    multinomial_accuracy = accuracy_score(y_test, multinomial_pred)
    
    # Bernoulli NB (for binary features)
    X_train_binary = (X_train > X_train.mean(axis=0)).astype(int)
    X_test_binary = (X_test > X_test.mean(axis=0)).astype(int)
    
    bernoulli_nb = BernoulliNB()
    bernoulli_nb.fit(X_train_binary, y_train)
    bernoulli_pred = bernoulli_nb.predict(X_test_binary)
    bernoulli_accuracy = accuracy_score(y_test, bernoulli_pred)
    
    print(f"Gaussian NB Accuracy: {gaussian_accuracy:.4f}")
    print(f"Multinomial NB Accuracy: {multinomial_accuracy:.4f}")
    print(f"Bernoulli NB Accuracy: {bernoulli_accuracy:.4f}")
    
    return gaussian_nb, multinomial_nb, bernoulli_nb

def naive_bayes_with_smoothing():
    print("\n\nNaive Bayes with Smoothing Parameter:")
    print("=" * 40)
    
    # Create small dataset to demonstrate smoothing
    documents = [
        "good movie excellent acting",
        "bad movie terrible plot",
        "great film wonderful story",
        "awful movie poor acting",
        "amazing film superb direction"
    ]
    labels = [1, 0, 1, 0, 1]  # 1: positive, 0: negative
    
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(documents)
    
    # Try different smoothing parameters
    alphas = [0.1, 0.5, 1.0, 2.0, 5.0]
    
    print("Alpha (smoothing) parameter effects:")
    for alpha in alphas:
        model = MultinomialNB(alpha=alpha)
        model.fit(X, labels)
        
        # Predict on training data (for demonstration)
        y_pred = model.predict(X)
        accuracy = accuracy_score(labels, y_pred)
        
        print(f"Alpha = {alpha}: Training Accuracy = {accuracy:.4f}")

def feature_probability_analysis():
    print("\n\nFeature Probability Analysis:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    model = GaussianNB()
    model.fit(X, y)
    
    print("Gaussian parameters for each class and feature:")
    print("(theta = mean, sigma = standard deviation)")
    
    for class_idx, class_name in enumerate(iris.target_names):
        print(f"\n{class_name}:")
        for feature_idx, feature_name in enumerate(iris.feature_names):
            theta = model.theta_[class_idx, feature_idx]
            sigma = np.sqrt(model.var_[class_idx, feature_idx])
            print(f"  {feature_name}: θ={theta:.3f}, σ={sigma:.3f}")

def plot_feature_distributions():
    print("\n\nFeature Distribution Analysis:")
    print("=" * 40)
    
    iris = load_iris()
    X, y = iris.data, iris.target
    
    model = GaussianNB()
    model.fit(X, y)
    
    # Plot distributions for the first feature
    feature_idx = 0  # sepal length
    
    plt.figure(figsize=(12, 4))
    
    for class_idx, class_name in enumerate(iris.target_names):
        plt.subplot(1, 3, class_idx + 1)
        
        # Get data for this class
        class_data = X[y == class_idx, feature_idx]
        
        # Plot histogram
        plt.hist(class_data, bins=10, alpha=0.7, density=True)
        
        # Plot Gaussian fit
        theta = model.theta_[class_idx, feature_idx]
        sigma = np.sqrt(model.var_[class_idx, feature_idx])
        
        x_range = np.linspace(class_data.min(), class_data.max(), 100)
        gaussian_curve = (1 / (sigma * np.sqrt(2 * np.pi))) * \
                        np.exp(-0.5 * ((x_range - theta) / sigma) ** 2)
        
        plt.plot(x_range, gaussian_curve, 'r-', linewidth=2, label='Gaussian fit')
        plt.title(f'{class_name}\nθ={theta:.2f}, σ={sigma:.2f}')
        plt.xlabel(iris.feature_names[feature_idx])
        plt.ylabel('Density')
        plt.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    gaussian_model = gaussian_naive_bayes()
    multinomial_model, text_vectorizer = multinomial_naive_bayes_text()
    bernoulli_model = bernoulli_naive_bayes()
    gauss_model, multi_model, bern_model = compare_naive_bayes_variants()
    naive_bayes_with_smoothing()
    feature_probability_analysis()
    
    # Uncomment to visualize feature distributions
    # plot_feature_distributions()