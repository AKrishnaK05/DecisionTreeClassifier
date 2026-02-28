import joblib
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import os

def train_model():
    """
    Train a Decision Tree Classifier on the Iris dataset.
    
    The Iris dataset contains 150 samples of iris flowers with 4 features:
    - Sepal length
    - Sepal width
    - Petal length
    - Petal width
    
    The target is 3 classes: Setosa, Versicolor, and Virginica.
    """
    print("Loading Iris dataset...")
    data = load_iris()
    X, y = data.data, data.target
    feature_names = data.feature_names
    target_names = data.target_names

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"Training Decision Tree Classifier...")
    # Initialize the classifier
    # criterion='gini' is used to measure the quality of a split
    # max_depth=None means nodes are expanded until all leaves are pure
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)

    # Evaluate the model
    score = clf.score(X_test, y_test)
    print(f"Model accuracy: {score:.2f}")

    # Save the model and metadata
    model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
    model_data = {
        'model': clf,
        'feature_names': feature_names,
        'target_names': target_names
    }
    
    joblib.dump(model_data, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_model()
