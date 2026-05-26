from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def train_test_split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """Split features and target into training and test sets."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_linear_regression(X_train, y_train):
    """Train a linear regression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model
