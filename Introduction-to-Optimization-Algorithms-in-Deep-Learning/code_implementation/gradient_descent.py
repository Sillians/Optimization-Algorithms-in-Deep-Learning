import numpy as np

# Example implementation of Gradient Descent
# fitting y = 2x + 3
def gradient_descent(X, y_true, learning_rate=1e-6, n_iterations=1000):
    m = len(X) # number of samples
    X_b = np.c_[np.ones((m, 1)), X] # add bias term
    theta = np.random.randn(X_b.shape[1], 1) # initialize parameters
    y_pred = X_b.dot(theta) # initial predictions
    
    # Gradient Descent
    for iteration in range(n_iterations):
        gradients = 2/m * X_b.T.dot(y_pred - y_true) # compute gradients
        theta -= learning_rate * gradients

    return theta

np.random.seed(42)
X = 2 * np.random.rand(100, 1)
y_true = 2 * X + 3 + np.random.randn(100, 1) # adding some noise
theta = gradient_descent(X, y_true)
print("Estimated parameters (theta):", theta)



