import numpy as np

# y = 2a^2 + 3b + 5
np.random.seed(45)
m = 30
a = 2 * np.random.rand(m, 1)
b = 3 * np.random.rand(m, 1)

# ground truth
y_true = 2 * a**2 + 3 * b + 5 + np.random.randn(m, 1) # add noise

# Design matrix for linear model: [1, a, b]
X = np.hstack((np.ones((m, 1)), a, b))

# Parameters: bias, w_a, w_b (scalars stored as vector)
theta = np.random.rand(3, 1)

learning_rate = 1e-2
n_iterations = 5000
for iteration in range(n_iterations):
    y_pred = X.dot(theta)
    error = (y_pred - y_true)
    loss = np.mean(error**2)
    if iteration % 500 == 0:
        print(f"iteration: {iteration:4d}, loss = {loss:.6f}")
    
    # calculate the gradients and update the parameters
    gradient = (2/m) * X.T.dot(error)
    theta -= learning_rate * gradient

print(f"theta (bias, w_a, w_b):", theta.ravel())
