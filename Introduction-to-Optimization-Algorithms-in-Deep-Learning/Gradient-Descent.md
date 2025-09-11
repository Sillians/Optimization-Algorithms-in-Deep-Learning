# Gradient Descent

Gradient descent is a first-order iterative optimization algorithm used to find the minimum of a differentiable function. It is widely used in machine learning and deep learning to minimize loss functions by iteratively adjusting model parameters (weights and biases) in the direction of the steepest descent, as indicated by the negative gradient of the function. The goal of gradient descent is to find the set of parameters that minimize the loss function, thereby improving the model's performance on the training data. 

It's akin to a hiker trying to find the lowest point in a valley shroudded in fog, taking steps downhill based on the steepness of the terrain. The hiker starts at a random point and can only feel the slope of the ground beneath their feet. To reach the valley's lowest point, the hiker takes steps proportional to the steepness of the slope, moving in the direction that decreases their altitude most rapidly.


![Alt text](../images/gradient-descent.png "Gradient Descent")

The `figure` above illustrates the concept of gradient descent. The cost function is convex, and the goal is to find the minimum point. The gradient descent algorithm starts with a randomly selected initial weight. The arrows represent the direction of the steepest descent, and the path taken by the algorithm is shown as a series of steps moving towards the minimum. The size of each step is determined by the learning rate, which controls how quickly or slowly the algorithm converges to the minimum.

## How Gradient Descent Works

All deep learning optimization algorithms are based on the principle of gradient descent. Hence, having a solid understanding of the technical and mathematical workings of gradient descent is crucial for grasping more advanced optmization techniques.

- **Objective:** The primary objective of gradient descent is to find a function's parameters (weights and biases) that minimize a given cost function. In the context of deep learning, the cost function is the average of the loss function over the training dataset, which quantifies the difference between the model's predictions and the actual target values. While the loss function measures the error for a single training example, the cost function provides a broader view of the model's performance across all training examples.

- **How it Works:**
  - **Initialization:** The algorithm starts with an initial guess for the model parameters, which can be randomly assigned or set to specific values.
  
  - **Compute Gradient:** The gradient of the cost function with respect to the model parameters is computed. The gradient is a vector that points in the direction of the steepest ascent of the function. In the context of optimization, we are interested in the negative gradient, which points in the direction of the steepest descent.
  
  - **Update Parameters:** The model parameters are updated by moving them in the direction of the negative gradient. This step is done by subtracting a fraction of the gradient from the current values of the parameters. The size of this step is determined by the learning rate, a hyperparameter that controls how quickly or slowly the algorithm converges to the minimum.
  
  - **Iterate:** The process of computing the gradient and updating the parameters is repeated iteratively until convergence is achieved. Convergence occurs when the changes in the cost function or the model parameters become negligible, indicating that the algorithm has reached a minimum.
  
  - **Convergence:** The algorithm continues to iterate until it converges to a minimum of the cost function. This can be a local minimum or, in the case of convex functions, the global minimum.
  
  - **Learning Rate:** The learning rate is a crucial hyperparameter that determines the size of the steps taken towards the minimum. A small learning rate may result in slow convergence, while a large learning rate can cause the algorithm to overshoot the minimum and potentially diverge.



- **Mathematical Representation:**

Given a loss function $`J(\theta)`$ with parameters $`\theta \in \mathbb{R}^n`$, the update rule for gradient descent can be expressed as:

$`\theta_{t+1} = \theta_t - \eta \nabla_\theta J(\theta_t)`$

where:

* $`\theta_t`$ = the model parameters(weights and biases) at iteration $t$
* $`\eta`$ = learning rate (step size), a hyperparameter that controls the step size during each iteration.
* $`\nabla_\theta J(\theta_t)`$ = gradient of the loss function with respect to the parameters at $t$


**Explanation**:

* The gradient $`\nabla_\theta J(\theta_t)`$ points in the direction of steepest increase(ascent) of the function.

* Subtracting it moves the parameters in the direction of steepest decrease(descent), step by step, until convergence (ideally at a local or global minimum).

The learning rate $`\eta`$ is crucial; if it's too large, the algorithm may overshoot the minimum and diverge. If it's too small, convergence may be very slow.

![Alt text](../images/learning-rate.png "Learning Rate")

The `figure` above illustrates the impact of different learning rates on the convergence of gradient descent. The left plot shows a small learning rate, resulting in slow convergence with many small steps towards the minimum. The middle plot represents an optimal learning rate, where the algorithm converges efficiently to the minimum. The right plot demonstrates a large learning rate, causing the algorithm to overshoot the minimum and potentially diverge, failing to converge.


## Challenges of Gradient Descent
While gradient descent is a fundamental optimization algorithm, it has several challenges and limitations that can affect its performance in training deep learning models:
- **Local Minima and saddle points:** Gradient descent can get stuck in local minima or saddle points, especially in non-convex loss landscapes common in deep learning. This can prevent the algorithm from finding the global minimum.
  
- **Choosing the Learning Rate:** Selecting an appropriate learning rate is crucial. A learning rate that is too high can cause the algorithm to diverge, while a learning rate that is too low can lead to slow convergence.
  
- **Computational Cost:** For large datasets, computing the gradient over the entire dataset can be computationally expensive. This has led to the development of variants like Stochastic Gradient Descent (SGD) and Mini-batch Gradient Descent, which use subsets of the data to compute the gradient, reducing computational cost and introducing noise that can help escape local minima.
  
- **Sensitivity to Feature Scaling:** Gradient descent can be sensitive to the scale of the features in the dataset. If features are not properly scaled, the algorithm may converge slowly or oscillate.
  
- **Convergence Issues:** Depending on the shape of the loss surface, gradient descent may converge slowly or oscillate around the minimum, especially in cases of steep and flat regions.
  
- **Non-Convexity:** Many deep learning models have non-convex loss functions, making it challenging for gradient descent to find the global minimum. 




**Code Breakdown (Linear model (bias + a + b) — gradient descent from scratch)**

Ground truth: $\ y = 2a + 3$

Input/feature: $X\in\mathbb{R}^{m\times p}$

Parameter: $\theta\in\mathbb{R}^p$

predictions: $\hat y = X\theta$

Loss: $J(\theta) = \frac{1}{m}\sum_{i=1}^m (\hat y_i - y_i)^2$

Gradient: $\nabla_\theta J (\theta_t)= \frac{2}{m} X^\top (X\theta - y)$.

Update parameter: $\theta_{t+1} = \theta_t - \eta \nabla_\theta J(\theta_t)$