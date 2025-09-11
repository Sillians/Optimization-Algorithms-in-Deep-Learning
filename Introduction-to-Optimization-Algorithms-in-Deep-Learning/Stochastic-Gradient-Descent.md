# Stochastic Gradient Descent (SGD)

Stochastic Gradient Descent (SGD) is a fundamental optimization algorithm widely used in training deep learning models. It is an extension of the traditional gradient descent algorithm, that introduces randomness into the optimization process to improve convergence speed and help escape local minima. Unlike batch gradient descent, which computes the gradient of the loss function using the entire training dataset, SGD updates the model parameters using the gradient computed from a single training example or a small batch of examples. This stochasticity can lead to faster convergence and better generalization in many scenarios.

To understand the intuition behind SGD, we can again invoke the analogy of a hiker descending a foggy valley. If Gradient Descent represents a cautious hiker who carefully evaluates the slope of the entire valley before taking a step, Stochastic Gradient Descent is akin to a more impulsive hiker who decides their next step based only on the immediate slope of the ground beneath their feet. This approach allows the hiker to make quicker decisions and potentially find a path to the valley's lowest point more rapidly, albeit with more variability in their steps.

![Alt text](../images/sgd.png "Stochastic Gradient Descent")

The `figure` above illustrates the concept of Stochastic Gradient Descent. The cost function is convex, and the goal is to find the minimum point. The SGD algorithm starts with a randomly selected initial weight. The arrows represent the direction of the steepest descent based on individual training examples, and the path taken by the algorithm is shown as a series of steps moving towards the minimum. The size of each step is determined by the learning rate, which controls how quickly or slowly the algorithm converges to the minimum.

This SGD approach can lead to a more erratic path towards the minimum, as each step is influenced by the noise introduced by using individual samples. However, this noise can also help the algorithm escape local minima and explore the parameter space more effectively.


## How Stochastic Gradient Descent Works

- **Objective:** The primary objective of Stochastic Gradient Descent is to find a function's parameters (weights and biases) that minimize a given cost function. SGD achieves this goal more efficiently than traditional gradient descent by using individual training examples or small batches to compute the gradient, allowing for more frequent updates to the model parameters.

In the context of deep learning, the cost function is the average of the loss function over the training dataset, which quantifies the difference between the model's predictions and the actual target values. While the loss function measures the error for a single training example, the cost function provides a broader view of the model's performance across all training examples. 

- **How it Works:**
  - **Initialization:** The algorithm starts with an initial guess for the model parameters, which can be randomly assigned or set to specific values.

  - **Compute Gradient:** Instead of computing the gradient of the cost function using the entire dataset, SGD computes the gradient using a single training example or a small batch of randomly selected examples. This introduces randomness into the optimization process, which can help the algorithm escape local minima and explore the parameter space more effectively.
  - **Update Parameters:** The model parameters are updated by moving them in the direction of the negative gradient computed from the selected training example(s). This step is done by subtracting a fraction of the gradient from the current values of the parameters. The size of this step is determined by the learning rate, a hyperparameter that controls how quickly or slowly the algorithm converges to the minimum.
  - **Iterate:** The process of computing the gradient and updating the parameters is repeated iteratively for each training example or batch until convergence is achieved. Convergence occurs when the changes in the cost function or the model parameters become negligible, indicating that the algorithm has reached a minimum.
  - **Convergence:** The algorithm continues to iterate until it converges to a minimum of the cost function. This can be a local minimum or, in the case of convex functions, the global minimum.
  - **Learning Rate:** The learning rate is a crucial hyperparameter that determines the size of the steps taken towards the minimum. A small learning rate may result in slow convergence, while a large learning rate can cause the algorithm to overshoot the minimum and potentially diverge.



- **Mathematical Representation:** 

In **stochastic gradient descent**, instead of computing the gradient over the full dataset, the update uses the gradient from a **single randomly chosen training example** $`(x^{(i)}, y^{(i)})`$. 

Given a loss function $`J(\theta)`$ with parameters $`\theta \in \mathbb{R}^n`$, the update rule for Stochastic Gradient Descent can be expressed as:


$`\theta_{t+1} = \theta_t - \eta \nabla_\theta J(\theta_t; x^{(i)}, y^{(i)})`$

where:
* $`\theta_t`$ = the model parameters(weights and biases) at iteration $t$

* $`\eta`$ = learning rate (step size), a hyperparameter that controls the step size during each iteration.

* $`(x^{(i)}, y^{(i)})`$ = $i$-th training sample chosen randomly

* $`\nabla_\theta J(\theta_t; x^{(i)}, y^{(i)})`$ = gradient of the loss function with respect to the parameters at $t$, computed using a single training example $`(x^{(i)}, y^{(i)})`$ or a small batch of examples.

**Key difference**:

* **Batch Gradient Descent**: Uses the average gradient over the whole dataset (computationally expensive for large datasets).
  
* **SGD**: Uses one data point at a time (faster updates, noisier path, helps escape local minima).


**Explanation**:

* The gradient $`\nabla_\theta J(\theta_t; x^{(i)}, y^{(i)})`$ points in the direction of steepest increase(ascent) of the function based on a single training example.
  
* Subtracting it moves the parameters in the direction of steepest decrease(descent), step by step, until convergence (ideally at a local or global minimum).
  
* The learning rate $`\eta`$ is crucial; if it's too large, the algorithm may overshoot the minimum and diverge. If it's too small, convergence may be very slow.
  
* The randomness introduced by using individual samples can lead to a more erratic path towards the minimum, but it can also help the algorithm escape local minima and explore the parameter space more effectively.
  
* The frequent updates to the model parameters can lead to faster convergence compared to traditional gradient descent, especially for large datasets.
  
* SGD can be further enhanced by using techniques like learning rate schedules, momentum, and mini-batches to improve convergence and stability.



## **Challenges of Stochastic Gradient Descent**

While Stochastic Gradient Descent is a powerful optimization algorithm, it has several challenges and limitations that can affect its performance in training deep learning models:

- **Variance in Updates:** The randomness introduced by using individual training examples can lead to high fluctuations/variance in the parameter updates. This can make the optimization path more erratic and may require careful tuning of the learning rate to ensure convergence.

- **Choosing the Learning Rate:** Selecting an appropriate learning rate is crucial. A learning rate that is too high can cause the algorithm to diverge, while a learning rate that is too low can lead to slow convergence. Techniques like learning rate schedules or adaptive learning rates can help mitigate this issue.

- **Convergence to Local Minima:** Like traditional gradient descent, SGD can get stuck in local minima or saddle points, especially in non-convex loss landscapes common in deep learning. However, the noise introduced by SGD can sometimes help escape these points.

- **Computational Cost:** While SGD is generally more computationally efficient than batch gradient descent for large datasets, the frequent updates can still be computationally intensive, especially when using very small batches or individual samples. Mini-batch SGD, which uses small batches of data, is often a good compromise between computational efficiency and update stability.




## **Advantages of Stochastic Gradient Descent**

- **Efficiency:** SGD can be more computationally efficient than traditional gradient descent, especially for large datasets, as it updates the model parameters more frequently using individual examples or small batches. Making it more scalable for large-scale machine learning tasks.
  
- **Escape Local Minima:** The randomness introduced by using individual training examples can help the algorithm escape local minima and explore the parameter space more effectively, potentially leading to better overall solutions.

- **Online Learning:** SGD is well-suited for online learning scenarios, where data arrives in a stream, allowing the model to be updated incrementally as new data becomes available.

- **Faster Convergence:** The frequent updates to the model parameters can lead to faster convergence compared to traditional gradient descent, especially for large datasets.

- **Flexibility:** SGD can be easily combined with other techniques, such as momentum, learning rate schedules, and mini-batches, to improve convergence and stability.

