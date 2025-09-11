# **Adam (Adaptive Moment Estimation)**

Adam, short for **Adaptive Moment Estimation** combines the best properties of `AdaGrad` and `RMSprop` to provide an optimization algorithm that can handle sparse gradients on noisy problems.

Adam is one of the most popular optimization algorithms in deep learning. It combines the strengths of two methods, **Momentum** and **RMSProp**, to provide an adaptive learning rate mechanism that leverages both the first moment (mean of gradients) and the second moment (uncentered variance of gradients).

Using our hiking analogy, imagine that the hikers now have access to a state-of-the-art navigation tool that not only adapts to the terrain’s difficulty but also keeps track of their direction to ensure smooth progress. This tool adjusts their pace based on both the recent and accumulated gradients, ensuring they efficiently navigate towards the valley’s bottom without veering off course. `Adam` achieves this by maintaining estimates of the first and second moments of the gradients, thus providing an adaptive learning rate mechanism.


## **How AdaGrad Works:**

- **Objective:** Adam seeks to optimize the model’s parameters to minimize the cost function, utilizing adaptive learning rates for each parameter. It uniquely combines `momentum` (keeping track of past gradients) and scaling the learning rate based on the second moments of the gradients, making it effective for a wide range of problems.

Adam seeks to achieve fast convergence by combining `momentum` (smoother parameter updates) and adaptive learning rates (per-parameter scaling). It is designed to handle noisy, sparse, and non-stationary objectives efficiently.




- **How it Works:**

  - **Initialization:** Start with random initial parameter $`\theta_0`$ values, and initialize a first moment vector (m) and a second moment vector (v). Each “moment vector” stores aggregated information about the gradients of the cost function with respect to the model’s parameters:

    - The first moment vector accumulates the `means (or the first moments) of the gradients`, acting like a `momentum` by averaging past gradients to determine the direction to update the parameters.

    - The second moment vector accumulates the variances (or second moments) of the gradients `(squared gradients)`, helping adjust the size of the updates by considering the variability of past gradients.

    - Both moment vectors are initialized to zero at the start of the optimization. Their size is identical to the size of the model’s parameters (i.e., if a model has N parameters, both vectors will be vectors of size N).

    - Adam also introduces a bias correction mechanism to account for these vectors being initialized as zeros. The vectors’ initial state leads to a bias towards zero, especially in the early stages of training, because they haven’t yet accumulated enough gradient information. To correct this bias, Adam adjusts the calculations of the adaptive learning rate by applying a correction factor to both moment vectors. This factor grows smaller over time and asymptotically approaches 1, ensuring that the influence of the initial bias diminishes as training progresses.

  - **Compute gradient:** For each mini-batch, compute the gradients $`g_t`$ of the cost function with respect to the parameters.
  
  - **Update moments:** Update the first moment vector `(momentum)` with the bias-corrected moving average of the gradients. Similarly, update the second moment vector`(v)` with the bias-corrected moving average of the squared gradients.
  
  - **Adjust learning rate:** Calculate the adaptive learning rate for each parameter using the updated first and second moment vectors, ensuring effective parameter updates.
  
  - **Update parameters:** Use the adaptive learning rates to update the model’s parameters.
  
  - The second moment vector accumulates the variances (or second moments) of the gradients, helping adjust the size of the updates by considering the variability of past gradients.



- **Mathematical Representation:** 

Given parameters $`\theta \in \mathbb{R}^n`$ and loss function $`J(\theta)`$:

1. **Compute gradient:**
   $`g_t = \nabla_\theta J(\theta_t)`$

2. **Update biased first moment estimate (momentum):**
   $`m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t`$

3. **Update biased second moment estimate (squared gradients):**
   $`v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2`$

4. **Bias correction:**
   $`\hat{m}_t = \frac{m_t}{1 - \beta_1^t}`$
   $`\hat{v}_t = \frac{v_t}{1 - \beta_2^t}`$

5. **Parameter update rule:**
   $`\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \odot \hat{m}_t`$

where:

* $`\eta`$ = learning rate
* $`\beta_1`$ = decay rate for first moment (commonly `0.9`)
* $`\beta_2`$ = decay rate for second moment (commonly `0.999`)
* $`\epsilon`$ = small constant to prevent division by zero
* $`\odot`$ = element-wise multiplication



- **Advantages:**

  - **Adaptive learning rates:** Adam adjusts the learning rate for each parameter based on the estimates of the gradients’ first and second moments, making it robust to variations in gradient and curvature.

  - **Bias correction:** The inclusion of bias correction helps Adam to be effective from the very start of the optimization process.

  - **Efficiency:** Adam is computationally efficient and is well-suited for problems with large datasets or parameters.

  - **Fast and Reliable Convergence:** Works well in practice for a wide range of deep learning problems.

  - **Good for Sparse Gradients:** Effective in NLP, recommendation systems, and other tasks with sparse features.

  - **Less Sensitive to Learning Rate Choice:** More robust compared to vanilla SGD, AdaGrad, or RMSProp.




- **Challenges:**

  - **Generalization Gap:** While Adam converges faster, models trained with Adam sometimes generalize worse than those trained with SGD with momentum.
  
  -  **Hyperparameter Sensitivity:** Requires careful tuning of $`\eta`$, $`\beta_1`$, and $`\beta_2`$, though defaults often work well.

  - **Can Overshoot Optima:** In some cases, Adam may overshoot due to aggressive updates.

  - **Not Always the Best Long-Term Performer:** For some large-scale problems, SGD with momentum can outperform Adam in terms of final accuracy.



**Summary:**

Adam is often the **default optimizer** in deep learning because it combines the benefits of momentum and adaptive learning rates. It is well-suited for noisy, sparse, or large-scale problems, though care must be taken with generalization and hyperparameter tuning.

---


