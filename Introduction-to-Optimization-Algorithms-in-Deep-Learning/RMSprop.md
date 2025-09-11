# **Root Mean Square Propagation (RMSProp)**

RMSprop (Root Mean Square Propagation) is an adaptive learning rate optimization algorithm designed to address AdaGrad's diminishing learning rates issues.

Continuing with analogy of the hikers navigating a foggy valley, `RMSprop` equips our hikers with an adaptive tool that allows them to maintain a consistent pace despite the terrain's complexity. This tool evaluates the recent terrain and adjusts their steps accordingly, ensuring they neither get stuck in difficult areas due to excessively small steps nor overshoot their target with overly large steps. `RMSprop` achieves this by modulating the learning rate based on a moving average of the squared gradients. 

## **How AdaGrad Works:**

- **Objective:** RMSprop, like its predecessors, aims to optimize the model's parameters to minimize the cost function. Its key innovation lies in adjusting the learning rate for each parameter using a moving average of recent squared gradients, ensuring efficient and stable convergence. It was developed to address the limitations of **AdaGrad**: the aggressive, monotonically decreasing learning rate.
Its goal is to:

* Adapt the learning rate per parameter like AdaGrad.
* Prevent the learning rate from decaying too quickly by using an **exponentially decaying average** of past squared gradients instead of their sum.


- **How it Works:**

  - **Initialization:** Start with random initial values for the model's parameters and initialize a running average of squared gradients, typically as a vector of zeros of the same size as the parameters.
  - **Compute gradient:** Calculate the gradient of the cost function with respect to each parameter using a selected subset of the training data (mini-batch).
  - **Update squared gradient avergae:** Update the running average of squared gradients using a decay factor, $\rho$, often set to `0.9`. This moving average emphasizes more recent gradients, preventing the learning rate from diminishing too rapidly.
  - **Adjust Learning rate:** Scale down the gradient by the square root of the updated running average, normalizing the updates and allowing for consistent pace of learning across parameters. This allows RMSprop to perform well on **non-stationary** or **online learning problems**, such as recurrent neural networks (RNNs).
  - **Update parameters:** Apply the adjusted gradients to update the model's parameters.



- **Mathematical Representation:** 

Given parameters $`\theta \in \mathbb{R}^n`$ and loss function $`J(\theta)`$:

1. **Compute gradient:**
   $`g_t = \nabla_\theta J(\theta_t)`$

2. **Update exponentially decaying average of squared gradients:**
   $`E[g^2]_t = \rho E[g^2]_{t-1} + (1 - \rho) g_t^2`$

3. **Parameter update rule:**
   $`\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{E[g^2]_t} + \epsilon} \odot g_t`$

where:

* $`\eta`$ = learning rate
* $`\rho`$ = decay rate (commonly $0.9$)
* $`\epsilon`$ = small constant to avoid division by zero
* $`\odot`$ = element-wise operation


- **Advantages:**
  - **Adaptive Learning rates:** RMSprop dynamically adjusts learning rates, making it robust to the scale of gradients and well-suited for optimizing deep neural networks.
  - **Overcoming AdaGrad's limitations:** By focusing on recent gradients, RMSprop prevents the aggressive, monotonically decreasing learning rate problem seen in `AdaGrad`, ensuring sustained progress in training.
  - **Good for Non-Stationary Problems:** Effective for training RNNs and other models with changing dynamics.


- **Challenges:**
  - **Extra Hyperparameter ($\rho$):** Requires tuning of the decay rate in addition to the learning rate.
  - **No Bias Correction:** Unlike Adam, RMSprop doesn't explicitly correct for initialization bias in moving averages.
  - **Sensitive to Learning Rate:** Despite being adaptive, careful tuning of $`\eta`$ is still often necessary for stable training.


## **Summary**:

RMSProp is essentially **AdaGrad with exponential decay**, making it suitable for non-stationary objectives and deep learning tasks, but it lacks the bias correction and momentum advantages later introduced in **Adam**.

