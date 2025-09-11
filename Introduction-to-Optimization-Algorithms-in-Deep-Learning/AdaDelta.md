# **AdaDelta (Adaptive Delta Optimization)**

AdaDelta, short for **Adaptive Delta Optimization**, is an extension of AdaGrad designed to reduce its aggressive, monotonically decreasing learning rate problem. Instead of accumulating all past squared gradients, AdaDelta uses an **exponentially decaying average of squared gradients**. This adaptive approach allows AdaDelta to continue learning over longer training periods and to handle non-stationary objectives more effectively.


Imagine our group of hikers now has an advanced tool that not only adapts to recent terrain changes but also ensures their gear weight doesn't hinder their progress. This tool dynamically adjusts their stride length, ensuring they can maintain a steady pace without the burden of past terrain slowing them down. Similarly, AdaDelta modifies the learning rate based on a window of recent gradients rather than accumulating all past squared gradients.

This approach allows for a more robust and adaptive learning rate adjustment over time.


## **How AdaGrad Works:**

- **Objective:** AdaDelta aims to minimize the cost function by adaptively adjusting the model's parameters while avoiding the rapid decrease in learning rates encountered by AdaGrad. It focuses on using a limited window of past squared gradients to compute adjustments, thus avoiding the pitfalls of a perpetually diminishing learning rate issue by using a moving average of squared gradients, AdaDelta eliminates the need for an external learning rate parameter entirely. Instead, parameter updates are calculated utilizing the ratio of the RMS of parameter updates to the RMS of gradients.

AdaDelta aims to adapt learning rates per parameter without the excessive decay issue in AdaGrad. It seeks to provide **robust learning rates that remain effective even in long training runs** and across non-convex optimization landscapes.


- **How it Works:**

  - **Initialization:** start with random initial parameters and two state variables: one for accumulating gradients and another for accumulating parameter updates, both initially set to zero. Similar to AdaGrad, AdaDelta initializes accumulators for squared gradients but instead of summing them, it maintains **exponentially decaying averages**.
  
  - **Compute Gradient:** Determine the gradient of the cost function with respect to each parameter using a subset of the training data (mini-batch).

  - **Accumulate Gradients:** Update the first state variable with the squared gradients, applying a decay factor to maintain a focus on recent gradients. AdaDelta keeps an exponentially decaying avergae of squared gradients, preventing uncontrolled growth in the denominator.

  - **Compute Parameter Updates (Δθ):** Determine the parameter updates based on the square root of the accumulated updates state variable divided by the square root of the accumulated gradients state variable, adding a small constant to avoid division by zero. This balances adaptation and stability.

  - **Accumulate updates:** Update the second state variable with the squared parameter updates.

  - **Update parameters:** Modify the model's parameters using the computed updates.
  
  - **Iterate:** The process continues until convergence, with AdaDelta adaptively controlling step sizes at every iteration.

  - **Learning Rate:** Unlike AdaGrad, AdaDelta does not require an explicitly set learning rate $`\eta`$; it computes effective step sizes automatically, reducing sensitivity to hyperparameter tuning.




- **Mathematical Representation:** 

Given parameters $`\theta \in \mathbb{R}^n`$ and loss function $`J(\theta)`$:

1. **Compute gradient:**
   $`g_t = \nabla_\theta J(\theta_t)`$

2. **Update running average of squared gradients:**
   $`E[g^2]_t = \rho E[g^2]_{t-1} + (1 - \rho) g_t^2`$

3. **Compute update step (RMS):**
   $`RMS[g]_t = \sqrt{E[g^2]_t + \epsilon}`$

4. **Update running average of squared parameter updates:**
   $`E[\Delta \theta^2]_t = \rho E[\Delta \theta^2]_{t-1} + (1 - \rho) (\Delta \theta_t)^2`$

   $`RMS[\Delta \theta]_t = \sqrt{E[\Delta \theta^2]_t + \epsilon}`$

5. **Compute parameter update:**
   $`\Delta \theta_t = - \frac{RMS[\Delta \theta]_{t-1}}{RMS[g]_t} \odot g_t`$

6. **Update parameters:**
   $`\theta_{t+1} = \theta_t + \Delta \theta_t`$

where:

* $`\rho`$ = decay constant (commonly 0.9)
* $`\epsilon`$ = small constant to avoid division by zero
* $`\odot`$ = element-wise multiplication



- **Advantages:**
  
  - **Self-adjusting learning rate:** AdaDelta requires no initial learning rate setting, making it easier to configure and adapt to different problems, hence, reducing hyperparameter sensitivity.

  - **Addressing diminishing learning rates:** By limiting the accumulation of past gradients to a fixed-size window, AdaDelta mitigates the issue of diminishing learning rates, ensuring more sustainable and effective parameter updates.

  - **Suitable for Non-Convex Problems:** Performs well in deep learning tasks, particularly where landscapes are irregular and dynamic.

  - **Robust Adaptivity:** Balances parameter updates through RMS scaling, ensuring stable and efficient convergence.


- **Challenges:**

  - **Complexity:** AdaDelta's mechanism, involving the tracking and updating of two separate state variables for gradients and parameter updates, adds complexity to the algorithm. This can make it more challenging to implement and understand compared to simpler methods like SGD.

  - **Convergence rate:** AdaDelta might converge more slowly than other optimizers like `Adam`, especially on problems where the learning rate needs more aggressive tuning. The self-adjusting learning rate mechanism can sometimes be overly cautions, leading to slower progress. 

  - **Extra Hyperparameters:** Requires tuning of the decay rate \$`\rho`\$ and sometimes \$`\epsilon`\


---

  

