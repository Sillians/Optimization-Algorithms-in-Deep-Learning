# **Global minimum in Deep Learning**

In deep learning, a global minimum is the absolute lowest point in the loss function landscape, where the model's error is as small as possible across the entire parameter space. Achieving a global minimum is the ideal goal for `model optimization`, but it is not a straightforward process.

![Alt text](/images/local-minima.png)

A global minimum represents the ideal state of the model's performance. While achieving the global minimum is the theoretical goal, deep learning models often settle for local minima, which are points where the loss is minimal within a specific region but not necessarily the overall lowest value.


## Challenges in finding the global minimum

- **Non-convex loss landscapes:** Unlike the simple convex functions often used for introductory machine learning, the loss functions for deep neural networks are highly complex and non-convex. This means they have many valleys and hills, with numerous local minima and saddle points, rather than a single, easy-to-find global minimum.

- **High-dimensional space:** A deep neural network can have millions or even billions of parameters, creating an extremely high-dimensional loss landscape. This makes it impossible to visualize and fully explore the entire space to confirm that a true global minimum has been found.

- **Getting stuck in local minima:** Optimization algorithms like `Gradient Descent` can get "stuck" in a local minimum, a point that is lower than all its surrounding points but not the lowest overall.

- **Overparameterization:** In the overparameterized regime, a neural network has enough capacity to fit the training data perfectly, which implies the existence of a global minimum where the loss is zero. 


## How to Address This

- **Hyperparameter Tuning:** Adjusting hyperparameters, such as the learning rate or network architecture, can influence the optimization process and help the model converge to a more desirable minimum. 

- **Initialization:** Differently initializing the neural network's weights can lead the optimizer to different regions of the loss landscape. 

- **Advanced Techniques:** Methods such as `stochastic gradient descent (SGD)` with careful sampling, simulated annealing, genetic algorithms, or even training with the assumption that the loss landscape is star-convex have been proposed to help find or converge to global minima. 
