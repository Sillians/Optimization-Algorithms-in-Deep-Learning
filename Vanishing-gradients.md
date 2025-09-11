# **Vanishing Gradients**

The vanishing gradient problem occurs during the training of deep neural networks, where gradients become extremely small as they are propagated backward through the network layers. This causes the weights of the initial layers to update very slowly, or not at all, which effectively halts the learning process for those layers.

It is primarily caused by using "saturating" activation functions like `sigmoid` and `tanh`, whose derivatives are small. When these small derivatives are multiplied through many layers during backpropagation, the gradient shrinks significantly, especially in deep networks. Poor initial weight settings can also contribute by starting with minuscule gradients.


![Alt text](/images/vanishing-gradients.png)


## Causes of Vanishing gradients

The primary causes of vanishing gradients are the network's depth and the activation functions used.

- **Activation functions:** Traditional functions like `sigmoid` and `hyperbolic tangent (tanh)` compress their input into a small output range. Their derivatives are also small (the maximum derivative of the sigmoid function is `0.25`). When these small derivatives are multiplied together during backpropagation across many layers, the gradient exponentially shrinks toward zero.

- **Deep network architectures:** In very deep networks, like early `Recurrent Neural Networks (RNNs)`, gradients are backpropagated through many layers or time steps. Each step involves a multiplication that can cause the gradient signal to diminish significantly.


## How do vanishing gradients impact neural network training?

The vanishing gradient problem has several negative consequences for deep learning models:

- **Slow or stalled learning:** Since the gradients become too small, the network's weights and biases receive negligible updates, causing the training process to slow down or stagnate completely.
- **Inaccurate models:** If early layers don't learn effectively, the network can't capture the fundamental features of the input data, leading to suboptimal performance.
- **Limited learning capacity:** The network fails to utilize the representational power of its deeper layers and may perform no better than a much shallower network.
- **Difficulty capturing long-term dependencies:** In `RNNs`, vanishing gradients make it difficult to remember information from earlier time steps, preventing the model from capturing dependencies over long sequences.


## How can vanishing gradients be mitigated?

Overcoming vanishing gradients was a critical breakthrough that enabled the modern AI era. Some of the most effective solutions include:

- **Alternative activation functions:**

    - **Rectified Linear Unit (ReLU):** The most popular solution, `ReLU's` derivative is 1 for positive inputs, which prevents the gradient from shrinking.
    - **ReLU variants:** `Leaky ReLU` and `Parametric ReLU (PReLU)` address the `"dying ReLU"` problem by allowing a small, non-zero gradient for negative inputs.

- **Architectural innovations:**

    - **Residual networks (ResNets):** These use "skip connections" that allow gradients to bypass layers, creating shortcuts for gradient flow.
    - **Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU):** These gated architectures for RNNs regulate gradient flow, enabling them to retain information over long sequences.

- **Weight initialization:** Using initialization strategies like `He` or `Xavier` initialization helps to set appropriate starting weights, preventing the activation functions from saturating early in training.

- **Normalization techniques:** Batch Normalization standardizes the inputs to each layer, which stabilizes the learning process and reduces the likelihood of gradients collapsing.
