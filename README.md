# SkinNet-v1: Deep Convolutional Neural Network for High-Dimensional Image Classification

SkinNet-v1 is a highly optimized, deep Convolutional Neural Network (CNN) designed for advanced computer vision tasks, specifically tailored for medical image analysis and automated classification. The network utilizes a hierarchical feature extraction paradigm, progressively expanding representation depth while managing spatial dimensions to capture fine-grained patterns.

---

## Detailed Scientific Analysis and Mathematical Flow

The architecture is engineered to balance computational efficiency with high-capacity pattern recognition. Below is the comprehensive scientific breakdown of the entire data pipeline.

### 1. Spatial Normalization and Feature Scaling

*   **Input Layer (`input_layer_24`)**
    The network accepts raw high-dimensional image tensors. These tensors represent the spatial distribution of light intensity across three color channels (RGB).

*   **Min-Max Rescaling (`rescaling_26`)**
    Every input scalar $x$ within the tensor undergoes an affine transformation:
    $$x_{scaled} = x \times \frac{1}{255}$$
    This scales the input space from $[0, 255]$ to $[0, 1]$. In deep learning, raw pixel values create highly unbalanced activation landscapes. Normalizing the input space to a unified distribution prevents early saturation of activation functions and stabilizes backpropagation by ensuring that weight gradients scale uniformly during gradient descent updates.

---

### 2. Hierarchical Feature Extraction (Convolutional Blocks)

The network utilizes five distinct convolutional blocks. The architecture follows a classic design principle: as the spatial resolution decreases through pooling, the channel depth increases. This allows the model to compress spatial redundancy while building abstract, high-level semantic representations.

#### Block 1: Low-Level Spatial Features
*   **Convolutional Layer (`conv2d_145`)**
    Processes the scaled inputs using 32 filters with a $3 \times 3$ receptive field. It applies the Rectified Linear Unit (ReLU) activation function:
    $$f(x) = \max(0, x)$$
    ReLU introduces non-linearity without suffering from vanishing gradients, enabling the extraction of basic spatial boundaries, such as horizontal and vertical edges.
*   **Convolutional Layer (`conv2d_146`)**
    Applies 64 filters of size $3 \times 3$ with ReLU. This layer combines the low-level edge features from the previous layer to form localized shapes and corners.
*   **Max Pooling (`max_pooling2d_72`)**
    Uses a $2 \times 2$ window with a stride of 2 to perform spatial downsampling. It extracts the maximum activation in each window, providing local translation invariance. This means the network can still identify a feature even if its position in the image shifts slightly.
*   **Batch Normalization (`batch_normalization`)**
    Normalizes the activation distributions across the batch. It recalculates the mean and variance to stabilize the hidden state distributions. This directly counters "Internal Covariate Shift," allowing for higher learning rates, smoother loss surfaces, and faster convergence.

#### Block 2: Textures and Mid-Level Patterns
*   **Convolutional Layer (`conv2d_147`)**
    Applies 128 filters of size $3 \times 3$ with ReLU. The receptive field now covers wider regions of the original input, allowing the network to recognize complex surface textures.
*   **Convolutional Layer (`conv2d_148`)**
    Deepens the representation to 256 filters of size $3 \times 3$ with ReLU to capture advanced pattern intersections.
*   **Max Pooling (`max_pooling2d_73`)**
    Reduces the spatial dimensions by 50%, forcing the network to discard redundant spatial information and retain only the dominant features.

#### Block 3: Deep Structural Features
*   **Convolutional Layer (`conv2d_149`) & (`conv2d_150`)**
    Both layers utilize 512 filters of size $3 \times 3$ with ReLU. At this depth, individual filters do not look at pixels; instead, they activate in response to complex, global anatomical or structural shapes.
*   **Max Pooling (`max_pooling2d_74`)**
    Downsamples the feature maps again, concentrating the high-level representation.

#### Block 4: Complex Representation Synthesis
*   **Convolutional Layer (`conv2d_151`) & (`conv2d_152`)**
    Maintains a high capacity with 512 filters of size $3 \times 3$ with ReLU. These layers map deep semantic relationships across the image.
*   **Max Pooling (`max_pooling2d_75`)**
    Further compresses the spatial dimensions, preserving only highly abstracted topological features.

#### Block 5: Final Feature Concentration
*   **Convolutional Layer (`conv2d_153`)**
    A final 512-filter $3 \times 3$ convolutional layer to synthesize the ultimate representations.
*   **Max Pooling (`max_pooling2d_76`)**
    The final pooling step that prepares the spatial grid for classification.

*Note on Padding:* All convolutional layers utilize "same" padding. This ensures that the outer edges of the feature maps are not prematurely clipped, preserving edge-based information until the pooling layers explicitly downsample them.

---

### 3. Fully Connected Classification Pipeline

*   **Flatten Layer (`flatten_9`)**
    This layer reshapes the multi-dimensional tensor output of the final pooling layer into a single-dimensional vector. For an input of $224 \times 224 \times 3$, the final tensor shape before flattening is $7 \times 7 \times 512$. This results in a 1D vector of size:
    $$7 \times 7 \times 512 = 25,088 \text{ elements}$$

*   **Dense Layer (`dense_14`)**
    A fully connected layer with 128 units and ReLU activation. It performs a non-linear projection of the 25,088 features into a compact 128-dimensional latent space, learning complex combinations of the extracted visual features.

*   **Dropout Layer (`dropout_6`)**
    A powerful regularization technique. It randomly deactivates 50% (`rate=0.5`) of the neurons in the dense layer during each training step. This prevents co-dependency among neurons, forcing the network to learn robust, independent pathways and preventing overfitting.

*   **Output Dense Layer (`dense_15`)**
    Contains a single unit utilizing the Sigmoid activation function:
    $$S(x) = \frac{1}{1 + e^{-x}}$$
    Sigmoid maps any real-valued input to the range $[0, 1]$. This output represents the posterior probability of the target class, making it ideal for binary classification tasks.

---

## Spatial Dimension Tracking (Input: 224x224x3)

The table below shows how the dimensions of the data tensor change as it flows through the network:

| Stage / Layer | Output Dimension | Description |
| :--- | :--- | :--- |
| **Input Tensor** | $224 \times 224 \times 3$ | Raw image input |
| **Block 1 Pooling** | $112 \times 112 \times 64$ | Spatial reduction with 64 channels |
| **Block 2 Pooling** | $56 \times 56 \times 256$ | Mid-level feature mapping |
| **Block 3 Pooling** | $28 \times 28 \times 512$ | High-level pattern synthesis |
| **Block 4 Pooling** | $14 \times 14 \times 512$ | Abstract structural representation |
| **Block 5 Pooling** | $7 \times 7 \times 512$ | Final compressed representation |
| **Flatten Layer** | $25,088$ | 1D vector conversion |
| **Dense Projection** | $128$ | Non-linear dense feature mapping |
| **Output Layer** | $1$ | Class probability output $[0, 1]$ |

---

## Model Architecture Diagram

The visual representation of the network layers, showing the complete flow of tensors from the input layer to the final classification:

![SkinNet_v1 Architecture](SkinNet_v1.keras.png)
