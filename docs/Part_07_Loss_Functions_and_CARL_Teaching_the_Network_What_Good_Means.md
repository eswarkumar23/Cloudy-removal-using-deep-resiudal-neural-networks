# Part 7: Loss Functions and CARL --- Teaching the Network What "Good" Means

## A Complete Beginner's Guide to the DSen2-CR Cloud Removal System

### Series Navigation

| Part | Title | Status |
|------|-------|--------|
| 1 | Foundations: Satellites, Remote Sensing & The Cloud Problem | Complete |
| 2 | Machine Learning Basics: From Zero to Neural Networks | Complete |
| 3 | Deep Learning & Convolutional Neural Networks | Complete |
| 4 | Residual Networks: Skip Connections & Why They Work | Complete |
| 5 | The DSen2-CR Architecture: The Complete Network Design | Complete |
| 6 | Data Fusion: Combining SAR and Optical Imagery | Complete |
| **7** | **Loss Functions & CARL: Teaching the Network What "Good" Means** | **You Are Here** |
| 8 | The Training Pipeline: Data Loading, Augmentation & Optimization | Next |
| 9 | Evaluation Metrics: How We Measure Success | Upcoming |
| 10 | Complete Code Walkthrough: Line-by-Line Explanation | Upcoming |

---

## Chapter Overview

In the previous parts, we built the DSen2-CR network (Part 5) and learned how 
data flows through it (Part 6). But a fundamental question remains: **how does 
the network learn?**

The answer lies in the **loss function** --- a mathematical formula that tells 
the network exactly how wrong its predictions are. The loss function is arguably 
the most important design choice in any neural network, because it defines what 
"good" means.

DSen2-CR introduces a novel loss function called **CARL (Cloud-Adaptive 
Regularized Loss)** that is specifically designed for the cloud removal problem. 
Understanding CARL requires understanding several simpler loss functions first, 
so we'll build up from scratch.

This part covers:

- What loss functions are and why they matter
- Mean Absolute Error (MAE) --- the simplest loss
- Mean Squared Error (MSE) --- penalizing large errors more
- Why standard losses fail for cloud removal
- The CARL innovation: treating clear and cloudy pixels differently
- Complete mathematical derivation of CARL
- Line-by-line code explanation
- The "hacky trick" that makes CARL work in Keras
- How the cloud mask from Part 6 drives the loss
- Comparing Keras and PyTorch CARL implementations

---

## 7.1 What Is a Loss Function?

### The Fundamental Idea

A loss function (also called cost function, objective function, or error function) 
is a mathematical formula that measures **how different** the network's prediction 
is from the correct answer.

```
THE LOSS FUNCTION CONCEPT
===========================

  Input             Network           Prediction
  (cloudy image) --> [DSen2-CR] -->   (attempt at
                                       cloud-free)
                                         |
                                         |  Compare
                                         v
                                    +----------+
                                    |   LOSS   |
                                    | FUNCTION |
                                    +----+-----+
                                         |
  Ground Truth                           |
  (actual cloud- ----------------------->|
   free image)                           |
                                         v
                                    Single number:
                                    "How wrong is
                                     the prediction?"
                                    
  Small number = good prediction
  Large number = bad prediction
  Zero = perfect (never happens in practice)
```

### Why Loss Matters

The loss function is the ONLY signal that guides training:

```
THE TRAINING LOOP
==================

  1. Network makes prediction
  2. Loss function says "you're THIS wrong" (a number)
  3. Backpropagation calculates: "which weights caused 
     the wrongness?"
  4. Optimizer adjusts weights to REDUCE the loss
  5. Repeat from step 1
  
  The network has NO OTHER GOAL than to minimize the 
  loss function. It doesn't "understand" images. It 
  doesn't "know" what clouds are. It simply adjusts 
  weights until the loss number gets smaller.
  
  Therefore: The loss function DEFINES what the network 
  learns. Choose the wrong loss, and the network learns 
  the wrong thing!
```

### Real-World Analogy

Think of the loss function as a teacher grading an exam:

```
TEACHER ANALOGY
================

  Student's answer: "The capital of France is Lyon"
  Correct answer:   "The capital of France is Paris"
  
  Strict teacher (like MSE):
    "WRONG! -10 points!" (harsh penalty)
    
  Lenient teacher (like MAE):
    "Close, but not quite. -3 points" (gentle penalty)
    
  Smart teacher (like CARL):
    "For the easy question about France: -3 points
     For the hard question about Nauru: -1 point
     (I go easier on hard questions and harder on 
      questions you should have gotten right)"
     
  Each grading strategy produces a DIFFERENT student!
  - Strict teacher --> student memorizes hard but may 
    panic on unusual questions
  - Lenient teacher --> student is relaxed but may be 
    sloppy on easy questions
  - Smart teacher --> student learns when to try hard 
    and when to be creative (BEST)
```

---

## 7.2 Mean Absolute Error (MAE) --- The Simplest Loss

### Definition

MAE is the simplest way to measure prediction error. It takes the absolute 
difference between prediction and ground truth, then averages:

```
MAE: MEAN ABSOLUTE ERROR
==========================

  Formula:
                    1
  MAE = --------- SUM |predicted_i - actual_i|
        N pixels   i

  In words: "How far off is each pixel, on average?"

  Example with 4 pixels:
  
  Predicted:    [0.8,  0.3,  0.5,  1.0]
  Actual:       [1.0,  0.2,  0.6,  0.9]
  
  Differences:  [0.8-1.0, 0.3-0.2, 0.5-0.6, 1.0-0.9]
              = [-0.2,    0.1,     -0.1,     0.1    ]
              
  Absolute:     [0.2,     0.1,      0.1,     0.1    ]
  
  Mean:         (0.2 + 0.1 + 0.1 + 0.1) / 4 = 0.125
  
  MAE = 0.125
```

### MAE in the DSen2-CR Code

```python
# From tools/image_metrics.py:

def cloud_mean_absolute_error(y_true, y_pred):
    """Computes the MAE over the full image."""
    return K.mean(K.abs(y_pred[:, 0:13, :, :] - y_true[:, 0:13, :, :]))
```

Let's break this down piece by piece:

```
CODE BREAKDOWN: cloud_mean_absolute_error
===========================================

y_true shape: [batch, 14, 128, 128]
  Channels 0-12: cloud-free target (13 bands)
  Channel 13:    cloud mask (1 band)

y_pred shape: [batch, 27, 128, 128] 
  Channels 0-12:  network prediction (13 bands)
  Channels 13-25: cloudy input (13 bands, concatenated by network)
  Channel 26:     zeros placeholder

Step by step:

y_pred[:, 0:13, :, :]     
  --> Extract ONLY the 13 predicted bands
  --> Ignore concatenated cloudy input and zeros
  --> Shape: [batch, 13, 128, 128]

y_true[:, 0:13, :, :]     
  --> Extract ONLY the 13 target bands
  --> Ignore cloud mask (channel 13)
  --> Shape: [batch, 13, 128, 128]

K.abs(pred - true)
  --> Absolute difference for every pixel in every band
  --> Shape: [batch, 13, 128, 128]

K.mean(...)
  --> Average across ALL dimensions (batch, bands, height, width)
  --> Shape: scalar (single number)
```

### Properties of MAE

```
MAE PROPERTIES
===============

Advantages:
  + Simple to understand and compute
  + Treats all errors equally (no bias toward big or small)
  + Less sensitive to outliers than MSE
  + Gradient is constant (absolute value has slope +1 or -1)

Disadvantages:
  - Not differentiable at zero (minor technical issue)
  - May converge slowly (constant gradient = steady but not fast)
  - Treats ALL pixels equally (clear AND cloudy)
    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    This is the KEY problem for cloud removal!
```

---

## 7.3 Mean Squared Error (MSE) --- Penalizing Large Errors

### Definition

MSE squares the differences instead of taking absolute values:

```
MSE: MEAN SQUARED ERROR
=========================

  Formula:
                    1
  MSE = --------- SUM (predicted_i - actual_i)^2
        N pixels   i

  Example with the same 4 pixels:
  
  Predicted:    [0.8,  0.3,  0.5,  1.0]
  Actual:       [1.0,  0.2,  0.6,  0.9]
  
  Differences:  [-0.2,  0.1,  -0.1,  0.1]
  
  Squared:      [0.04,  0.01,  0.01,  0.01]
  
  Mean:         (0.04 + 0.01 + 0.01 + 0.01) / 4 = 0.0175
  
  MSE = 0.0175
```

### The Key Difference: Squaring

```
MAE vs MSE: HOW THEY WEIGHT ERRORS
=====================================

  Error    |  MAE penalty  |  MSE penalty
  ---------|---------------|-------------
  0.01     |  0.01         |  0.0001   (100x smaller!)
  0.1      |  0.1          |  0.01     (10x smaller)
  0.5      |  0.5          |  0.25     (2x smaller)
  1.0      |  1.0          |  1.0      (same)
  2.0      |  2.0          |  4.0      (2x bigger!)
  5.0      |  5.0          |  25.0     (5x bigger!)
  10.0     |  10.0         |  100.0    (10x bigger!)
  
  MSE PUNISHES large errors much more than small ones.
  MSE IGNORES small errors (0.01 squared = tiny).
  
  Visual comparison:
  
  MAE:            MSE:
  penalty         penalty
  |    /          |       /
  |   /           |      /
  |  /            |    /
  | /             |  .
  |/              |.
  +------error    +------error
  Linear growth   Quadratic growth
```

### MSE in the Code

```python
def cloud_mean_squared_error(y_true, y_pred):
    """Computes the MSE over the full image."""
    return K.mean(K.square(y_pred[:, 0:13, :, :] - y_true[:, 0:13, :, :]))
```

### RMSE: Root Mean Squared Error

RMSE is simply the square root of MSE, bringing the units back to the 
original scale:

```python
def cloud_root_mean_squared_error(y_true, y_pred):
    """Computes the RMSE over the full image."""
    return K.sqrt(K.mean(K.square(y_pred[:, 0:13, :, :] - y_true[:, 0:13, :, :])))
```

```
RMSE vs MSE
============

  MSE  = 0.0175     (in squared units)
  RMSE = sqrt(0.0175) = 0.132  (back to original units)
  
  RMSE is easier to interpret:
  "On average, pixels are off by about 0.132 units"
  
  But for optimization, MSE and RMSE give the same 
  result (minimizing one minimizes the other).
```

---

## 7.4 Why Standard Losses FAIL for Cloud Removal

### The Fundamental Problem

Standard MAE and MSE treat every pixel equally. But in cloud removal, there are 
two very different types of pixels:

```
THE TWO TYPES OF PIXELS
=========================

Type 1: CLEAR pixels (no cloud covering them)
  - The network has FULL optical information
  - The correct answer is to KEEP THEM UNCHANGED
  - These are "easy" for the network
  - Error here means the network is DAMAGING good data!

Type 2: CLOUDY pixels (cloud or shadow covering them)
  - The network has NO optical information (white blob)
  - The correct answer must be RECONSTRUCTED from SAR
  - These are "hard" for the network
  - Error here is expected but should be minimized

  +------------------+
  | Clear | Cloudy   |
  | area  | area     |
  |       | (white)  |
  | Easy  | Hard     |
  +------------------+
```

### What Happens with Standard MAE

```
PROBLEM WITH STANDARD MAE
===========================

Scenario: Image is 80% clear, 20% cloudy

  Standard MAE = average error across ALL pixels
  
  Clear pixels:   error = 0.01 each (network copies them well)
  Cloudy pixels:  error = 0.50 each (network must reconstruct)
  
  Standard MAE = (0.80 * 0.01) + (0.20 * 0.50) 
               = 0.008 + 0.100 
               = 0.108
               
  The clear pixels dominate! 80% of the average comes 
  from the easy pixels.
  
  If the network slightly improves cloudy reconstruction 
  (0.50 --> 0.45), the MAE changes by:
    New MAE = 0.008 + (0.20 * 0.45) = 0.098
    Change = 0.108 - 0.098 = 0.010
    
  But if the network slightly degrades clear pixels 
  (0.01 --> 0.02), the MAE changes by:
    New MAE = (0.80 * 0.02) + 0.100 = 0.116
    Change = 0.116 - 0.108 = 0.008
    
  The network gets almost EQUAL gradient from improving 
  cloudy areas vs not-degrading clear areas!
  
  Result: Network doesn't focus enough on cloud removal.
  It spends too much effort on preserving clear areas 
  (which the skip connection already handles!).
```

### The Desired Behavior

What we WANT the loss to do:

```
DESIRED CLOUD REMOVAL LOSS BEHAVIOR
======================================

For CLEAR pixels:
  - Compare prediction to CLOUDY INPUT (not target!)
  - Why? Because for clear pixels, the cloudy input 
    IS the correct answer (no cloud there)
  - Penalize if the network CHANGES clear pixels
  - Message: "Don't mess with what's already good!"

For CLOUDY pixels:
  - Compare prediction to CLOUD-FREE TARGET
  - This is the actual ground truth under the cloud
  - Penalize based on how far from true reconstruction
  - Message: "Try harder to reconstruct these!"

For ALL pixels:
  - Also compare prediction to CLOUD-FREE TARGET
  - This provides a global "quality check"
  - Ensures overall image looks correct
  - Message: "The whole image should match ground truth"
```

This is exactly what CARL does.

---

## 7.5 CARL: Cloud-Adaptive Regularized Loss

### The Innovation

CARL (Cloud-Adaptive Regularized Loss) was designed specifically for the 
cloud removal problem. It has two components:

```
CARL STRUCTURE
===============

  CARL = Cloud-Adaptive Term + Regularization Term
  
  Component 1: CLOUD-ADAPTIVE TERM
    Treats clear and cloudy pixels differently:
    - Clear pixels: compare prediction to cloudy input
    - Cloudy pixels: compare prediction to cloud-free target
    
  Component 2: REGULARIZATION TERM
    Standard reconstruction error:
    - ALL pixels: compare prediction to cloud-free target
    
  CARL = Component 1 + lambda * Component 2
  
  (lambda = 1.0 in both Keras and PyTorch implementations)
```

### Mathematical Formula

Let's write out the full formula, then explain every symbol:

```
CARL MATHEMATICAL FORMULA
===========================

CARL = (1/N) SUM_i [ M_i * |P_i - T_i| + (1-M_i) * |P_i - C_i| ]
       + lambda * (1/N) SUM_i |P_i - T_i|

Where:
  N   = total number of pixel values (all batches, bands, pixels)
  i   = index over all pixel values
  P_i = predicted pixel value
  T_i = target (cloud-free ground truth) pixel value
  C_i = cloudy input pixel value
  M_i = cloud mask value (1 = cloudy, 0 = clear)
  lambda = regularization weight (= 1.0)

  |x| means absolute value of x
```

### Dissecting Each Part

Let's understand each component with concrete pixels:

```
DISSECTING CARL WITH EXAMPLE PIXELS
======================================

Setup: 4 pixels, each with one spectral band for simplicity

  Pixel:            A      B      C      D
  Cloud mask (M):   0      0      1      1
                   clear  clear  cloudy  cloudy
  
  Cloudy input (C): 0.50   0.80   4.00   3.50
                   (real)  (real)  (cloud)(cloud)
  
  Target (T):       0.50   0.80   1.20   0.90
                   (same!)  (same!) (ground truth under cloud)
  
  Prediction (P):   0.52   0.78   1.40   1.10

Now compute each part:

PART 1: Cloud-Adaptive Term

  For pixel A (clear, M=0):
    M * |P-T| + (1-M) * |P-C|
    = 0 * |0.52-0.50| + 1 * |0.52-0.50|
    = 0 + 0.02
    = 0.02
    Compare to CLOUDY INPUT (since pixel is clear)
    Penalty for: changing a clear pixel slightly
    
  For pixel B (clear, M=0):
    = 0 + 1 * |0.78-0.80|
    = 0.02
    Compare to CLOUDY INPUT
    
  For pixel C (cloudy, M=1):
    = 1 * |1.40-1.20| + 0
    = 0.20
    Compare to TARGET (ground truth)
    Penalty for: not reconstructing correctly
    
  For pixel D (cloudy, M=1):
    = 1 * |1.10-0.90| + 0
    = 0.20
    Compare to TARGET

  Cloud-Adaptive Term = mean(0.02, 0.02, 0.20, 0.20)
                      = 0.44 / 4 = 0.11

PART 2: Regularization Term

  For ALL pixels, compare to TARGET:
    |P_A - T_A| = |0.52 - 0.50| = 0.02
    |P_B - T_B| = |0.78 - 0.80| = 0.02
    |P_C - T_C| = |1.40 - 1.20| = 0.20
    |P_D - T_D| = |1.10 - 0.90| = 0.20
    
  Regularization = mean(0.02, 0.02, 0.20, 0.20)
                 = 0.44 / 4 = 0.11

CARL = 0.11 + 1.0 * 0.11 = 0.22
```

### Why This Is Better Than Standard MAE

```
WHY CARL IS SUPERIOR
=====================

Standard MAE on the same example:
  MAE = mean(|P-T|) = mean(0.02, 0.02, 0.20, 0.20) = 0.11

CARL on the same example:
  CARL = 0.11 + 0.11 = 0.22

They seem similar, but the GRADIENT is different!

Consider what gradient each pixel receives:

Standard MAE gradient for pixel A (clear):
  d/dP |P-T| = sign(P-T) = +1
  "Push prediction toward target"
  
CARL gradient for pixel A (clear):
  d/dP [(1-M)|P-C| + lambda*|P-T|]
  = sign(P-C) + lambda*sign(P-T)
  = "Push toward CLOUDY INPUT" + "Push toward TARGET"
  
  For clear pixels, C = T (they're the same!), so:
  = sign(P-C) + sign(P-T) = 2 * sign(P-T)
  = DOUBLE gradient - network learns FASTER to 
    preserve clear pixels!

CARL gradient for pixel C (cloudy):
  d/dP [M*|P-T| + lambda*|P-T|]
  = sign(P-T) + lambda*sign(P-T) 
  = 2 * sign(P-T)
  = Also double gradient for reconstruction!

The key insight: For CLEAR pixels, CARL compares to 
the CLOUDY INPUT (what the pixel actually looks like 
before any cloud). This means:
  - If prediction = cloudy input for clear areas: ZERO LOSS
  - The skip connection naturally passes input through
  - CARL reinforces the skip connection's behavior!
```

---

## 7.6 The CARL Code: Line by Line

### The Keras Implementation

Here is the complete CARL loss function with detailed annotations:

```python
def carl_error(y_true, y_pred):
    """Computes the Cloud-Adaptive Regularized Loss (CARL)"""
    
    # 1. Extract cloud mask from target (last channel)
    cloud_cloudshadow_mask = y_true[:, -1:, :, :]
    
    # 2. Create clear mask (inverse of cloud mask)
    clearmask = K.ones_like(y_true[:, -1:, :, :]) - y_true[:, -1:, :, :]
    
    # 3. Extract network prediction (first 13 channels of output)
    predicted = y_pred[:, 0:13, :, :]
    
    # 4. Extract cloudy input (channels 13-25 of output)
    input_cloudy = y_pred[:, -14:-1, :, :]
    
    # 5. Extract cloud-free target (first 13 channels of y_true)
    target = y_true[:, 0:13, :, :]
    
    # 6. Compute CARL
    cscmae = K.mean(
        clearmask * K.abs(predicted - input_cloudy) +       # Clear part
        cloud_cloudshadow_mask * K.abs(predicted - target)  # Cloudy part
    ) + 1.0 * K.mean(K.abs(predicted - target))            # Regularization
    
    return cscmae
```

Now let's go through each line in extreme detail:

```
LINE-BY-LINE BREAKDOWN
========================

LINE 1: cloud_cloudshadow_mask = y_true[:, -1:, :, :]

  y_true shape: [batch, 14, 128, 128]
  
  y_true[:, -1:, :, :] means:
    :     = all batch samples
    -1:   = last channel only (channel 13), KEEPING the dimension
           Note: -1: gives shape [batch, 1, 128, 128]
           (if we used -1 without colon: [batch, 128, 128] - loses dimension!)
    :, :  = all height and width
  
  Result: cloud mask with shape [batch, 1, 128, 128]
  Values: 0 = clear, 1 = cloud/shadow

---------------------------------------------------------------

LINE 2: clearmask = K.ones_like(y_true[:, -1:, :, :]) - y_true[:, -1:, :, :]

  K.ones_like(...) = tensor of all 1s with same shape
  
  ones - cloud_mask:
    Where cloud_mask = 1: clearmask = 1 - 1 = 0
    Where cloud_mask = 0: clearmask = 1 - 0 = 1
    
  Result: inverted mask
    clearmask = 1 where clear, 0 where cloudy
    
  clearmask + cloud_cloudshadow_mask = 1 everywhere (they sum to 1)

---------------------------------------------------------------

LINE 3: predicted = y_pred[:, 0:13, :, :]

  y_pred is the FULL network output, not just the 13-band prediction!
  
  Remember from Part 5, the network output has extra channels due 
  to the "hacky trick":
    Channels 0-12:   The actual prediction (13 bands)
    Channels 13-25:  The cloudy input (concatenated in network)
    Channel 26:      Zeros placeholder
    
  Total: 27 channels
  
  y_pred[:, 0:13, :, :] extracts ONLY the prediction
  Shape: [batch, 13, 128, 128]

---------------------------------------------------------------

LINE 4: input_cloudy = y_pred[:, -14:-1, :, :]

  This extracts the CLOUDY INPUT from the network output!
  
  Why is the cloudy input in y_pred? Because of the "hacky trick"
  (see Section 7.7 below). The network concatenates it to the 
  output so the loss function can access it.
  
  y_pred[:, -14:-1, :, :]:
    -14:-1 means channels 13 through 25 (14 channels? No!)
    -14 from end = channel 27-14 = channel 13
    -1  from end = channel 26 (exclusive, so up to 25)
    = channels 13 to 25 = 13 channels of cloudy input
    
  Shape: [batch, 13, 128, 128]

---------------------------------------------------------------

LINE 5: target = y_true[:, 0:13, :, :]

  Simple: first 13 channels of ground truth
  Shape: [batch, 13, 128, 128]

---------------------------------------------------------------

LINE 6: THE CARL COMPUTATION

  cscmae = K.mean(
      clearmask * K.abs(predicted - input_cloudy) +
      cloud_cloudshadow_mask * K.abs(predicted - target)
  ) + 1.0 * K.mean(K.abs(predicted - target))

  Let's trace this for ONE pixel at position (b, c, h, w):
  
  Case A: Clear pixel (clearmask=1, cloud_mask=0)
    Term 1: 1 * |pred - cloudy_input| = |pred - input|
    Term 2: 0 * |pred - target| = 0
    Adaptive part: |pred - input|
    Regularization: |pred - target|
    
    Since for clear pixels, input = target: BOTH terms are the same
    
  Case B: Cloudy pixel (clearmask=0, cloud_mask=1)
    Term 1: 0 * |pred - cloudy_input| = 0
    Term 2: 1 * |pred - target| = |pred - target|
    Adaptive part: |pred - target|
    Regularization: |pred - target|
    
    BOTH terms push toward the target (double strength!)
```

---

## 7.7 The "Hacky Trick": How CARL Gets the Cloudy Input

### The Problem

Keras loss functions only receive two arguments: `y_true` (ground truth) and 
`y_pred` (prediction). But CARL needs THREE things:

1. The prediction (from `y_pred`)
2. The cloud-free target (from `y_true`)
3. The cloudy input (NOT available in a standard loss!)

```
THE PROBLEM WITH KERAS LOSS FUNCTIONS
=======================================

Standard Keras loss signature:
  def loss_function(y_true, y_pred):
      ...

What CARL needs:
  def carl(y_true, y_pred, input_cloudy):  # <-- NOT ALLOWED!
      ...

Keras ONLY passes y_true and y_pred to the loss function.
There's no standard way to pass a third argument.

SOLUTION: Smuggle the cloudy input inside y_pred!
```

### The Hacky Trick

The network is modified to concatenate extra information onto its output:

```python
# From dsen2cr_network.py (end of DSen2CR_model function):

if use_cloud_mask:
    shape_n = tf.shape(input_opt)

    def concatenate_array(x):
        global shape_n
        return K.concatenate([x, K.zeros(shape=(batch_per_gpu, 1, 
                              shape_n[2], shape_n[3]))], axis=1)

    # Step 1: Concatenate prediction with cloudy optical input
    x = Concatenate(axis=1)([x, input_opt])

    # Step 2: Add a zeros channel (placeholder)
    x = Lambda(concatenate_array)(x)
```

Let's trace what happens to the output tensor:

```
THE OUTPUT SMUGGLING TRICK
============================

Step 1: x starts as the prediction
  x shape: [batch, 13, 128, 128]
  Content: the cloud-free prediction (13 optical bands)

Step 2: Concatenate with cloudy input (input_opt)
  x = Concatenate(axis=1)([x, input_opt])
  
  x shape: [batch, 26, 128, 128]
  Channels 0-12:  prediction
  Channels 13-25: cloudy input (smuggled in!)

Step 3: Add zeros placeholder
  x = Lambda(concatenate_array)(x)
  
  x shape: [batch, 27, 128, 128]  
  Channels 0-12:  prediction
  Channels 13-25: cloudy input
  Channel 26:     zeros

Why the zeros channel?
  The cloud mask in y_true is appended as channel 14 (index 13).
  To make the indexing work symmetrically in the loss function,
  a corresponding "slot" is added to y_pred.
  
  y_true: [batch, 14, H, W]   y_pred: [batch, 27, H, W]
  
  y_true[:, 0:13, :, :]  = target         y_pred[:, 0:13, :, :]  = prediction
  y_true[:, -1:, :, :]   = cloud mask     y_pred[:, -14:-1, :, :] = cloudy input
                                           y_pred[:, -1:, :, :]   = zeros

Now the loss function can extract everything it needs 
from just y_true and y_pred!
```

### Why This Is Called "Hacky"

```
WHY "HACKY"?
=============

The code comments say:
  "the hacky trick with global variables and with lambda 
   functions is needed to avoid errors when pickle saving 
   the model. Tensors are not pickable."

Problems with this approach:
  1. The network output is 27 channels, not 13
     (wasteful of memory)
  2. The cloudy input is passed through the COMPUTE GRAPH
     even though it's not modified
  3. Global variables (shape_n) are fragile
  4. The Lambda function is a workaround for serialization
  5. Any developer reading the code is CONFUSED about why 
     the output has 27 channels!

But it WORKS, and it's the simplest way to get CARL 
working in Keras without modifying the framework.

In PyTorch, this isn't needed because the loss function 
is computed manually, not through a framework-imposed 
signature constraint.
```

---

## 7.8 Visualizing CARL's Behavior

### What CARL "Sees" at Different Locations

Let's visualize how CARL treats different regions of an image:

```
CARL BEHAVIOR ACROSS AN IMAGE
================================

  Image with partial cloud cover:
  
  +--------+--------+--------+
  |        |########|########|
  | Clear  |# Cloud |# Cloud |
  | Forest |# over  |# over  |
  |        |# Forest|# Water |
  +--------+--------+--------+
  | Clear  | Clear  |########|
  | Field  | Urban  |# Cloud |
  |        |        |# over  |
  |        |        |# Urban |
  +--------+--------+--------+

  What each region gets from CARL:

  CLEAR FOREST (top-left):
    Cloud mask M = 0
    Adaptive: |prediction - cloudy_input|
    "Don't change the forest pixels!"
    Skip connection handles this naturally.
    Loss should be very small here.
    
  CLOUD OVER FOREST (top-center):
    Cloud mask M = 1
    Adaptive: |prediction - target|
    "Reconstruct the forest using SAR info!"
    SAR shows: high VH (volume scattering) = forest
    Network must predict green forest spectral values.
    Loss will be moderate (hard task).
    
  CLOUD OVER WATER (top-right):
    Cloud mask M = 1
    Adaptive: |prediction - target|
    "Reconstruct the water!"
    SAR shows: very low VV and VH = smooth water
    Network must predict blue water spectral values.
    Loss should be low (SAR is very informative for water).
    
  CLEAR FIELD (bottom-left):
    Cloud mask M = 0
    Adaptive: |prediction - cloudy_input|
    "Don't change the field pixels!"
    
  CLEAR URBAN (bottom-center):
    Cloud mask M = 0
    Adaptive: |prediction - cloudy_input|
    "Don't change the urban pixels!"
    
  CLOUD OVER URBAN (bottom-right):
    Cloud mask M = 1
    Adaptive: |prediction - target|
    "Reconstruct the buildings!"
    SAR shows: very high VV = buildings (corner reflectors)
    Moderate difficulty.
```

### Gradient Flow Through CARL

Each component of CARL generates gradients that flow back through the network:

```
GRADIENT FLOW IN CARL
======================

Forward:  Input --> Network --> Prediction
                                    |
                              CARL Loss = number
                              
Backward: Gradients flow back:

  For each predicted pixel P_i:
  
  Clear pixel (M=0):
    dCARL/dP = sign(P - C)     +  lambda * sign(P - T)
                ^                        ^
                |                        |
    "Push toward cloudy input"  "Push toward target"
    
    Since C = T for clear pixels:
    = 2 * sign(P - T)
    = Strong signal to PRESERVE the pixel
    
  Cloudy pixel (M=1):
    dCARL/dP = sign(P - T)     +  lambda * sign(P - T)
                ^                        ^
                |                        |
    "Reconstruct correctly"     "Overall quality"
    
    = 2 * sign(P - T)
    = Strong signal to RECONSTRUCT the pixel
    
  BOTH types of pixels get equal gradient magnitude!
  This is BALANCED -- unlike standard MAE where cloudy
  pixels might be drowned out by the majority clear ones.
```

---

## 7.9 The Regularization Term: Why It's Needed

### What Regularization Does

The regularization term `lambda * mean(|prediction - target|)` is applied to 
ALL pixels, not just cloudy ones:

```
WHY THE REGULARIZATION TERM?
==============================

Without regularization (lambda = 0):
  CARL = adaptive_term_only
  
  For clear pixels: loss = |prediction - cloudy_input|
    The network learns: "for clear pixels, just output 
    whatever the input was"
    
  Problem: The network only learns to copy clear pixels.
  It has NO incentive to make clear pixels match the TARGET.
  
  Why does this matter? Because the cloudy input and target 
  are from DIFFERENT dates! There might be small differences:
  - Slightly different sun angle
  - Small changes in vegetation
  - Different atmospheric conditions
  
  Without regularization, the network preserves these 
  differences in clear areas. With regularization, it 
  also tries to make them closer to the target.

With regularization (lambda = 1.0):
  CARL = adaptive_term + 1.0 * regularization_term
  
  Now ALL pixels are also compared to the target.
  This provides a "global quality anchor" ensuring 
  the full image approximates the ground truth.
  
  lambda = 1.0 gives equal weight to both terms.
  The researchers found this works well in practice.
```

### Lambda = 1.0

```
THE LAMBDA PARAMETER
=====================

  In the Keras code:
    cscmae = K.mean(...) + 1.0 * K.mean(...)
                           ^^^
                        lambda = 1.0 (hardcoded)
  
  In the PyTorch code:
    self.lambda_reg = 1.0  # see section 6.6
    self.loss_CARL = self.loss_cloud_adaptive + self.lambda_reg * self.loss_target_reg
    
  Both use lambda = 1.0
  
  What would different lambdas do?
  
  lambda = 0:   Pure adaptive loss (no regularization)
                Clear pixels only compared to input
                
  lambda = 0.5: Mild regularization
                Adaptive term dominates
                
  lambda = 1.0: BALANCED (used in the paper)
                Equal weight to adaptive and regularization
                
  lambda = 5.0: Strong regularization
                Global reconstruction dominates
                Almost like standard MAE with extra adaptive help
                
  lambda = infinity: Pure standard MAE
                     Adaptive term becomes negligible
```

---

## 7.10 The Cloud Mask in CARL: Where It Comes From

### Tracing the Cloud Mask Through the System

The cloud mask is central to CARL. Let's trace its complete journey:

```
CLOUD MASK JOURNEY
===================

Step 1: GENERATION (in DataGenerator, Part 6)
  - From RAW cloudy optical data (before normalization)
  - Using spectral thresholds (blue, aerosol, cirrus bands)
  - get_cloud_cloudshadow_mask(data_image, threshold=0.2)
  
Step 2: BINARIZATION
  cloud_mask[cloud_mask != 0] = 1
  Values: 0 = clear, 1 = cloud or shadow
  
Step 3: APPENDING TO TARGET
  output = [13 target bands | 1 cloud mask band]
  Shape: [batch, 14, 128, 128]
  This becomes y_true in the loss function
  
Step 4: EXTRACTION IN CARL
  cloud_cloudshadow_mask = y_true[:, -1:, :, :]
  clearmask = 1 - cloud_cloudshadow_mask
  
Step 5: WEIGHTING IN CARL
  Multiplied element-wise with error terms
  
  Pixel-by-pixel:
  +-----+-----+-----+-----+
  | 0   | 0   | 1   | 1   |  <-- cloud mask
  | clear|clear|cloud|cloud|
  +-----+-----+-----+-----+
  | 0.02| 0.01| 0.30| 0.25|  <-- |pred - target|
  +-----+-----+-----+-----+
  
  M * |pred-target|:
  | 0.00| 0.00| 0.30| 0.25|  <-- only cloudy errors
  
  (1-M) * |pred-input|:
  | 0.02| 0.01| 0.00| 0.00|  <-- only clear errors
  
  Sum:
  | 0.02| 0.01| 0.30| 0.25|  <-- combined adaptive term
```

### The Cloud Threshold

The cloud detection uses a threshold of 0.2:

```
CLOUD THRESHOLD = 0.2
======================

  The cloud detection algorithm produces a continuous 
  score from 0.0 to 1.0 for each pixel:
  
  0.0 = definitely clear
  0.5 = uncertain
  1.0 = definitely cloud
  
  With threshold = 0.2:
    score >= 0.2 --> classified as CLOUD (M=1)
    score <  0.2 --> classified as CLEAR (M=0)
    
  This is a CONSERVATIVE threshold:
  - Many pixels classified as cloudy
  - Very few clouds missed
  - Some clear pixels wrongly marked as cloud
  
  Why conservative?
    It's better to treat a clear pixel as cloudy 
    (CARL compares to target -- still correct) 
    than to treat a cloudy pixel as clear 
    (CARL compares to input -- which is wrong/white!)
    
  If a cloudy pixel is misclassified as clear:
    Loss = |prediction - cloud| = HUGE and WRONG!
    The network would try to make its prediction 
    look like a white cloud = disaster!
```

---

## 7.11 Understanding the y_pred Output Structure

### The Network Output Is Not What You'd Expect

In most neural networks, `y_pred` contains only the prediction. In DSen2-CR, 
`y_pred` is a carefully constructed tensor with multiple purposes:

```
y_pred STRUCTURE (27 channels)
================================

  Index:   Content:              Purpose:
  ------   --------              --------
  0        Prediction Band 1     The actual output
  1        Prediction Band 2         |
  2        Prediction Band 3         |
  3        Prediction Band 4         |
  4        Prediction Band 5         |
  5        Prediction Band 6         |
  6        Prediction Band 7         |
  7        Prediction Band 8         |
  8        Prediction Band 9         |
  9        Prediction Band 10        |
  10       Prediction Band 11        |
  11       Prediction Band 12        |
  12       Prediction Band 13        v
  ---------split-----------
  13       Cloudy Input Band 1   "Smuggled" for CARL
  14       Cloudy Input Band 2       |
  15       Cloudy Input Band 3       |
  16       Cloudy Input Band 4       |
  17       Cloudy Input Band 5       |
  18       Cloudy Input Band 6       |
  19       Cloudy Input Band 7       |
  20       Cloudy Input Band 8       |
  21       Cloudy Input Band 9       |
  22       Cloudy Input Band 10      |
  23       Cloudy Input Band 11      |
  24       Cloudy Input Band 12      |
  25       Cloudy Input Band 13      v
  ---------split-----------
  26       Zeros                 Placeholder

  How CARL accesses them:
    predicted    = y_pred[:, 0:13, :, :]    = channels 0-12
    input_cloudy = y_pred[:, -14:-1, :, :]  = channels 13-25
    (zeros        = y_pred[:, -1:, :, :]    = channel 26, unused)
```

### The y_true Structure

```
y_true STRUCTURE (14 channels)
================================

  Index:   Content:              Purpose:
  ------   --------              --------
  0        Target Band 1        Cloud-free ground truth
  1        Target Band 2             |
  2        Target Band 3             |
  ...      ...                       |
  12       Target Band 13            v
  ---------split-----------
  13       Cloud Mask            Guides CARL weighting

  How CARL accesses them:
    target     = y_true[:, 0:13, :, :]   = channels 0-12
    cloud_mask = y_true[:, -1:, :, :]    = channel 13
```

---

## 7.12 CARL in PyTorch: A Cleaner Implementation

### The PyTorch Version

The PyTorch implementation is simpler because it doesn't need the "hacky trick":

```python
# From dsen2cr_pytorch_model.py, optimize_parameters():

def optimize_parameters(self):
    self.forward()
    self.set_requires_grad([self.netResNet], True)
    self.optimizer.zero_grad()

    N_tot = self.cloud_free.shape.numel()  # total pixels

    # Cloud-adaptive term
    self.loss_cloud_adaptive = torch.norm(
        self.cloud_mask     * (self.declouded - self.cloud_free) +   # cloudy
        (1-self.cloud_mask) * (self.declouded - self.cloudy), 1      # clear
    ) / N_tot

    # Regularization term  
    self.loss_target_reg = torch.norm(
        self.declouded - self.cloud_free, 1
    ) / N_tot

    # CARL = adaptive + lambda * regularization
    self.loss_CARL = self.loss_cloud_adaptive + self.lambda_reg * self.loss_target_reg
    
    # Gradient clipping for stability
    torch.nn.utils.clip_grad_norm_(self.netResNet.parameters(), 5.)
    
    # Backpropagation
    self.loss_CARL.backward()
    self.optimizer.step()
```

### Comparing Keras and PyTorch

```
KERAS vs PYTORCH CARL COMPARISON
==================================

                    Keras                    PyTorch
                    -----                    -------
Input access:       Smuggled in y_pred       Direct variable access
                    (hacky trick)            (self.cloudy)

Cloud mask:         From y_true[:, -1:]      Direct (self.cloud_mask)

Mean computation:   K.mean()                 torch.norm(..., 1)/N_tot
                    (auto-averages all)      (L1 norm / total elements)

Lambda:             Hardcoded 1.0            self.lambda_reg = 1.0

Gradient clipping:  Not in loss code         clip_grad_norm_(5.0)
                    (may be in callbacks)

Overall:            More complex but         Cleaner, more readable
                    works within Keras       Takes advantage of PyTorch
                    framework constraints    flexibility

Mathematical result: IDENTICAL               IDENTICAL
```

### Why torch.norm(x, 1) / N_tot Equals K.mean(K.abs(x))

```
MATHEMATICAL EQUIVALENCE
==========================

  torch.norm(x, 1) = sum of absolute values of ALL elements
                    = SUM |x_i|
                    
  torch.norm(x, 1) / N_tot = SUM |x_i| / N
                            = MEAN(|x_i|)
                            = K.mean(K.abs(x))
                            
  They're the SAME operation written differently!
  
  Example:
    x = [[0.2, -0.1], [0.3, -0.5]]
    
    torch.norm(x, 1) = 0.2 + 0.1 + 0.3 + 0.5 = 1.1
    N_tot = 4
    torch.norm(x, 1) / N_tot = 1.1 / 4 = 0.275
    
    K.mean(K.abs(x)) = mean(0.2, 0.1, 0.3, 0.5)
                      = 1.1 / 4 = 0.275  (same!)
```

---

## 7.13 Additional Metrics: What the Code Monitors

### Beyond CARL: Monitoring Metrics

While CARL is the loss that drives training, the code monitors several 
additional metrics to track performance. These don't affect training but help 
researchers understand what's happening:

```
MONITORED METRICS IN DSen2-CR
===============================

From dsen2cr_main.py:

metrics = [
    carl_error,                          # CARL itself
    cloud_mean_absolute_error,           # MAE (full image)
    cloud_mean_squared_error,            # MSE (full image)
    cloud_mean_sam,                      # SAM (full image)
    cloud_mean_absolute_error_clear,     # MAE (clear only)
    cloud_psnr,                          # PSNR (full image)
    cloud_root_mean_squared_error,       # RMSE (full)
    cloud_bandwise_root_mean_squared_error,  # RMSE per band
    cloud_mean_absolute_error_covered,   # MAE (cloudy only)
    cloud_ssim,                          # SSIM (full image)
    cloud_mean_sam_covered,              # SAM (cloudy only)
    cloud_mean_sam_clear                 # SAM (clear only)
]

These tell the researchers:
  - Is CARL going down? (overall training progress)
  - Is MAE on cloudy areas improving? (cloud reconstruction)
  - Is MAE on clear areas staying low? (not damaging clear)
  - Is SSIM high? (structural similarity preserved)
  - Is SAM low? (spectral accuracy good)
  - Is PSNR increasing? (signal quality improving)
```

### Split Metrics: Clear vs Cloudy

Several metrics are split into "clear" and "covered" (cloudy) versions:

```
CLEAR vs COVERED METRICS
==========================

cloud_mean_absolute_error:
  Computes MAE over the ENTIRE image (all pixels)
  
cloud_mean_absolute_error_clear:
  Computes MAE over CLEAR pixels only
  But with a twist: compares prediction to CLOUDY INPUT!
  (Same logic as CARL's clear term)
  
cloud_mean_absolute_error_covered:
  Computes MAE over CLOUDY pixels only
  Compares prediction to TARGET
  (Same logic as CARL's cloudy term)

This split lets researchers see:
  "MAE_clear = 0.01, MAE_covered = 0.15"
  --> Network is great at preserving clear areas
      but still working on cloud reconstruction
      
  "MAE_clear = 0.02, MAE_covered = 0.08"
  --> Both improving, network learning well
```

### The Clear Area Metrics: A Subtle Detail

Look carefully at how `cloud_mean_absolute_error_clear` works:

```python
def cloud_mean_absolute_error_clear(y_true, y_pred):
    """Computes the MAE over the clear image parts."""
    clearmask = K.ones_like(y_true[:, -1:, :, :]) - y_true[:, -1:, :, :]
    predicted = y_pred[:, 0:13, :, :]
    input_cloudy = y_pred[:, -14:-1, :, :]  # <-- Uses CLOUDY INPUT!

    if K.sum(clearmask) == 0:
        return 0.0

    clti = clearmask * K.abs(predicted - input_cloudy)
    clti = K.sum(clti) / (K.sum(clearmask) * 13)

    return clti
```

```
SUBTLE DETAIL IN CLEAR MAE
============================

Notice: For clear pixels, it compares prediction to 
CLOUDY INPUT (input_cloudy), NOT to target!

Why?
  For clear pixels, the cloudy input IS the ground truth
  (no cloud = data is perfect as-is).
  
  By comparing to input, this metric measures:
  "How much did the network CHANGE clear pixels?"
  
  Ideally this should be ZERO -- the long skip connection 
  passes clear pixels through unchanged.
  
  If this metric is high, something is wrong:
  the network is introducing artifacts in clear areas!

Also notice: K.sum(clti) / (K.sum(clearmask) * 13)
  
  Division by K.sum(clearmask) * 13 normalizes by the  
  ACTUAL number of clear pixel values (not all pixels).
  
  If half the image is cloudy:
    Standard mean would be over all pixels (many zeros)
    This mean is only over clear pixels (non-zero values)
    --> More accurate measure of clear area quality
```

---

## 7.14 SSIM: Structural Similarity

### Beyond Pixel Differences

MAE and MSE measure pixel-by-pixel differences. But humans perceive image 
quality based on **structure**, not individual pixels. SSIM captures this:

```
SSIM: STRUCTURAL SIMILARITY INDEX
====================================

SSIM considers three things:
  1. LUMINANCE: Are the average brightnesses similar?
  2. CONTRAST: Are the contrast levels similar?
  3. STRUCTURE: Are the patterns similar?

SSIM range: [-1, 1]
  1.0  = identical images
  0.0  = no structural similarity
  -1.0 = inverse structure (theoretical)

Example:
  Image A                   Image B (slightly blurred)
  +--+--+                   +--+--+
  |##|  |                   |# |. |
  +--+--+                   +--+--+
  |  |##|                   |. |# |
  +--+--+                   +--+--+
  
  MAE might be moderate (pixels shifted slightly)
  SSIM is STILL HIGH (same pattern: diagonal blocks!)
  
  SSIM agrees with human perception:
  "These images look almost the same"
  
  MAE might disagree:
  "These images have measurable pixel differences"
```

### SSIM in the Code

```python
def cloud_ssim(y_true, y_pred):
    """Computes the SSIM over the full image."""
    y_true = y_true[:, 0:13, :, :]
    y_pred = y_pred[:, 0:13, :, :]

    y_true *= 2000    # De-normalize back to [0, 10000]
    y_pred *= 2000    # De-normalize back to [0, 10000]

    y_true = tf.transpose(y_true, [0, 2, 3, 1])  # channels_first to channels_last
    y_pred = tf.transpose(y_pred, [0, 2, 3, 1])  # TF's ssim needs channels_last

    ssim = tf.image.ssim(y_true, y_pred, max_val=10000.0)
    ssim = tf.reduce_mean(ssim)

    return ssim
```

```
SSIM CODE BREAKDOWN
====================

Step 1: Extract 13 bands (ignore cloud mask and extras)
Step 2: De-normalize (* 2000) back to original scale
        SSIM calculation needs absolute values, not 
        normalized ones, for meaningful comparison
Step 3: Transpose from (B, C, H, W) to (B, H, W, C)
        TensorFlow's tf.image.ssim expects channels_last
Step 4: Compute SSIM with max_val=10000
        max_val tells SSIM the dynamic range of values
Step 5: Average SSIM across batch

Note: SSIM is a MONITORING metric, not the training loss.
It's computed during training to track progress but its 
gradients don't update the weights.
```

---

## 7.15 SAM: Spectral Angle Mapper

### What SAM Measures

SAM measures the angle between two spectral signatures, treating each pixel's 
bands as a vector:

```
SAM: SPECTRAL ANGLE MAPPER
============================

Each pixel has 13 band values = a 13-dimensional vector.
SAM measures the ANGLE between two such vectors.

Think of it in 2D first (2 bands):

  Band 2
  ^
  |     / Predicted pixel (0.8, 1.2)
  |    / 
  |   /  angle = SAM
  |  /__/
  | /     Target pixel (0.5, 0.9)
  |/  
  +-----------> Band 1

  Small angle = spectra are similar (same "color")
  Large angle = spectra are different (different "color")
  
  KEY PROPERTY: SAM is independent of BRIGHTNESS!
  
  Predicted = (0.8, 1.2) and Target = (0.4, 0.6)
  These point in the SAME direction (same ratio 2:3)
  SAM = 0 even though magnitudes differ!
  
  This makes SAM useful for measuring COLOR accuracy 
  separately from BRIGHTNESS accuracy.
```

### SAM Formula and Code

```python
def get_sam(y_true, y_predict):
    """Computes the SAM array."""
    # Dot product of true and predicted
    mat = tf.multiply(y_true, y_predict)
    mat = tf.reduce_sum(mat, 1)  # sum across bands
    
    # Divide by magnitude of true
    mat = tf.div(mat, K.sqrt(tf.reduce_sum(
        tf.multiply(y_true, y_true), 1)))
    
    # Divide by magnitude of predicted
    mat = tf.div(mat, K.sqrt(tf.reduce_sum(
        tf.multiply(y_predict, y_predict), 1)))
    
    # Arccos gives the angle
    mat = tf.acos(K.clip(mat, -1, 1))
    
    return mat
```

```
SAM FORMULA DECODED
====================

         true . predicted
cos(a) = ----------------
          |true| * |predicted|

SAM = arccos(cos(a))

Step 1: Dot product = sum(true_i * pred_i) across 13 bands
Step 2: |true| = sqrt(sum(true_i^2)) across 13 bands
Step 3: |predicted| = sqrt(sum(pred_i^2)) across 13 bands
Step 4: cos(angle) = dot_product / (|true| * |pred|)
Step 5: angle = arccos(cos(angle))

K.clip(mat, -1, 1) prevents numerical errors:
  arccos is only defined for [-1, 1]
  Floating point might produce 1.0000001
  clip ensures we stay in valid range

Example with 3 bands:
  true = [0.5, 0.9, 0.3]
  pred = [0.6, 1.0, 0.4]
  
  dot = 0.5*0.6 + 0.9*1.0 + 0.3*0.4 = 0.30 + 0.90 + 0.12 = 1.32
  |true| = sqrt(0.25 + 0.81 + 0.09) = sqrt(1.15) = 1.072
  |pred| = sqrt(0.36 + 1.00 + 0.16) = sqrt(1.52) = 1.233
  cos(a) = 1.32 / (1.072 * 1.233) = 1.32 / 1.322 = 0.9985
  SAM = arccos(0.9985) = 0.055 radians = 3.1 degrees

Small angle --> spectra are very similar (good!)
```

---

## 7.16 PSNR: Peak Signal-to-Noise Ratio

### What PSNR Measures

PSNR is a classic image quality metric from signal processing:

```
PSNR: PEAK SIGNAL-TO-NOISE RATIO
===================================

  Formula:
                        MAX_VALUE
  PSNR = 20 * log10( ------------ )
                        RMSE
  
  Where:
    MAX_VALUE = maximum possible pixel value (10000 for Sentinel-2)
    RMSE = Root Mean Squared Error between prediction and target
    
  Interpretation:
    Higher PSNR = better quality
    PSNR = infinity means perfect reconstruction (RMSE = 0)
    
  Typical ranges:
    > 40 dB:  Excellent (nearly perfect)
    30-40 dB: Good
    20-30 dB: Acceptable
    < 20 dB:  Poor
```

### PSNR in the Code

```python
def cloud_psnr(y_true, y_predict):
    """Computes the PSNR over the full image."""
    y_true *= 2000      # De-normalize
    y_predict *= 2000   # De-normalize
    
    rmse = K.sqrt(K.mean(K.square(
        y_predict[:, 0:13, :, :] - y_true[:, 0:13, :, :])))

    return 20.0 * (K.log(10000.0 / rmse) / K.log(10.0))
```

```
PSNR CODE BREAKDOWN
=====================

Step 1: De-normalize (* 2000) to get real reflectance values
Step 2: Compute RMSE = sqrt(mean((pred - true)^2))
Step 3: PSNR = 20 * log10(10000 / RMSE)

Why K.log(10000/rmse) / K.log(10.0)?
  Because Keras/TF has natural log (ln), not log10.
  log10(x) = ln(x) / ln(10)
  
  So: 20 * log10(10000/rmse) 
    = 20 * ln(10000/rmse) / ln(10)
    = 20 * K.log(10000.0 / rmse) / K.log(10.0)

Example:
  RMSE = 500 (in original scale)
  PSNR = 20 * log10(10000/500) 
       = 20 * log10(20)
       = 20 * 1.301 
       = 26.0 dB
```

---

## 7.17 Bandwise RMSE: Per-Channel Quality

### Why Per-Band?

Some spectral bands might be harder to reconstruct than others. Bandwise RMSE 
reveals this:

```python
def cloud_bandwise_root_mean_squared_error(y_true, y_pred):
    return K.mean(K.sqrt(K.mean(K.square(
        y_pred[:, 0:13, :, :] - y_true[:, 0:13, :, :]), axis=[2, 3])))
```

```
BANDWISE RMSE BREAKDOWN
=========================

Step 1: K.square(pred - true)
  Shape: [batch, 13, 128, 128]
  Squared error for each pixel

Step 2: K.mean(..., axis=[2, 3])
  Average across height and width ONLY (not bands!)
  Shape: [batch, 13]
  MSE for each band separately

Step 3: K.sqrt(...)
  Shape: [batch, 13]
  RMSE for each band

Step 4: K.mean(...)
  Average across batch and bands
  Shape: scalar
  
  This gives EQUAL WEIGHT to each band, unlike standard 
  RMSE which would weight by pixel count.
  
  Why it matters:
  Band 9 (Water Vapor) has very LOW values
  Band 8 (NIR) has HIGH values
  
  Standard RMSE: Band 8 errors dominate
  Bandwise RMSE: Each band contributes equally
```

---

## 7.18 The Complete Loss Landscape

### Relationship Between All Metrics

```
HOW ALL METRICS RELATE
========================

                    CARL (training loss)
                   /          |           \
                  /           |            \
   Cloud-Adaptive        Regularization
   Term                  Term (= MAE to target)
   /        \                  |
  /          \                 |
Clear       Cloudy           MAE
|pred-input| |pred-target|   |pred-target|
                              /     \
                             /       \
                          RMSE      MSE
                          sqrt(MSE) pred-target squared
                            |
                           PSNR
                           20*log10(MAX/RMSE)

  INDEPENDENT METRICS (different math):
  
  SSIM: Structural similarity (luminance + contrast + structure)
  SAM:  Spectral angle (color accuracy independent of brightness)
  
  SUMMARY TABLE:
  Metric    What it measures           Range      Better=
  ------    -----------------          -----      -------
  CARL      Training objective         [0, inf)   Lower
  MAE       Average pixel error        [0, inf)   Lower
  MSE       Average squared error      [0, inf)   Lower
  RMSE      Root of MSE                [0, inf)   Lower
  PSNR      Signal quality (dB)        [0, inf)   Higher
  SSIM      Structural similarity      [-1, 1]    Higher (=1)
  SAM       Spectral angle (radians)   [0, pi]    Lower (=0)
```

---

## 7.19 Why CARL Produces Better Visual Results

### The Visual Quality Argument

```
WHY CARL IMAGES LOOK BETTER
=============================

Standard MAE optimization:
  - Network tries to minimize average pixel error
  - For cloudy regions with uncertainty, the optimal 
    strategy is to predict the MEAN of all possible values
  - This creates BLURRY reconstructions
  - Edges get smoothed, details get lost
  
  Analogy: If you're not sure if a pixel is forest or 
  water, predicting "average of green and blue = cyan" 
  minimizes MAE but looks wrong!

CARL optimization:
  - Adaptive term separates clear/cloudy handling
  - Clear areas: network preserves SHARP input data
    (no blurring because we compare to input directly)
  - Cloudy areas: network gets DOUBLE gradient 
    (from both adaptive and regularization terms)
  - The skip connection handles clear areas effortlessly
  - All network capacity is directed at reconstruction
  
  Result: 
  - Clear areas: CRISP (preserved from input)
  - Cloudy areas: BEST possible reconstruction 
    (all capacity focused here)
  - Boundaries: SMOOTH transition (regularization 
    ensures no sharp edges at cloud borders)
```

### The Boundary Problem

A subtle benefit of CARL is how it handles cloud boundaries:

```
CLOUD BOUNDARY HANDLING
========================

  At the edge of a cloud:
  
  pixel: ... clear  clear  cloud  cloud  cloud ...
  mask:  ...  0      0      1      1      1   ...
  
  The clear pixels right next to the cloud are compared 
  to their input (preserving them).
  The cloudy pixels right next to clear are compared to 
  the target (reconstructing them).
  
  The regularization term bridges both:
  ALL pixels are compared to target, creating a smooth 
  gradient from preserved to reconstructed.
  
  Without regularization, there could be a VISIBLE SEAM 
  at the cloud boundary where the two different comparison 
  targets (input vs target) meet.
  
  With regularization, the transition is smooth because 
  all pixels have a shared component pulling toward the 
  same target.
```

---

## 7.20 Gradient Clipping: Protecting Training Stability

### The Exploding Gradient Problem

Sometimes a batch of unusual training samples causes very large gradients 
that destabilize training:

```
GRADIENT CLIPPING IN PyTorch
==============================

# From dsen2cr_pytorch_model.py:
torch.nn.utils.clip_grad_norm_(self.netResNet.parameters(), 5.)

What this does:
  1. Compute the TOTAL gradient norm across all parameters
     total_norm = sqrt(sum(grad_i^2) for all parameters)
     
  2. If total_norm > 5.0:
     Scale ALL gradients down proportionally:
     grad_i = grad_i * (5.0 / total_norm)
     
  3. If total_norm <= 5.0:
     Do nothing (gradients are fine)

Why clip at 5.0?
  - Allows normal-sized gradients to pass through
  - Prevents catastrophic updates from outlier batches
  - The value 5.0 is a common choice in practice
  
  Without clipping:
    Crazy batch --> huge gradient --> weights change drastically
    --> next predictions are garbage --> training collapses
    
  With clipping:
    Crazy batch --> huge gradient --> clipped to max 5.0
    --> moderate weight update --> training continues safely

The commented-out code shows how to monitor gradient norms:
    total_norm = 0
    for p in self.netResNet.parameters(): 
        param_norm = p.grad.data.norm(2)
        total_norm += param_norm.item() ** 2
    total_norm = total_norm ** (1. / 2)
    print(total_norm)
```

---

## 7.21 Summary: The Complete Loss Picture

### Everything Tied Together

```
COMPLETE LOSS FUNCTION SUMMARY
================================

1. CARL is the TRAINING loss -- it drives weight updates
   
2. CARL has TWO parts:
   a) Cloud-Adaptive: treats clear/cloudy pixels differently
   b) Regularization: ensures overall image quality (lambda=1.0)

3. CARL needs THREE inputs:
   - Prediction (from network output)
   - Cloud-free target (from y_true)
   - Cloudy input (smuggled via hacky trick in Keras)

4. The CLOUD MASK determines which pixels are:
   - Clear (M=0): compared to cloudy input
   - Cloudy (M=1): compared to cloud-free target

5. ADDITIONAL METRICS (MAE, MSE, RMSE, PSNR, SSIM, SAM)
   monitor quality but DON'T drive training

6. Per-region metrics (clear vs covered) show whether 
   the network is preserving clear areas while improving 
   cloud reconstruction

7. CARL works because:
   - Skip connection preserves clear pixels naturally
   - CARL reinforces this (compare to input for clear)
   - All network capacity focuses on cloud removal
   - Regularization prevents boundary artifacts
   - Double gradient on cloudy pixels accelerates learning

Code locations:
  CARL:    tools/image_metrics.py  --> carl_error()
  Trick:   dsen2cr_network.py      --> DSen2CR_model()
  Metrics: tools/image_metrics.py  --> cloud_* functions
  Config:  dsen2cr_main.py         --> loss = carl_error
```

---

## Coming Up in Part 8: The Training Pipeline

In the next part, we'll see how CARL connects to the full training process. 
You will learn:

- The complete training loop from start to finish
- How Nadam optimizer works (Nesterov-accelerated Adam)
- Learning rate selection: why 7e-5 and how it was chosen
- Callbacks: ModelCheckpoint, CSVLogger, TensorBoard
- Multi-GPU training with Keras
- Batch size selection and its effect on training
- The fit_generator pipeline
- Training for 8 epochs: when to stop and why
- How training progress is monitored with the metrics from Part 7

---

*End of Part 7: Loss Functions and CARL --- Teaching the Network What "Good" Means*
