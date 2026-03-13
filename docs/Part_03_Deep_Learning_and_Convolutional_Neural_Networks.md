# DSen2-CR: A Complete Beginner's Guide -- Part 3 of 10

# DEEP LEARNING AND CONVOLUTIONAL NEURAL NETWORKS (CNNs)

---

## Document Series Overview

This is **Part 3** of a 10-part series explaining the research paper:

> *"Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion"*
> -- Meraner, Ebel, Zhu & Schmitt (2020)

### All 10 Parts at a Glance:

| Part | Title | Status |
|------|-------|--------|
| 1 | Foundations: Satellites, Remote Sensing and The Cloud Problem | COMPLETED |
| 2 | Machine Learning Basics: From Zero to Neural Networks | COMPLETED |
| **3** | **Deep Learning and Convolutional Neural Networks (CNNs)** | **THIS DOCUMENT** |
| 4 | Residual Networks: Skip Connections and Why They Work | Coming next |
| 5 | The DSen2-CR Architecture: The Network Design | Coming soon |
| 6 | Data Fusion: Combining SAR and Optical Imagery | Coming soon |
| 7 | Loss Functions and CARL: Teaching the Network What "Good" Means | Coming soon |
| 8 | The Training Pipeline: Data Loading, Augmentation and Optimization | Coming soon |
| 9 | Evaluation Metrics: How We Measure Success | Coming soon |
| 10 | Complete Code Walkthrough: Line-by-Line Explanation | Coming soon |

---

## Table of Contents -- Part 3

1. [Why Regular Neural Networks Fail for Images](#1-why-regular-neural-networks-fail-for-images)
2. [What Is a Convolution? The Core Idea](#2-what-is-a-convolution-the-core-idea)
3. [Convolution Step by Step with Numbers](#3-convolution-step-by-step-with-numbers)
4. [Filters/Kernels -- What Do They Detect?](#4-filterskernels----what-do-they-detect)
5. [Padding -- Keeping the Image Size](#5-padding----keeping-the-image-size)
6. [Stride -- How the Filter Moves](#6-stride----how-the-filter-moves)
7. [Multiple Filters = Multiple Feature Maps](#7-multiple-filters--multiple-feature-maps)
8. [Convolution on Multi-Channel Inputs](#8-convolution-on-multi-channel-inputs)
9. [The Conv2D Layer -- The Building Block of CNNs](#9-the-conv2d-layer----the-building-block-of-cnns)
10. [Feature Maps -- What the Network "Sees"](#10-feature-maps----what-the-network-sees)
11. [Pooling Layers -- Shrinking the Image](#11-pooling-layers----shrinking-the-image)
12. [The Full CNN Architecture](#12-the-full-cnn-architecture)
13. [How CNNs Learn Hierarchical Features](#13-how-cnns-learn-hierarchical-features)
14. [Parameter Efficiency -- Why CNNs Beat Regular Networks](#14-parameter-efficiency----why-cnns-beat-regular-networks)
15. [Batch Normalization](#15-batch-normalization)
16. [1x1 Convolutions -- Changing Channel Depth](#16-1x1-convolutions----changing-channel-depth)
17. [Transposed Convolutions -- Making Images Bigger](#17-transposed-convolutions----making-images-bigger)
18. [CNNs for Satellite Images -- Why They Are Perfect](#18-cnns-for-satellite-images----why-they-are-perfect)
19. [Connecting to DSen2-CR -- Preview of the Architecture](#19-connecting-to-dsen2-cr----preview-of-the-architecture)
20. [Key Terminology Glossary](#20-key-terminology-glossary)
21. [What Is Coming in Part 4](#21-what-is-coming-in-part-4)

---

## 1. Why Regular Neural Networks Fail for Images

In Part 2, we learned about "fully connected" neural networks where every neuron connects to every neuron in the next layer. These have serious problems with images.

### Problem 1: Way Too Many Parameters

```
    Consider a small 256 x 256 pixel image with 13 bands (Sentinel-2):
    
    Total input values = 256 x 256 x 13 = 851,968 numbers
    
    If the first hidden layer has 256 neurons (fully connected):
    
    Parameters = 851,968 x 256 = 218,103,808 weights
                                 (218 MILLION!)
    
    That is just ONE layer! The network would be
    impossibly large, slow, and would overfit horribly.
    
    
    Compare with a CNN:
    
    A 3x3 convolutional filter on 13 input channels:
    Parameters = 3 x 3 x 13 = 117 weights per filter
    256 filters = 117 x 256 = 29,952 weights
    
    That is 7,000 times fewer parameters!
```

### Problem 2: No Understanding of Spatial Structure

```
    In a fully connected network:
    
    Pixel at position (0,0) and pixel at position (255,255)
    are treated the same way -- no concept of "nearby" pixels.
    
    But in images, NEARBY pixels are strongly related:
    
    +-------+-------+-------+
    | grass | grass | grass  |   <-- These 3 pixels are related
    +-------+-------+-------+       (they are all part of the
    | grass | HOUSE | road  |        same ground area)
    +-------+-------+-------+
    | tree  | road  | road  |
    +-------+-------+-------+
    
    A CNN exploits this spatial structure by looking at
    small LOCAL patches of pixels at a time.
```

### Problem 3: Not Translation Invariant

```
    FULLY CONNECTED:
    
    A house at position (10,10) and a house at position (200,200)
    are seen as completely different things!
    The network has to learn SEPARATELY what a house looks like
    at every possible position.
    
    CNN:
    
    A house is a house, no matter where it appears in the image!
    The same filter slides across the entire image, detecting
    houses (or edges, or textures) everywhere.
```

### The Solution: Convolutional Neural Networks

```
    CNNs solve all three problems by:
    
    1. PARAMETER SHARING:  The same small filter is used across
                           the entire image (far fewer parameters)
    
    2. LOCAL CONNECTIVITY:  Each neuron only looks at a small
                            patch of nearby pixels (spatial awareness)
    
    3. TRANSLATION INVARIANCE: The same pattern is detected
                                regardless of where it appears
```

---

## 2. What Is a Convolution? The Core Idea

### The Intuition

A **convolution** is like sliding a small magnifying glass across an image, asking "does this small pattern exist here?" at every position.

```
    THE CONVOLUTION OPERATION:
    
    You have:
    1. An INPUT IMAGE (a grid of numbers)
    2. A small FILTER/KERNEL (a tiny grid of numbers, e.g., 3x3)
    
    What you do:
    1. Place the filter on the top-left corner of the image
    2. Multiply each filter value by the corresponding image value
    3. Add up all the products --> this gives ONE output number
    4. Slide the filter one position to the right and repeat
    5. When you reach the right edge, move down one row and start again
    6. Continue until you have covered the entire image
    
    The result is a new grid of numbers called a FEATURE MAP.
    
    
    Visual:
    
    INPUT IMAGE (5x5):           FILTER (3x3):
    +---+---+---+---+---+       +---+---+---+
    | 1 | 2 | 3 | 0 | 1 |       | 1 | 0 | 1 |
    +---+---+---+---+---+       +---+---+---+
    | 0 | 1 | 2 | 3 | 1 |       | 0 | 1 | 0 |
    +---+---+---+---+---+       +---+---+---+
    | 1 | 0 | 1 | 0 | 2 |       | 1 | 0 | 1 |
    +---+---+---+---+---+       +---+---+---+
    | 2 | 1 | 0 | 1 | 1 |
    +---+---+---+---+---+       Slide this across the image!
    | 1 | 0 | 2 | 1 | 0 |
    +---+---+---+---+---+
    
    
    OUTPUT (FEATURE MAP):
    One number for each position where the filter fits.
```

---

## 3. Convolution Step by Step with Numbers

Let's work through a complete example:

```
    INPUT IMAGE (5x5):               FILTER (3x3):
    +----+----+----+----+----+       +----+----+----+
    |  1 |  2 |  3 |  0 |  1 |       |  1 |  0 | -1 |
    +----+----+----+----+----+       +----+----+----+
    |  0 |  1 |  2 |  3 |  1 |       |  1 |  0 | -1 |
    +----+----+----+----+----+       +----+----+----+
    |  1 |  0 |  1 |  0 |  2 |       |  1 |  0 | -1 |
    +----+----+----+----+----+       +----+----+----+
    |  2 |  1 |  0 |  1 |  1 |
    +----+----+----+----+----+       This filter detects
    |  1 |  0 |  2 |  1 |  0 |       VERTICAL EDGES!
    +----+----+----+----+----+
```

### Position 1: Top-Left Corner

```
    Overlay the filter on the top-left 3x3 region:
    
    Image patch:        Filter:           Element-wise multiply:
    +----+----+----+    +----+----+----+   +-----+-----+-----+
    |  1 |  2 |  3 |    |  1 |  0 | -1 |   | 1*1 | 2*0 |3*-1 |
    +----+----+----+    +----+----+----+   +-----+-----+-----+
    |  0 |  1 |  2 |  x |  1 |  0 | -1 | = | 0*1 | 1*0 |2*-1 |
    +----+----+----+    +----+----+----+   +-----+-----+-----+
    |  1 |  0 |  1 |    |  1 |  0 | -1 |   | 1*1 | 0*0 |1*-1 |
    +----+----+----+    +----+----+----+   +-----+-----+-----+
    
    Products:
    +-----+-----+-----+
    |  1  |  0  | -3  |
    +-----+-----+-----+
    |  0  |  0  | -2  |
    +-----+-----+-----+
    |  1  |  0  | -1  |
    +-----+-----+-----+
    
    Sum = 1 + 0 + (-3) + 0 + 0 + (-2) + 1 + 0 + (-1) = -4
    
    OUTPUT at position (0,0) = -4
```

### Position 2: Slide Right by 1

```
    Image patch (columns 1-3):  Filter:           
    +----+----+----+            +----+----+----+   
    |  2 |  3 |  0 |            |  1 |  0 | -1 |   
    +----+----+----+            +----+----+----+   
    |  1 |  2 |  3 |     x      |  1 |  0 | -1 |  
    +----+----+----+            +----+----+----+   
    |  0 |  1 |  0 |            |  1 |  0 | -1 |   
    +----+----+----+            +----+----+----+   
    
    Sum = (2*1)+(3*0)+(0*-1) + (1*1)+(2*0)+(3*-1) + (0*1)+(1*0)+(0*-1)
        = 2 + 0 + 0 + 1 + 0 + (-3) + 0 + 0 + 0
        = 0
    
    OUTPUT at position (0,1) = 0
```

### Position 3: Continue sliding...

```
    Image patch (columns 2-4):
    +----+----+----+
    |  3 |  0 |  1 |
    +----+----+----+
    |  2 |  3 |  1 |     x  same filter
    +----+----+----+
    |  1 |  0 |  2 |
    +----+----+----+
    
    Sum = (3*1)+(0*0)+(1*-1) + (2*1)+(3*0)+(1*-1) + (1*1)+(0*0)+(2*-1)
        = 3 + 0 + (-1) + 2 + 0 + (-1) + 1 + 0 + (-2)
        = 2
    
    OUTPUT at position (0,2) = 2
```

### The Complete Output (Feature Map)

```
    After sliding the filter across all 9 valid positions:
    
    OUTPUT FEATURE MAP (3x3):
    +----+----+----+
    | -4 |  0 |  2 |
    +----+----+----+
    | -2 | -2 |  2 |
    +----+----+----+
    |  0 | -2 |  0 |
    +----+----+----+
    
    Notice: The output is SMALLER than the input!
    Input was 5x5, output is 3x3.
    (5 - 3 + 1 = 3 in each dimension)
    
    This is because the 3x3 filter cannot go beyond the edges.
    Solution: PADDING (see Section 5)
```

---

## 4. Filters/Kernels -- What Do They Detect?

The magic of CNNs is that different filters detect different features. Here are some classic examples:

### Edge Detection Filters

```
    VERTICAL EDGE DETECTOR:         HORIZONTAL EDGE DETECTOR:
    +----+----+----+                +----+----+----+
    |  1 |  0 | -1 |                |  1 |  1 |  1 |
    +----+----+----+                +----+----+----+
    |  1 |  0 | -1 |                |  0 |  0 |  0 |
    +----+----+----+                +----+----+----+
    |  1 |  0 | -1 |                | -1 | -1 | -1 |
    +----+----+----+                +----+----+----+
    
    Detects where the image          Detects where the image
    changes from light to dark       changes from light to dark
    horizontally (= vertical edge)   vertically (= horizontal edge)
    
    
    Example - applying vertical edge detector:
    
    INPUT (a vertical edge):         OUTPUT:
    +---+---+---+---+---+           +---+---+---+
    | 0 | 0 | 5 | 5 | 5 |           | 0 |15 | 0 |
    +---+---+---+---+---+           +---+---+---+
    | 0 | 0 | 5 | 5 | 5 |    -->    | 0 |15 | 0 |  Strong response
    +---+---+---+---+---+           +---+---+---+     at the edge!
    | 0 | 0 | 5 | 5 | 5 |           | 0 |15 | 0 |
    +---+---+---+---+---+           +---+---+---+
    
    The filter gives a STRONG response (15) exactly where
    the vertical edge is, and zero everywhere else!
```

### Other Common Filters

```
    BLUR (AVERAGING) FILTER:        SHARPEN FILTER:
    +-----+-----+-----+            +----+----+----+
    | 1/9 | 1/9 | 1/9 |            |  0 | -1 |  0 |
    +-----+-----+-----+            +----+----+----+
    | 1/9 | 1/9 | 1/9 |            | -1 |  5 | -1 |
    +-----+-----+-----+            +----+----+----+
    | 1/9 | 1/9 | 1/9 |            |  0 | -1 |  0 |
    +-----+-----+-----+            +----+----+----+
    
    Averages nearby pixels           Enhances differences
    (smooths the image)              (makes edges sharper)
    
    
    DIAGONAL EDGE DETECTOR:         EMBOSS FILTER:
    +----+----+----+                +----+----+----+
    |  1 |  0 |  0 |                | -2 | -1 |  0 |
    +----+----+----+                +----+----+----+
    |  0 |  0 |  0 |                | -1 |  1 |  1 |
    +----+----+----+                +----+----+----+
    |  0 |  0 | -1 |                |  0 |  1 |  2 |
    +----+----+----+                +----+----+----+
```

### The Key Insight: CNNs LEARN Their Filters

```
    In traditional image processing:
        You DESIGN the filters manually (Sobel, Gaussian, etc.)
    
    In CNNs:
        The network LEARNS the best filters automatically!
        The filter values are the WEIGHTS that get updated
        during training via backpropagation.
    
    Before training: Filter values are random numbers
                     +------+------+------+
                     | 0.12 |-0.34 | 0.08 |
                     +------+------+------+
                     |-0.21 | 0.56 |-0.15 |
                     +------+------+------+
                     | 0.03 |-0.09 | 0.44 |
                     +------+------+------+
    
    After training:  Filter values have been optimized to
                     detect the most useful features for
                     the specific task (cloud removal)
                     +------+------+------+
                     | 0.85 | 0.02 |-0.79 |
                     +------+------+------+
                     | 0.91 | 0.01 |-0.83 |
                     +------+------+------+
                     | 0.88 | 0.00 |-0.81 |
                     +------+------+------+
                     (This learned to be a vertical edge detector!)
```

---

## 5. Padding -- Keeping the Image Size

### The Problem

Without padding, every convolution shrinks the image:

```
    Input: 256 x 256
    Filter: 3 x 3
    Output: 254 x 254  (lost 2 pixels on each side!)
    
    After 16 convolutional layers:
    Output: 256 - 2*16 = 224 x 224  (lost 32 pixels!)
    
    For deep networks, the image would shrink to nothing!
```

### The Solution: "Same" Padding

Add extra pixels (usually zeros) around the border of the image:

```
    ORIGINAL IMAGE (5x5):           WITH ZERO PADDING (7x7):
    +---+---+---+---+---+           +---+---+---+---+---+---+---+
    | 1 | 2 | 3 | 0 | 1 |           | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
    +---+---+---+---+---+           +---+---+---+---+---+---+---+
    | 0 | 1 | 2 | 3 | 1 |           | 0 | 1 | 2 | 3 | 0 | 1 | 0 |
    +---+---+---+---+---+           +---+---+---+---+---+---+---+
    | 1 | 0 | 1 | 0 | 2 |           | 0 | 0 | 1 | 2 | 3 | 1 | 0 |
    +---+---+---+---+---+           +---+---+---+---+---+---+---+
    | 2 | 1 | 0 | 1 | 1 |           | 0 | 1 | 0 | 1 | 0 | 2 | 0 |
    +---+---+---+---+---+           +---+---+---+---+---+---+---+
    | 1 | 0 | 2 | 1 | 0 |           | 0 | 2 | 1 | 0 | 1 | 1 | 0 |
    +---+---+---+---+---+           +---+---+---+---+---+---+---+
                                     | 0 | 1 | 0 | 2 | 1 | 0 | 0 |
                                     +---+---+---+---+---+---+---+
                                     | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
                                     +---+---+---+---+---+---+---+
    
    Now a 3x3 filter produces a 5x5 output -- SAME SIZE as input!
    
    For a 3x3 filter: pad by 1 pixel on each side
    For a 5x5 filter: pad by 2 pixels on each side
    For a 7x7 filter: pad by 3 pixels on each side
    
    General formula: padding = (filter_size - 1) / 2
```

### In the DSen2-CR Code

```python
    # From dsen2cr_network.py:
    Conv2D(feature_size, (3, 3), padding='same')
    #                            ^^^^^^^^^^^^^^
    #                            "same" padding means the output
    #                            has the SAME spatial size as input!
    
    # This is crucial: the network takes 128x128 input and
    # must produce 128x128 output (same-size cloud removal)
```

---

## 6. Stride -- How the Filter Moves

### What Is Stride?

**Stride** is how many pixels the filter moves between each position.

```
    STRIDE = 1 (default, used in DSen2-CR):
    
    The filter moves 1 pixel at a time.
    Checks EVERY position. No information lost.
    
    Position 1:  Position 2:  Position 3:
    [X X X]      [X X X]      [X X X]
    [X X X]      [X X X]      [X X X]  ... and so on
    [X X X]      [X X X]      [X X X]
    . . . . .    . . . . .    . . . . .
    . . . . .    . . . . .    . . . . .
    
    Output size = same as input (with padding)
    
    
    STRIDE = 2:
    
    The filter SKIPS every other position.
    The output is HALF the size.
    
    Position 1:    Position 2:    (skipped one!)
    [X X X] . .    . . [X X X]
    [X X X] . .    . . [X X X]
    [X X X] . .    . . [X X X]
    . . . . .      . . . . .
    . . . . .      . . . . .
    
    Output size = input_size / 2
    
    Used to DOWNSAMPLE (shrink) images.
    DSen2-CR does NOT use stride > 1 (it keeps full resolution).
```

---

## 7. Multiple Filters = Multiple Feature Maps

### One Filter Detects One Feature

A single filter can only detect one type of pattern (e.g., vertical edges). To detect many different features, we use **many filters**.

```
    INPUT IMAGE                    256 DIFFERENT FILTERS
    (128 x 128)                    
                                   Filter 1:  detects vertical edges
                      +--------->  Filter 2:  detects horizontal edges
                      |            Filter 3:  detects diagonal edges
    +----------+      |            Filter 4:  detects smooth regions
    |          |      |            Filter 5:  detects bright spots
    |  128x128 |------+            ...
    |          |      |            Filter 255: detects some complex pattern
    +----------+      |            Filter 256: detects another pattern
                      |            
                      +--------->  Each filter produces ONE feature map
    
    
    RESULT: 256 FEATURE MAPS (each 128 x 128)
    
    +----------+
    |Feature   |  <-- "Where are the vertical edges?"
    |Map 1     |
    +----------+
    |Feature   |  <-- "Where are the horizontal edges?"
    |Map 2     |
    +----------+
    |  ...     |
    +----------+
    |Feature   |  <-- "Where is pattern 256?"
    |Map 256   |
    +----------+
    
    Stacked together: output shape = (256, 128, 128)
    meaning: 256 channels x 128 height x 128 width
```

### In the DSen2-CR Code

```python
    # From dsen2cr_network.py:
    feature_size = 256  # F value in paper = number of filters
    
    # First convolutional layer:
    x = Conv2D(feature_size, (3, 3), padding='same')(x)
    #          ^^^^^^^^^^^^
    #          256 filters, each 3x3
    #          
    # Input:  (15, 128, 128)   -- 15 channels (13 optical + 2 SAR)
    # Output: (256, 128, 128)  -- 256 feature maps
```

---

## 8. Convolution on Multi-Channel Inputs

Real images have multiple channels. Sentinel-2 has 13 bands, SAR has 2 channels. How does convolution work with multiple channels?

### The Key: Filters Span ALL Input Channels

```
    For a 13-channel input with a 3x3 filter:
    
    The filter is actually 3D: 3 x 3 x 13
    
    
    INPUT: 13 channels, each 128x128
    
    Channel 1:  +--------+
    Channel 2:  |+--------+
    Channel 3:  ||+--------+
    ...         |||  ...   |
    Channel 13: |||        |
                ||+--------+
                |+--------+
                +--------+
    
    
    ONE 3D FILTER: 3 x 3 x 13 = 117 values
    
    Chan 1 slice:  Chan 2 slice:    Chan 13 slice:
    +---+---+---+  +---+---+---+    +---+---+---+
    |   |   |   |  |   |   |   |    |   |   |   |
    +---+---+---+  +---+---+---+    +---+---+---+
    |   |   |   |  |   |   |   | .. |   |   |   |
    +---+---+---+  +---+---+---+    +---+---+---+
    |   |   |   |  |   |   |   |    |   |   |   |
    +---+---+---+  +---+---+---+    +---+---+---+
    
    
    HOW IT WORKS:
    1. In EACH channel, multiply the 3x3 filter slice by the
       corresponding 3x3 image patch
    2. Sum ALL the products across ALL channels
    3. This gives ONE number in the output
    
    Result: ONE 2D feature map (128 x 128)
    
    
    With 256 such 3D filters:
    Input:  (13, 128, 128)   -- 13 channels
    Output: (256, 128, 128)  -- 256 feature maps
    
    Parameters per filter: 3 x 3 x 13 = 117
    Total parameters: 117 x 256 = 29,952  (+ 256 biases = 30,208)
```

### Visual Timeline for DSen2-CR's First Layer

```
    INPUT:
    +----------------------------------+
    | Cloudy Optical: 13 channels      |
    | SAR:             2 channels      |
    | Total:          15 channels      |  shape: (15, 128, 128)
    +----------------------------------+
                    |
                    | Apply 256 filters, each of size (3 x 3 x 15)
                    |
                    v
    +----------------------------------+
    | 256 Feature Maps                 |
    | Each is 128 x 128                |  shape: (256, 128, 128)
    +----------------------------------+
                    |
                    | ReLU activation
                    |
                    v
    +----------------------------------+
    | 256 Activated Feature Maps       |
    | (negative values become 0)       |  shape: (256, 128, 128)
    +----------------------------------+
```

---

## 9. The Conv2D Layer -- The Building Block of CNNs

### What is Conv2D?

`Conv2D` is the standard 2D convolution layer used in virtually all image-processing neural networks. Let's understand every parameter:

```python
    # From dsen2cr_network.py:
    Conv2D(feature_size, (3, 3), kernel_initializer='he_uniform', padding='same')
    
    # Let's break down each parameter:
    
    Conv2D(
        filters=256,                    # Number of filters (= output channels)
        kernel_size=(3, 3),             # Size of each filter (3x3 pixels)
        kernel_initializer='he_uniform', # How to set initial random weights
        padding='same'                  # Pad input so output size = input size
    )
```

### Parameter by Parameter

```
    FILTERS (feature_size = 256):
    How many different features to detect.
    More filters = more features = more expressive network.
    But also more computation and more memory.
    
    256 is a common choice for deep networks.
    
    
    KERNEL SIZE (3, 3):
    The size of the sliding window.
    3x3 is the most common choice because:
    - Small enough to be efficient
    - Large enough to capture local patterns
    - Two 3x3 layers have the same "receptive field" as one 5x5
      but with fewer parameters!
    
    
    KERNEL INITIALIZER ('he_uniform'):
    How to set the initial random values of the filter weights.
    'he_uniform' (also called Kaiming initialization) is designed
    specifically for ReLU activation functions.
    It prevents the signal from becoming too large or too small
    as it passes through many layers.
    
    
    PADDING ('same'):
    As explained in Section 5, ensures output has the same
    spatial dimensions as the input.
    128x128 input --> 128x128 output
```

### Computation Inside Conv2D

```
    For each of the 256 filters:
    
    1. Slide the 3D filter (3 x 3 x input_channels) across the image
    2. At each position: multiply element-wise, sum all products
    3. Add the bias value
    4. Store the result in the output feature map
    
    
    Input:  (C_in,  H, W)     e.g., (15,  128, 128)
    Filter: (C_in,  3, 3)     e.g., (15,  3,   3)
    Output: (C_out, H, W)     e.g., (256, 128, 128)
    
    Where:
    C_in  = number of input channels
    C_out = number of filters
    H, W  = height and width (unchanged due to 'same' padding)
```

---

## 10. Feature Maps -- What the Network "Sees"

### What Are Feature Maps?

After each convolutional layer, the output is a stack of **feature maps**. Each feature map highlights where a particular pattern was detected in the input.

```
    INPUT IMAGE:                AFTER LAYER 1 (256 feature maps):
    
    (satellite photo            Feature Map 1: "Where are edges?"
     of a city)                 +------------------------+
                                | dark   dark   BRIGHT   |  <-- edge found here!
    +------------------+        | dark   dark   BRIGHT   |
    |  field  | city   |  -->   | dark   BRIGHT dark     |
    |  field  | city   |        +------------------------+
    |  river  | road   |
    +------------------+        Feature Map 2: "Where is water?"
                                +------------------------+
                                | dark   dark   dark     |
                                | dark   dark   dark     |
                                | BRIGHT BRIGHT dark     |  <-- water found here!
                                +------------------------+
                                
                                Feature Map 47: "Where are buildings?"
                                +------------------------+
                                | dark   BRIGHT BRIGHT   |  <-- buildings here!
                                | dark   BRIGHT BRIGHT   |
                                | dark   dark   dark     |
                                +------------------------+
                                
                                ... 253 more feature maps ...
```

### Feature Maps in Deeper Layers

```
    Layer 1 feature maps:    Simple features
                             - Edges
                             - Color gradients
                             - Brightness changes
    
    Layer 4 feature maps:    Medium features
                             - Textures (grass, water, concrete)
                             - Corners and junctions
                             - Color patches
    
    Layer 8 feature maps:    Complex features
                             - Object parts (roof shapes, tree crowns)
                             - Spatial relationships
                             - Surface types
    
    Layer 16 feature maps:   Very complex / abstract features
                             - "What should be under this cloud?"
                             - "How does SAR relate to optical here?"
                             - Cloud-removal-specific patterns
```

---

## 11. Pooling Layers -- Shrinking the Image

### What Is Pooling?

Pooling reduces the spatial size of feature maps, keeping the most important information while discarding details.

```
    MAX POOLING (2x2, stride 2):
    
    Take the MAXIMUM value from each 2x2 block:
    
    INPUT (4x4):                    OUTPUT (2x2):
    +----+----+----+----+           +----+----+
    |  1 |  3 |  2 |  1 |           |    |    |
    +----+----+----+----+   -->     |  3 |  5 |  (max of each 2x2 block)
    |  0 |  2 |  5 |  4 |           |    |    |
    +----+----+----+----+           +----+----+
    |  7 |  1 |  3 |  2 |           |    |    |
    +----+----+----+----+   -->     |  7 |  3 |
    |  4 |  6 |  1 |  0 |           |    |    |
    +----+----+----+----+           +----+----+
    
    Image size halved: 4x4 --> 2x2
    
    
    AVERAGE POOLING (2x2, stride 2):
    
    Take the AVERAGE value from each 2x2 block:
    
    Same input --> output would be:
    +------+------+
    | 1.5  | 3.0  |
    +------+------+
    | 4.5  | 1.5  |
    +------+------+
```

### Important: DSen2-CR Does NOT Use Pooling!

```
    TYPICAL CNN (for classification):
    
    Input --> Conv --> Pool --> Conv --> Pool --> Conv --> Fully Connected --> Class
    224x224   224x224  112x112  112x112  56x56   56x56                       "cat"
    
    Image gets SMALLER at each pooling step.
    This is fine for classification (you just need one label).
    
    
    DSen2-CR (for image-to-image translation):
    
    Input --> Conv --> Conv --> Conv --> ... --> Conv --> Output
    128x128   128x128  128x128  128x128         128x128  128x128
    
    Image stays the SAME SIZE throughout!
    
    Why? Because we need to produce an OUTPUT IMAGE that is
    the same size as the input. We can't shrink the image!
    
    This is why DSen2-CR uses padding='same' and stride=1
    everywhere -- to preserve spatial dimensions.
```

---

## 12. The Full CNN Architecture

### A Classification CNN (for context)

```
    INPUT IMAGE
    (3, 224, 224)              First, let's see a typical CNN for understanding:
        |
        v
    [Conv2D 64 filters, 3x3] + ReLU    (64, 224, 224)
    [Conv2D 64 filters, 3x3] + ReLU    (64, 224, 224)
    [MaxPool 2x2]                       (64, 112, 112)  <-- halved
        |
    [Conv2D 128 filters, 3x3] + ReLU   (128, 112, 112)
    [Conv2D 128 filters, 3x3] + ReLU   (128, 112, 112)
    [MaxPool 2x2]                       (128, 56, 56)   <-- halved
        |
    [Conv2D 256 filters, 3x3] + ReLU   (256, 56, 56)
    [Conv2D 256 filters, 3x3] + ReLU   (256, 56, 56)
    [MaxPool 2x2]                       (256, 28, 28)   <-- halved
        |
    [Flatten]                           (200704)
    [Fully Connected 4096] + ReLU       (4096)
    [Fully Connected 1000] + Softmax    (1000)
        |
        v
    OUTPUT: "This is a cat" (class probabilities)
```

### An Image-to-Image CNN (like DSen2-CR)

```
    INPUT IMAGE
    (15, 128, 128)             DSen2-CR keeps the image the SAME SIZE:
        |
        v
    [Conv2D 256 filters, 3x3, same] + ReLU    (256, 128, 128)
        |
    [ResBlock 1: Conv+ReLU+Conv]               (256, 128, 128)
    [ResBlock 2: Conv+ReLU+Conv]               (256, 128, 128)
    [ResBlock 3: Conv+ReLU+Conv]               (256, 128, 128)
        .
        .  (16 residual blocks total)
        .
    [ResBlock 16: Conv+ReLU+Conv]              (256, 128, 128)
        |
    [Conv2D 13 filters, 3x3, same]             (13, 128, 128)
        |
    [Add input optical image (skip connection)] (13, 128, 128)
        |
        v
    OUTPUT: Cloud-free image (13, 128, 128)
    
    
    KEY DIFFERENCE:
    - No pooling layers (image never shrinks)
    - No fully connected layers (would be too many parameters)
    - Output is an IMAGE, not a class label
    - Skip connection adds input back to output (Part 4!)
```

---

## 13. How CNNs Learn Hierarchical Features

One of the most powerful properties of CNNs is that they automatically learn a **hierarchy** of features, from simple to complex.

```
    ================================================================
    LAYER 1: Simple Features (edges, gradients)
    ================================================================
    
    What the learned filters look like:
    
    [- - -]    [| | |]    [/ / /]    [\ \ \]
    [- - -]    [| | |]    [/ / /]    [\ \ \]    (various edge
    [- - -]    [| | |]    [/ / /]    [\ \ \]     orientations)
    
    What the feature maps show:
    Bright where the corresponding edge orientation is found.
    
    
    ================================================================
    LAYER 2-3: Textures and Corners
    ================================================================
    
    Combinations of edges from Layer 1:
    
    +-+         +--+        ----+
    | |         |  |            |     (corners, T-junctions,
    | |         +--+        ----+      simple textures)
    
    
    ================================================================
    LAYER 4-8: Parts and Patterns
    ================================================================
    
    Combinations of textures:
    
    +-------+   ~~~~~~~    /\/\/\
    |       |   ~~~~~~~    \/\/\/    (roof patterns, water ripples,
    | roof  |   (water)    (forest)   vegetation textures)
    +-------+
    
    
    ================================================================
    LAYER 9-16: High-Level Understanding
    ================================================================
    
    Complex combinations:
    
    "This area has urban structure in the SAR data
     and partial visibility in the optical data,
     so the cloud-free image should show buildings
     with specific spectral characteristics"
    
    The deeper layers integrate information from SAR
    and optical data to reconstruct what is under the clouds.
```

### The Receptive Field

Each deeper layer "sees" a larger area of the original image:

```
    RECEPTIVE FIELD = how much of the original image
    one output pixel is influenced by.
    
    Layer 1 (one 3x3 conv):
    Each output pixel is influenced by a 3x3 area of the input.
    
    +---+---+---+
    | x | x | x |
    +---+---+---+
    | x | x | x |  --> one output pixel
    +---+---+---+
    | x | x | x |
    +---+---+---+
    
    
    Layer 2 (two 3x3 convs):
    Each output pixel is influenced by a 5x5 area of the input.
    
    +---+---+---+---+---+
    | x | x | x | x | x |
    +---+---+---+---+---+
    | x | x | x | x | x |
    +---+---+---+---+---+
    | x | x | x | x | x |  --> one output pixel
    +---+---+---+---+---+
    | x | x | x | x | x |
    +---+---+---+---+---+
    | x | x | x | x | x |
    +---+---+---+---+---+
    
    
    Layer N (N 3x3 convs):
    Receptive field = 1 + 2*N pixels wide
    
    For DSen2-CR with 34 convolutional layers:
    Receptive field = 1 + 2*34 = 69 pixels
    
    Each output pixel is influenced by a 69x69 area of the input!
    That is more than half the 128x128 image.
    This means each pixel can use CONTEXT from a large area
    to decide what the cloud-free version should look like.
```

---

## 14. Parameter Efficiency -- Why CNNs Beat Regular Networks

### Side-by-Side Comparison

```
    TASK: Process a 13-channel, 128x128 image
          Output: 13-channel, 128x128 image
    
    
    FULLY CONNECTED NETWORK:
    ========================
    Input size:  13 * 128 * 128 = 212,992 values
    Output size: 13 * 128 * 128 = 212,992 values
    
    One hidden layer with 256 neurons:
    Parameters = 212,992 * 256 + 256 * 212,992 
               = 109,051,904 (109 MILLION per layer!)
    
    
    CONVOLUTIONAL NETWORK:
    ======================
    One Conv2D layer: 256 filters, 3x3, 13 input channels
    Parameters = (3 * 3 * 13) * 256 + 256 (biases)
               = 30,208  (30 THOUSAND per layer!)
    
    
    RATIO: 109,051,904 / 30,208 = 3,610x FEWER parameters!
    
    
    Full DSen2-CR network (all layers):
    Approximately 10 million parameters total
    
    Equivalent fully connected network would need:
    BILLIONS of parameters -- completely impractical!
```

### Why Fewer Parameters Is Better

```
    1. LESS MEMORY:      Fits on a single GPU
    2. FASTER TRAINING:  Fewer multiplications per step
    3. LESS OVERFITTING: Fewer parameters to memorize training data
    4. BETTER GENERALIZATION: Forced to learn general patterns
                               instead of memorizing specific images
```

---

## 15. Batch Normalization

### The Problem: Internal Covariate Shift

As you stack many layers deep, the distribution of values at each layer shifts during training, making it harder for deeper layers to learn.

```
    Without Batch Normalization:
    
    Layer 1 output values:  range [-100, +500]  (too spread out!)
    Layer 5 output values:  range [-0.001, +0.003]  (too tiny!)
    Layer 10 output values: range [-50000, +80000]  (exploding!)
    
    Each layer has to constantly adapt to the changing
    distribution from the previous layer.
```

### The Solution: Normalize After Each Layer

```
    BATCH NORMALIZATION:
    
    For each batch of data, for each channel:
    
    1. Calculate the MEAN of all values in this channel
    2. Calculate the STANDARD DEVIATION
    3. Normalize: (value - mean) / std_dev
    4. Scale and shift: gamma * normalized + beta
       (gamma and beta are learnable parameters)
    
    
    Before BatchNorm:          After BatchNorm:
    
    Values: [-100, 200,        Values: [-1.2, 0.8,
             50, -300,                  0.1, -1.7,
             500, 10]                   1.9, -0.3]
    
    Spread all over            Nicely centered around 0
    the place!                 with reasonable spread
```

### Note on DSen2-CR

```
    The original DSen2-CR network in the paper does NOT use
    Batch Normalization. It was found that for this particular
    task, the network trains well without it.
    
    The 'he_uniform' weight initialization (Kaiming init) 
    helps keep values in reasonable ranges even without BatchNorm.
    
    Some variants of residual networks do use BatchNorm,
    but DSen2-CR keeps it simple.
```

---

## 16. 1x1 Convolutions -- Changing Channel Depth

### What Is a 1x1 Convolution?

It might seem useless to convolve with a 1x1 filter, but it's actually very powerful!

```
    A 1x1 convolution does NOT look at spatial neighbors.
    Instead, it mixes information ACROSS CHANNELS at each pixel.
    
    
    Input: (256, 128, 128) -- 256 feature maps
    
    One 1x1 filter: (256, 1, 1) -- mixes all 256 channels
    
    At EACH pixel position:
    output = w1*ch1 + w2*ch2 + ... + w256*ch256 + bias
    
    This is like a tiny fully-connected network at each pixel,
    combining information from all 256 feature maps.
    
    
    With 13 such filters:
    Input:  (256, 128, 128) -- 256 channels
    Output: (13,  128, 128) -- 13 channels
    
    This is how DSen2-CR converts its internal
    256-channel representation back to 13 optical bands!
```

### In the DSen2-CR Code

```python
    # The LAST convolutional layer in the network:
    x = Conv2D(input_shape[0][0], (3, 3), padding='same')(x)
    #          ^^^^^^^^^^^^^^^^^
    #          = 13 (number of output optical bands)
    
    # This converts (256, 128, 128) --> (13, 128, 128)
    # Reducing from 256 feature maps to 13 band predictions
```

---

## 17. Transposed Convolutions -- Making Images Bigger

### What Are They?

While regular convolutions can shrink images, **transposed convolutions** (also called deconvolutions) can make images bigger.

```
    REGULAR CONVOLUTION (can shrink):
    Input (4x4) --> Conv 3x3, no padding --> Output (2x2)
    
    TRANSPOSED CONVOLUTION (can enlarge):
    Input (2x2) --> TransConv 3x3, stride 2 --> Output (4x4)
```

### Not Used in DSen2-CR

```
    DSen2-CR does NOT use transposed convolutions because:
    
    - The input and output are the SAME size (128x128)
    - There is no encoder-decoder structure
    - All layers use padding='same' to maintain dimensions
    
    Some other cloud removal networks (like U-Net based ones)
    DO use transposed convolutions in their decoder part.
    
    We mention this only so you understand the concept
    if you encounter it in related papers.
```

---

## 18. CNNs for Satellite Images -- Why They Are Perfect

### Satellite Images Have Special Properties

```
    PROPERTY 1: LOCAL PATTERNS MATTER
    ==================================
    A pixel's meaning depends on its neighbors.
    A bright pixel next to dark pixels = edge.
    CNNs detect local patterns with their sliding filters!
    
    
    PROPERTY 2: PATTERNS REPEAT ACROSS THE IMAGE
    =============================================
    Forests look similar whether in the top-left or bottom-right.
    Water has the same characteristics everywhere.
    CNN weight sharing handles this naturally!
    
    
    PROPERTY 3: MULTIPLE SPECTRAL CHANNELS
    =======================================
    Sentinel-2 has 13 bands -- not just RGB.
    CNNs handle multi-channel input seamlessly with 3D filters.
    
    
    PROPERTY 4: LARGE IMAGES
    ========================
    Satellite images can be huge (10000 x 10000 pixels).
    CNNs are efficient enough to process them
    (by tiling into smaller patches like 128x128).
    
    
    PROPERTY 5: GROUND TRUTH AVAILABLE
    ===================================
    We can get cloud-free images of the same area from
    different dates -- perfect for supervised learning!
```

### How DSen2-CR Uses CNNs

```
    The DSen2-CR approach:
    
    1. TILE the full satellite image into 256x256 patches
       (or 128x128 crops during training)
    
    2. STACK optical (13 bands) and SAR (2 channels) = 15 input channels
    
    3. PROCESS through 16 residual blocks of convolutions
       - Every layer uses 3x3 filters with 256 feature maps
       - Spatial size stays at 128x128 throughout
       - ReLU activation after each convolution
    
    4. OUTPUT 13-channel prediction (same as input optical)
    
    5. ADD the input optical image back (skip connection)
       - The network only needs to learn the DIFFERENCE
       - This makes learning much easier (explains in Part 4!)
    
    6. REASSEMBLE all patches into the full image
```

---

## 19. Connecting to DSen2-CR -- Preview of the Architecture

Here is the complete high-level architecture, showing how everything from this chapter fits together:

```
    ================================================================
    DSen2-CR NETWORK ARCHITECTURE
    ================================================================
    
    INPUTS:
    +----------------------+    +----------------------+
    | Cloudy Sentinel-2    |    | Sentinel-1 SAR       |
    | 13 channels          |    | 2 channels (VV, VH)  |
    | 128 x 128 pixels     |    | 128 x 128 pixels     |
    +----------+-----------+    +----------+-----------+
               |                           |
               +-------------+-------------+
                             |
                    [Concatenate along channel axis]
                             |
                    (15 channels, 128, 128)
                             |
              +--------------v--------------+
              | Conv2D(256, 3x3, same)      |  15 --> 256 channels
              | + ReLU                       |  Parameters: 3*3*15*256 = 34,560
              +-----------------------------+
                             |
                    (256, 128, 128)
                             |
              +--------------v--------------+
              | Residual Block 1            |  256 --> 256 channels
              | (2 Conv2D layers)           |  (Details in Part 4!)
              +-----------------------------+
                             |
              +--------------v--------------+
              | Residual Block 2            |
              +-----------------------------+
                             |
                            ...
                      (16 blocks total)
                            ...
                             |
              +--------------v--------------+
              | Residual Block 16           |
              +-----------------------------+
                             |
                    (256, 128, 128)
                             |
              +--------------v--------------+
              | Conv2D(13, 3x3, same)       |  256 --> 13 channels
              |                              |  Parameters: 3*3*256*13 = 29,952
              +-----------------------------+
                             |
                    (13, 128, 128)
                             |
              +--------------v--------------+
              | ADD (skip connection)        |  Add the original cloudy
              | output = pred + input_cloudy |  optical image back!
              +-----------------------------+
                             |
                    (13, 128, 128)
                             |
                             v
              +-----------------------------+
              | CLOUD-FREE PREDICTION       |
              | 13 channels, 128 x 128      |
              +-----------------------------+
    
    
    Total convolutional layers:
    - 1 initial Conv2D
    - 16 blocks x 2 Conv2D each = 32
    - 1 final Conv2D
    = 34 Conv2D layers total
    
    Total parameters: approximately 10 million
    
    Key design choices (all from THIS chapter):
    - All Conv2D use 3x3 kernels
    - All Conv2D use 'same' padding (preserves dimensions)
    - All use stride 1 (no downsampling)
    - All intermediate layers have 256 feature maps
    - ReLU activation throughout
    - No pooling layers (image stays 128x128)
    - No fully connected layers
    - One long skip connection from input to output
```

### Code Summary

```python
    # From dsen2cr_network.py (simplified):
    
    def DSen2CR_model(input_shape, num_layers=16, feature_size=256):
        
        # Define inputs
        input_opt = Input(shape=(13, 128, 128))   # cloudy optical
        input_sar = Input(shape=(2, 128, 128))    # SAR
        
        # Concatenate: (13+2, 128, 128) = (15, 128, 128)
        x = Concatenate(axis=1)([input_opt, input_sar])
        
        # First convolution: 15 --> 256 channels
        x = Conv2D(256, (3,3), padding='same')(x)
        x = Activation('relu')(x)
        
        # 16 residual blocks (Part 4 explains these!)
        for i in range(16):
            x = resBlock(x, 256, kernel_size=[3,3])
        
        # Final convolution: 256 --> 13 channels
        x = Conv2D(13, (3,3), padding='same')(x)
        
        # Skip connection: add cloudy input back
        x = Add()([x, input_opt])
        
        return Model(inputs=[input_opt, input_sar], outputs=x)
```

---

## 20. Key Terminology Glossary

| Term | Simple Explanation |
|------|-------------------|
| **CNN** | Convolutional Neural Network -- a network that uses convolutions to process images |
| **Convolution** | Sliding a small filter across an image, computing a weighted sum at each position |
| **Filter / Kernel** | A small grid of learnable weights (e.g., 3x3) that detects a specific pattern |
| **Feature Map** | The output of one filter applied to the input -- shows where a pattern was detected |
| **Stride** | How many pixels the filter moves between positions (1 = every position) |
| **Padding** | Adding extra pixels (usually zeros) around the image border |
| **Same Padding** | Padding that makes the output the same size as the input |
| **Channels** | The depth dimension of the image (13 bands for Sentinel-2, 256 for feature maps) |
| **Conv2D** | A 2D convolution layer (the standard building block of CNNs) |
| **Kernel Size** | The spatial dimensions of the filter (3x3 in this paper) |
| **Kernel Initializer** | How to set initial random weights (he_uniform for ReLU networks) |
| **Receptive Field** | How much of the original image influences one output pixel |
| **Pooling** | Reducing spatial dimensions by taking max/average of local patches |
| **Max Pooling** | Pooling that takes the maximum value |
| **Feature Hierarchy** | CNNs automatically learn features from simple (edges) to complex (objects) |
| **Parameter Sharing** | The same filter weights are used across all spatial positions |
| **Translation Invariance** | A pattern is detected regardless of where it appears in the image |
| **Fully Connected Layer** | A layer where every neuron connects to every neuron in the next layer |
| **Batch Normalization** | Normalizing layer outputs to have zero mean and unit variance |
| **1x1 Convolution** | A convolution that only mixes channels, not spatial neighbors |
| **Transposed Convolution** | An operation that increases spatial dimensions (not used in DSen2-CR) |
| **Concatenate** | Combining multiple tensors along the channel dimension |
| **Image-to-Image** | A network that takes an image as input and produces an image as output |

---

## 21. What Is Coming in Part 4

In **Part 4: Residual Networks -- Skip Connections and Why They Work**, we will cover:

- The vanishing gradient problem -- why very deep networks fail
- What is a skip/shortcut connection?
- The ResNet revolution -- how skip connections solved deep learning
- Residual blocks explained step by step
- The residual learning concept (learning the difference, not the full output)
- Scaling residual connections (the 0.1 factor in DSen2-CR)
- The long skip connection in DSen2-CR (adding input back to output)
- Why residual learning is PERFECT for cloud removal
- Complete breakdown of the DSen2-CR residual block code

This is where the "Res" in "deep residual neural network" comes from!

---

## Quick Self-Check Questions

Before moving to Part 4, make sure you can answer these:

1. **Why are regular (fully connected) networks bad for images?**
   --> Too many parameters, no spatial awareness, not translation invariant

2. **What does a convolution do?**
   --> Slides a small filter across the image, computing weighted sums to detect patterns

3. **What is a 3x3 filter?**
   --> A small grid of 9 learnable weights that detects a local pattern

4. **What does "same" padding do?**
   --> Adds zeros around the border so the output has the same size as the input

5. **How many filters does DSen2-CR use in its hidden layers?**
   --> 256 filters (feature_size = 256)

6. **How does convolution work with 13-channel input?**
   --> Each filter is 3D (3x3x13), spans all channels, produces one 2D feature map

7. **Why does DSen2-CR NOT use pooling layers?**
   --> Because the output must be the same spatial size as the input (image-to-image)

8. **What is a feature map?**
   --> The output of one filter, showing where a particular pattern was detected

9. **What is the receptive field?**
   --> The area of the original image that influences one output pixel

10. **How many total Conv2D layers does DSen2-CR have?**
    --> 34 (1 initial + 16 blocks x 2 each + 1 final)

---

*End of Part 3. Request Part 4 when you are ready to learn about Residual Networks!*

---

**Document Info:**
- Series: DSen2-CR Complete Beginner's Guide
- Part: 3 of 10
- Topic: Deep Learning and Convolutional Neural Networks (CNNs)
- Based on: "Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion" (Meraner et al., 2020)
- Repository: dsen2-cr
