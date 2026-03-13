# DSen2-CR: A Complete Beginner's Guide -- Part 2 of 10

# MACHINE LEARNING BASICS: From Zero to Neural Networks

---

## Document Series Overview

This is **Part 2** of a 10-part series that explains **everything** about the research paper:

> *"Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion"*
> -- Meraner, Ebel, Zhu & Schmitt (2020)

### All 10 Parts at a Glance:

| Part | Title | Status |
|------|-------|--------|
| 1 | Foundations: Satellites, Remote Sensing and The Cloud Problem | COMPLETED |
| **2** | **Machine Learning Basics: From Zero to Neural Networks** | **THIS DOCUMENT** |
| 3 | Deep Learning and Convolutional Neural Networks (CNNs) | Coming next |
| 4 | Residual Networks: Skip Connections and Why They Work | Coming soon |
| 5 | The DSen2-CR Architecture: The Network Design | Coming soon |
| 6 | Data Fusion: Combining SAR and Optical Imagery | Coming soon |
| 7 | Loss Functions and CARL: Teaching the Network What "Good" Means | Coming soon |
| 8 | The Training Pipeline: Data Loading, Augmentation and Optimization | Coming soon |
| 9 | Evaluation Metrics: How We Measure Success | Coming soon |
| 10 | Complete Code Walkthrough: Line-by-Line Explanation | Coming soon |

---

## Table of Contents -- Part 2

1. [What Is Machine Learning?](#1-what-is-machine-learning)
2. [Traditional Programming vs Machine Learning](#2-traditional-programming-vs-machine-learning)
3. [Types of Machine Learning](#3-types-of-machine-learning)
4. [Supervised Learning -- The Type Used in This Paper](#4-supervised-learning----the-type-used-in-this-paper)
5. [What Is a Model?](#5-what-is-a-model)
6. [The Neuron -- The Smallest Building Block](#6-the-neuron----the-smallest-building-block)
7. [Activation Functions -- Adding Intelligence](#7-activation-functions----adding-intelligence)
8. [From One Neuron to a Neural Network](#8-from-one-neuron-to-a-neural-network)
9. [How Does a Network Learn? The Forward Pass](#9-how-does-a-network-learn-the-forward-pass)
10. [Loss Functions -- Measuring How Wrong We Are](#10-loss-functions----measuring-how-wrong-we-are)
11. [Backpropagation -- The Learning Algorithm](#11-backpropagation----the-learning-algorithm)
12. [Gradient Descent -- Walking Downhill](#12-gradient-descent----walking-downhill)
13. [Learning Rate -- How Big Are Your Steps?](#13-learning-rate----how-big-are-your-steps)
14. [Optimizers -- Smarter Ways to Walk Downhill](#14-optimizers----smarter-ways-to-walk-downhill)
15. [Epochs, Batches, and Iterations](#15-epochs-batches-and-iterations)
16. [Training, Validation, and Test Sets](#16-training-validation-and-test-sets)
17. [Overfitting and Underfitting](#17-overfitting-and-underfitting)
18. [Regularization -- Preventing Overfitting](#18-regularization----preventing-overfitting)
19. [Putting It All Together -- The Training Loop](#19-putting-it-all-together----the-training-loop)
20. [How This Connects to the DSen2-CR Paper](#20-how-this-connects-to-the-dsen2-cr-paper)
21. [Key Terminology Glossary](#21-key-terminology-glossary)
22. [What Is Coming in Part 3](#22-what-is-coming-in-part-3)

---

## 1. What Is Machine Learning?

### The Simple Definition

**Machine Learning (ML)** is a way of programming computers where, instead of writing explicit rules, you **show the computer examples** and let it **figure out the rules on its own**.

### An Everyday Analogy

Think about how a child learns to recognize cats:

```
    TRADITIONAL APPROACH (explicit rules):
    -----------------------------------------------
    Parent tells the child:
    "A cat has 4 legs, pointy ears, whiskers, a tail,
     fur, and says meow"
    
    Problem: What about a cat with no tail (Manx)?
             What about a cat that doesn't meow?
             The rules get complicated fast!
    
    
    MACHINE LEARNING APPROACH (learning from examples):
    -----------------------------------------------
    Parent shows the child 1000 photos:
    
    "This is a cat" [photo]   -->  Child's brain finds patterns
    "This is a cat" [photo]   -->  Child's brain finds patterns
    "Not a cat"     [photo]   -->  Child's brain finds patterns
    "This is a cat" [photo]   -->  Child's brain finds patterns
    ...
    
    After enough examples, the child can recognize cats
    it has NEVER seen before -- even weird-looking ones!
```

Machine Learning works the same way. We show the computer thousands (or millions) of examples, and it **learns the patterns automatically**.

### In the Context of This Paper

For cloud removal, the "examples" are:

```
    Example 1:   Cloudy Image + SAR Image  -->  Clean Image
    Example 2:   Cloudy Image + SAR Image  -->  Clean Image
    Example 3:   Cloudy Image + SAR Image  -->  Clean Image
    ...
    Example 10000: Cloudy Image + SAR Image  -->  Clean Image
    
    After seeing thousands of these examples,
    the computer learns HOW to produce clean images
    from cloudy+SAR inputs -- even for images it 
    has never seen before!
```

---

## 2. Traditional Programming vs Machine Learning

This is the fundamental difference:

```
    ================================================================
    TRADITIONAL PROGRAMMING:
    ================================================================
    
    INPUT DATA  ----+
                    |----> [ PROGRAM with rules ] ----> OUTPUT
    RULES ----------+
    
    You write the rules. The computer follows them.
    
    Example: "If pixel brightness > 200 AND it's white, 
             then it's probably a cloud"
    
    
    ================================================================
    MACHINE LEARNING:
    ================================================================
    
    INPUT DATA  ----+
                    |----> [ LEARNING ALGORITHM ] ----> RULES (MODEL)
    OUTPUT DATA ----+
    
    You provide input-output pairs (examples).
    The computer figures out the rules!
    
    Example: You show thousands of (cloudy image, clean image) pairs.
             The computer learns the transformation rules.
```

### Why Machine Learning?

For cloud removal, writing explicit rules is nearly impossible because:

- Every cloud looks different (shape, thickness, brightness)
- Every ground surface is different (city, forest, water, desert)
- The relationship between SAR and optical data is extremely complex
- There are 13 spectral bands to reconstruct simultaneously

A neural network can learn all these complex relationships from examples.

---

## 3. Types of Machine Learning

There are three main types. Understanding them helps you see where this paper fits:

```
    ================================================================
    TYPE 1: SUPERVISED LEARNING  <--- THIS PAPER USES THIS
    ================================================================
    
    The computer learns from LABELED examples
    (input-output pairs where we know the correct answer)
    
    Like a student with an answer key:
    
    Input:  Cloudy photo + SAR    ---->   Correct Answer: Clean photo
    
    The computer can check its work against the correct answer
    and improve.
    
    Examples in everyday life:
    - Email spam detection (emails labeled "spam" or "not spam")
    - Photo tagging (photos labeled with who's in them)
    - Language translation (sentence pairs in two languages)
    
    
    ================================================================
    TYPE 2: UNSUPERVISED LEARNING
    ================================================================
    
    The computer finds patterns WITHOUT labeled examples
    (no "correct answers" are provided)
    
    Like exploring a new city without a map:
    
    Input:  Just data, no labels  ---->   Find hidden structure
    
    Examples:
    - Customer grouping (which customers are similar?)
    - Anomaly detection (what data points are unusual?)
    
    
    ================================================================
    TYPE 3: REINFORCEMENT LEARNING
    ================================================================
    
    The computer learns by TRIAL AND ERROR with rewards/penalties
    
    Like training a dog with treats:
    
    Action --> Good result --> Reward (do more of this!)
    Action --> Bad result  --> Penalty (do less of this!)
    
    Examples:
    - Game AI (AlphaGo, chess engines)
    - Self-driving cars
    - Robot control
```

### This Paper = Supervised Learning

Why? Because we have:
- **Input**: Cloudy optical image + SAR image
- **Correct output (label)**: The actual cloud-free optical image

We know the "right answer" for every training example, so the network can compare its prediction to the real answer and learn from its mistakes.

---

## 4. Supervised Learning -- The Type Used in This Paper

Let's dive deeper into supervised learning with a concrete example.

### The Learning Process

```
    TRAINING PHASE (learning from examples):
    =========================================
    
    Step 1: Show the network an input
    
        Cloudy Image (13 bands) + SAR Image (2 bands)
                    |
                    v
            [ Neural Network ]
                    |
                    v
            Predicted Clean Image  (the network's guess)
    
    
    Step 2: Compare prediction to the actual answer
    
        Predicted Image    vs    Actual Cloud-Free Image
        (network's guess)        (ground truth/label)
              |                         |
              +----------+--------------+
                         |
                    Calculate ERROR
                    (how wrong was the guess?)
    
    
    Step 3: Adjust the network to reduce the error
    
        Error flows backward through the network
        Network parameters are tweaked slightly
        Next time, the prediction will be a bit better!
    
    
    Step 4: Repeat thousands of times
    
        After seeing thousands of examples,
        the network becomes very good at this task!
    
    
    PREDICTION PHASE (using the learned model):
    =========================================
    
    New Cloudy Image + SAR  --->  [ Trained Network ]  --->  Clean Image!
    (never seen before)           (has learned the             (prediction)
                                   patterns)
```

### Why Do We Need the "Correct Answer"?

Without knowing the correct cloud-free image, the network has no way to know if its prediction is good or bad. It's like trying to learn archery blindfolded -- you shoot an arrow but never know where it landed, so you can't improve your aim.

```
    WITH correct answer (supervised):        WITHOUT correct answer:
    
    Prediction: [blurry image]              Prediction: [blurry image]
    Truth:      [sharp image]               Truth:      ???
    Error:      "Off by 15%"                Error:      "No idea..."
    Action:     "Adjust to reduce error"    Action:     "Cannot improve!"
```

---

## 5. What Is a Model?

### Definition

A **model** in machine learning is simply a mathematical function with **adjustable parameters** (numbers). When you "train" a model, you're adjusting these parameters so that the function produces the correct output for any given input.

### An Analogy

Think of a model as a **recipe with adjustable ingredients**:

```
    Recipe: Cake(flour, sugar, eggs, butter, temperature, time)
    
    Parameters you can adjust:
    - flour:       200g? 250g? 300g?
    - sugar:       100g? 150g?
    - eggs:        2? 3? 4?
    - butter:      50g? 100g?
    - temperature: 160C? 180C? 200C?
    - time:        25min? 30min? 35min?
    
    TRAINING = trying different combinations and tasting the result
    until you find the perfect cake.
    
    The TRAINED MODEL = the final recipe with the best values.
```

### In Mathematical Terms

A very simple model could be:

```
    output = weight1 * input1 + weight2 * input2 + bias
    
    Where:
    - input1, input2     = the data you feed in
    - weight1, weight2   = adjustable parameters (learned during training)
    - bias               = another adjustable parameter
    - output             = the prediction
```

The DSen2-CR network has approximately **10 million** adjustable parameters! Training means finding the best values for all 10 million of them.

### Model Size in This Paper

```
    DSen2-CR Model Parameters:
    --------------------------
    Feature size (F):        256
    Number of res blocks (B): 16
    Convolutional layers:    34 (2 per block + 2 extra)
    Kernel size:             3x3
    
    Total parameters:  approximately 10 million numbers
    that need to be learned!
```

---

## 6. The Neuron -- The Smallest Building Block

### Biological Inspiration

Neural networks are **loosely** inspired by the human brain. The basic unit is called a **neuron** (or "node" or "unit").

```
    BIOLOGICAL NEURON:                  ARTIFICIAL NEURON:
    
    Dendrites receive signals           Inputs receive numbers
         \  |  /                             \  |  /
          \ | /                               \ | /
    [Cell Body processes]               [Weighted sum + activation]
             |                                   |
        Axon sends output                   Output number
             |                                   |
         To next neuron                     To next neuron
```

### How an Artificial Neuron Works

An artificial neuron does three things:

```
    STEP 1: Multiply each input by a weight
    STEP 2: Add all the results together (plus a bias)
    STEP 3: Apply an "activation function"
    
    
    Detailed example with numbers:
    ==============================
    
    Inputs:     x1 = 0.5    x2 = 0.8    x3 = 0.2
    Weights:    w1 = 0.4    w2 = -0.3   w3 = 0.7
    Bias:       b  = 0.1
    
    
    STEP 1 & 2: Weighted sum
    
        z = (x1 * w1) + (x2 * w2) + (x3 * w3) + b
        z = (0.5 * 0.4) + (0.8 * -0.3) + (0.2 * 0.7) + 0.1
        z = 0.2 + (-0.24) + 0.14 + 0.1
        z = 0.2
    
    
    STEP 3: Activation function (e.g., ReLU)
    
        output = ReLU(z) = max(0, z) = max(0, 0.2) = 0.2
    
    
    Visual representation:
    
        x1 = 0.5 ---[w1=0.4]---\
                                 \
        x2 = 0.8 ---[w2=-0.3]----> [SUM + bias] --> [ReLU] --> 0.2
                                 /
        x3 = 0.2 ---[w3=0.7]---/
                                     z = 0.2         output = 0.2
```

### What Are Weights and Biases?

- **Weights** determine HOW MUCH each input matters. A large weight means that input is very important. A negative weight means that input should reduce the output.
- **Bias** is like a baseline or offset. It lets the neuron activate even when all inputs are zero.

```
    Weight analogy -- a cooking recipe:
    
    "How much does each ingredient affect the taste?"
    
    Ingredient    | Weight  | Meaning
    --------------|---------|---------------------------
    Salt          |  +0.9   | Very important (adds a lot of flavor)
    Sugar         |  +0.3   | Somewhat important
    Pepper        |  +0.1   | Minor effect
    Vinegar       |  -0.5   | Negative effect at this amount
    
    Bias = the base flavor before adding anything
```

---

## 7. Activation Functions -- Adding Intelligence

### Why Do We Need Activation Functions?

Without an activation function, a neuron just computes a straight line (linear function). No matter how many neurons you stack, the result is still a straight line. Activation functions add **curves** to the computation, letting the network learn complex patterns.

```
    WITHOUT activation function:
    
    Layer 1: y = 2x + 1
    Layer 2: y = 3(2x + 1) + 2 = 6x + 5
    
    Still just a straight line! Adding more layers doesn't help.
    
    
    WITH activation function:
    
    Layer 1: y = ReLU(2x + 1)    <-- introduces a "bend"
    Layer 2: y = ReLU(3 * y + 2) <-- introduces another "bend"
    
    Now you can approximate any curved shape!
```

### Common Activation Functions

```
    1. ReLU (Rectified Linear Unit) -- USED IN THIS PAPER
    =====================================================
    
    Formula: f(x) = max(0, x)
    
    "If the input is positive, output it unchanged.
     If the input is negative, output zero."
    
    Graph:
    
    output
      ^
      |        /
      |       /
      |      /
      |     /
      |    /
    --+---/----------> input
      |  /
      | (below zero = output is 0)
      |
    
    Examples:
      f(3.5) = 3.5   (positive, so passes through)
      f(-2.0) = 0     (negative, so becomes zero)
      f(0.1) = 0.1   (positive, so passes through)
    
    Why it works: Simple, fast to compute. Doesn't have
    the "vanishing gradient" problem (explained later).
    
    In the code (dsen2cr_network.py):
        x = Activation('relu')(x)
    
    
    2. Sigmoid
    =====================================================
    
    Formula: f(x) = 1 / (1 + e^(-x))
    
    "Squashes any input to a value between 0 and 1"
    
    Graph:
    
    output
    1 |          ___________
      |        /
      |      /
    0.5|    /
      |  /
      |/___________
    0 +-------------------> input
    
    Examples:
      f(10)  = 0.99995  (very positive --> close to 1)
      f(0)   = 0.5      (zero --> exactly in the middle)
      f(-10) = 0.00005  (very negative --> close to 0)
    
    
    3. Tanh (Hyperbolic Tangent)
    =====================================================
    
    Formula: f(x) = (e^x - e^(-x)) / (e^x + e^(-x))
    
    "Squashes any input to a value between -1 and +1"
    
    Graph:
    
    output
    +1|          ___________
      |        /
      |      /
     0|----/--------------------> input
      |  /
      |/___________
    -1|
```

### Why ReLU Is Used in DSen2-CR

```
    Reasons ReLU is preferred:
    
    1. SPEED:    Very fast to compute (just check if > 0)
    2. GRADIENT: Doesn't cause "vanishing gradient" problem
                 (gradients don't become tiny in deep networks)
    3. SPARSITY: Some neurons output 0, making the network
                 efficient (like turning off irrelevant features)
    4. PROVEN:   Works very well in practice for deep networks
```

---

## 8. From One Neuron to a Neural Network

A single neuron can only learn simple straight-line relationships. To learn complex patterns (like cloud removal), we need many neurons organized in **layers**.

### Network Architecture

```
    A neural network has THREE types of layers:
    
    INPUT LAYER          HIDDEN LAYERS           OUTPUT LAYER
    (receives data)      (processes data)        (produces result)
    
    [x1] ----\          /--[h1]--\              /----> [y1]
              \        /          \            /
    [x2] -----+------+---[h2]----+----------+-----> [y2]
              /        \          /            \
    [x3] ----/          \--[h3]--/              \----> [y3]
    
    |<-- Layer 0 -->|<-- Layer 1 -->|<-- Layer 2 -->|
    
    
    Each line represents a weight (a number to be learned).
    Each circle is a neuron doing: weighted sum + activation.
```

### Layer-by-Layer Example

Let's trace data through a tiny network:

```
    Network: 2 inputs --> 3 hidden neurons --> 1 output
    Task: Given (height, weight), predict if someone is healthy (0-1)
    
    INPUT LAYER:              HIDDEN LAYER:              OUTPUT LAYER:
    
    height = 1.75  ----w11=0.3---->[h1: sum+ReLU]--w14=0.5--\
                  \---w12=0.2---->[h2: sum+ReLU]--w25=0.8--->[output: sum+sigmoid]-->0.73
    weight = 80.0  ---w23=-0.1--->[h3: sum+ReLU]--w36=0.2--/
                  \---w32=0.4--/
    
    
    HIDDEN NEURON h1 calculation:
    z1 = (1.75 * 0.3) + (80.0 * some_weight) + bias1
    h1 = ReLU(z1)
    
    HIDDEN NEURON h2 calculation:
    z2 = (1.75 * 0.2) + (80.0 * some_weight) + bias2
    h2 = ReLU(z2)
    
    (and so on for h3, then the output neuron...)
    
    OUTPUT: 0.73 (meaning "73% likely healthy")
```

### Important Concept: "Deep" Networks

```
    SHALLOW NETWORK (1-2 hidden layers):
    
    Input --> [Hidden Layer] --> Output
    
    Can learn simple patterns.
    
    
    DEEP NETWORK (many hidden layers) <-- This paper uses this!
    
    Input --> [Layer1] --> [Layer2] --> ... --> [Layer16] --> Output
    
    Can learn very complex patterns!
    
    The term "DEEP LEARNING" comes from using DEEP networks
    (networks with many layers).
    
    DSen2-CR has 16 residual blocks, each with 2 convolutional
    layers = 32+ layers deep!
```

### Why Depth Matters

Each layer learns increasingly **abstract** features:

```
    Layer 1:  Learns edges and simple textures
              (is this pixel brighter than its neighbor?)
    
    Layer 2:  Learns combinations of edges (corners, curves)
              (do these edges form a shape?)
    
    Layer 3:  Learns textures and patterns
              (is this a rough or smooth surface?)
    
    Layer 4:  Learns object parts
              (is this a roof? a tree canopy? water?)
    
    ...
    
    Layer 16: Learns high-level concepts
              (what should the ground look like under this cloud,
               given what the SAR image shows?)
    
    
    Think of it like understanding a sentence:
    
    Layer 1: Individual letters
    Layer 2: Words
    Layer 3: Phrases
    Layer 4: Sentences
    Layer 5: Meaning
```

---

## 9. How Does a Network Learn? The Forward Pass

### The Forward Pass

The **forward pass** is when data flows from input to output through the network. It's like asking the network to make a prediction.

```
    THE FORWARD PASS:
    =================
    
    INPUT                    NETWORK                         OUTPUT
    (cloudy + SAR)           (all the layers)                (predicted clean image)
    
    +---------+     +-------+-------+-------+-------+     +---------+
    |Cloudy   |     |       |       |       |       |     |Predicted|
    |  13ch   |---->|Layer 1|Layer 2| ..... |Layer N|---->| Clean   |
    |SAR 2ch  |     |       |       |       |       |     |  13ch   |
    +---------+     +-------+-------+-------+-------+     +---------+
    
    Data flows LEFT to RIGHT, through every layer.
    Each layer transforms the data a little bit.
    
    This is called "FORWARD" because data moves forward
    through the network.
```

### A Numerical Forward Pass Example

Let's trace through a tiny 2-layer network:

```
    Input: [1.0, 2.0]
    
    LAYER 1 (2 inputs -> 2 neurons, ReLU activation):
    --------------------------------------------------
    Weights: w = [[0.5, -0.3],      Biases: b = [0.1, -0.2]
                  [0.8,  0.2]]
    
    Neuron 1: z = (1.0*0.5) + (2.0*0.8) + 0.1 = 2.2
              output = ReLU(2.2) = 2.2
    
    Neuron 2: z = (1.0*-0.3) + (2.0*0.2) + (-0.2) = -0.1
              output = ReLU(-0.1) = 0.0  (negative, so zero!)
    
    Layer 1 output: [2.2, 0.0]
    
    
    LAYER 2 (2 inputs -> 1 neuron, no activation):
    --------------------------------------------------
    Weights: w = [0.6, 0.4]         Bias: b = [0.05]
    
    Neuron 1: z = (2.2*0.6) + (0.0*0.4) + 0.05 = 1.37
    
    FINAL OUTPUT: 1.37
    
    
    If the "correct answer" was 3.0, then the ERROR = |3.0 - 1.37| = 1.63
    The network needs to adjust its weights to reduce this error!
```

---

## 10. Loss Functions -- Measuring How Wrong We Are

### What Is a Loss Function?

A **loss function** (also called cost function or objective function) is a formula that measures **how far off** the network's prediction is from the correct answer. It produces a single number: the **loss**.

```
    Low loss  = prediction is close to the truth = GOOD
    High loss = prediction is far from the truth  = BAD
    
    The goal of training: MINIMIZE the loss
```

### Common Loss Functions

```
    1. MEAN ABSOLUTE ERROR (MAE / L1 Loss)
    =======================================
    
    Formula:  MAE = average of |predicted - actual|
    
    "How far off are we, on average?"
    
    Example:
    Predicted pixel values:  [3.0, 5.0, 2.0, 8.0]
    Actual pixel values:     [3.5, 4.0, 2.5, 7.0]
    
    Differences:             [0.5, 1.0, 0.5, 1.0]
    MAE = (0.5 + 1.0 + 0.5 + 1.0) / 4 = 0.75
    
    
    2. MEAN SQUARED ERROR (MSE / L2 Loss)
    =======================================
    
    Formula:  MSE = average of (predicted - actual)^2
    
    "How far off are we, penalizing big errors more?"
    
    Example:
    Predicted:  [3.0, 5.0, 2.0, 8.0]
    Actual:     [3.5, 4.0, 2.5, 7.0]
    
    Squared differences: [0.25, 1.0, 0.25, 1.0]
    MSE = (0.25 + 1.0 + 0.25 + 1.0) / 4 = 0.625
    
    Key difference: MSE penalizes LARGE errors much more than MAE.
    A single pixel that's very wrong will dominate the MSE.
    
    
    3. CARL LOSS (used in this paper) -- covered in Part 7
    =======================================
    
    A custom loss function that treats cloudy and clear
    areas differently. Preview:
    
    CARL = (error on clear areas using input) 
         + (error on cloudy areas using target)
         + lambda * (error on full image using target)
    
    We'll explain this in full detail in Part 7!
```

### Visual Comparison of MAE vs MSE

```
    Consider this scenario:
    
    Pixel 1: predicted=5, actual=5, error=0
    Pixel 2: predicted=5, actual=5, error=0
    Pixel 3: predicted=5, actual=5, error=0
    Pixel 4: predicted=5, actual=15, error=10  (one bad pixel!)
    
    MAE = (0 + 0 + 0 + 10) / 4 = 2.5
    MSE = (0 + 0 + 0 + 100) / 4 = 25.0  <-- much larger!
    
    MSE says "that one bad pixel is a HUGE problem"
    MAE says "overall, we're doing okay"
    
    MSE is more sensitive to outliers (extreme errors).
```

---

## 11. Backpropagation -- The Learning Algorithm

### The Key Idea

**Backpropagation** (short for "backward propagation of errors") is the algorithm that teaches the network. After a forward pass produces a prediction, backpropagation figures out **which weights caused the error** and **how to adjust them**.

### Analogy: The Blame Game

```
    Imagine a company where a product is defective:
    
    Raw Materials --> Factory A --> Factory B --> Factory C --> Final Product
                                                                    |
                                                              DEFECTIVE!
    
    Investigation (backpropagation):
    1. How much did Factory C contribute to the defect?
    2. How much did Factory B contribute?
    3. How much did Factory A contribute?
    4. How much was due to raw materials?
    
    Each factory gets assigned its share of the blame,
    and then each factory adjusts its process proportionally.
    
    IN A NEURAL NETWORK:
    Input --> Layer 1 --> Layer 2 --> ... --> Layer N --> Prediction
                                                            |
                                                    ERROR (compared to truth)
    
    Backpropagation asks: "How much did each weight in each
    layer contribute to this error?" and adjusts accordingly.
```

### How Backpropagation Works (Simplified)

```
    STEP 1: FORWARD PASS
    =====================
    Input --> through all layers --> Prediction
    
    
    STEP 2: CALCULATE LOSS
    =====================
    Loss = LossFunction(Prediction, Actual)
    
    
    STEP 3: BACKWARD PASS (Backpropagation)
    =====================
    For each weight in the network (starting from the output layer,
    going backward to the input layer):
    
        Calculate: "If I increase this weight slightly,
                    does the loss go UP or DOWN?"
        
        This is called the GRADIENT of the loss with respect
        to that weight.
    
        Gradient > 0 --> increasing weight increases loss
                        --> we should DECREASE this weight
        
        Gradient < 0 --> increasing weight decreases loss
                        --> we should INCREASE this weight
    
    
    STEP 4: UPDATE WEIGHTS
    =====================
    For each weight:
        new_weight = old_weight - learning_rate * gradient
        
    This nudges every weight in the direction that 
    REDUCES the loss!
    
    
    STEP 5: REPEAT Steps 1-4 with the next batch of data
```

### The Chain Rule -- The Math Behind Backpropagation

Don't worry about the math too much, but it helps to have an intuition:

```
    The "chain rule" from calculus lets us calculate how
    a change in an early layer affects the final output.
    
    Example with 3 connected operations:
    
    x --> [*2] --> [+3] --> [square] --> output
    
    If x = 5:
    After *2:     10
    After +3:     13
    After square: 169
    
    Question: "How does changing x affect the output?"
    
    Chain rule:
    d(output)/dx = d(square)/d(+3) * d(+3)/d(*2) * d(*2)/dx
                 = (2 * 13)        * 1            * 2
                 = 52
    
    Meaning: increasing x by 1 would increase output by about 52
    
    Backpropagation applies the chain rule layer by layer,
    from output back to input, to find all the gradients.
```

---

## 12. Gradient Descent -- Walking Downhill

### The Intuition

Imagine you're blindfolded on a hilly landscape and you want to reach the lowest valley. You can feel the slope under your feet. **Gradient descent** says: "always step in the direction that goes downhill."

```
    LOSS LANDSCAPE (imagine a 2D cross-section):
    
    Loss
    ^
    |   .                          .
    |  . .                        . .
    | .   .         .            .   .
    |.     .       . .          .     .
    |       .     .   .        .
    |        .   .     .      .
    |         . .       .    .
    |          .         .  .
    |                     ..   <-- GLOBAL MINIMUM (best possible!)
    |                      .
    +---------------------------------> weights
    
    Start here -->  X
    
    Step 1: Feel the slope (compute gradient)
            Slope points uphill to the right
            So step LEFT (downhill)
    
    Step 2: X takes a step left
    
    Step 3: Feel the slope again, take another step...
    
    Eventually, X reaches the valley (minimum loss)!
```

### The Update Rule

```
    The fundamental equation of gradient descent:
    
    new_weight = old_weight - learning_rate * gradient
    
    Where:
    - old_weight:    current value of the weight
    - gradient:      the slope (how much loss changes per unit weight change)
    - learning_rate: how big a step to take (typically a small number)
    - new_weight:    the updated weight (should give lower loss)
    
    
    Numerical example:
    
    old_weight = 0.5
    gradient = 2.3    (loss increases if weight increases)
    learning_rate = 0.01
    
    new_weight = 0.5 - 0.01 * 2.3 = 0.5 - 0.023 = 0.477
    
    The weight decreased from 0.5 to 0.477, which should
    slightly reduce the loss.
```

---

## 13. Learning Rate -- How Big Are Your Steps?

The **learning rate** is one of the most important settings in ML. It controls how much you adjust weights in each step.

```
    LEARNING RATE TOO HIGH (e.g., 1.0):
    ====================================
    
    Loss
    ^
    |  X                              Takes huge steps,
    |   \                             OVERSHOOTS the minimum,
    |    \         X                  bounces around wildly,
    |     \       / \                 may NEVER converge!
    |      \     /   \    X
    |       \   /     \  / 
    |        \ /       \/
    |         X         
    +---------------------------------> steps
    
    
    LEARNING RATE TOO LOW (e.g., 0.0000001):
    ========================================
    
    Loss
    ^
    |  X.x.x.x.x.x.x.              Takes tiny steps,
    |              x.x.x.x.         takes FOREVER to reach
    |                    x.x.x.     the minimum.
    |                         x.x.  May get stuck.
    |                            x.
    +---------------------------------> steps (thousands needed!)
    
    
    LEARNING RATE JUST RIGHT (e.g., 0.0001):
    ========================================
    
    Loss
    ^
    |  X                              Steady progress
    |   \                             toward the minimum.
    |    \                            Converges smoothly!
    |     \
    |      \.
    |        \._._._.____
    |                    ---- minimum reached!
    +---------------------------------> steps
    
    
    In the DSen2-CR code (dsen2cr_main.py):
    
        lr = 7e-5   # which means 0.00007
        
    This is a small learning rate, appropriate for fine-tuning
    a deep network on image data.
```

---

## 14. Optimizers -- Smarter Ways to Walk Downhill

### Basic Gradient Descent Is Slow

Plain gradient descent has problems:
- It can get stuck in small dips (local minima)
- It treats all weights the same
- It doesn't build up momentum

### Better Optimizers

```
    1. SGD (Stochastic Gradient Descent)
    ====================================
    Instead of computing gradients on ALL training data,
    compute them on a small random BATCH.
    
    Like: Instead of surveying the ENTIRE mountain to find
    the slope, just check the area around your feet.
    
    Faster per step, but noisier.
    
    
    2. SGD with Momentum
    ====================================
    Like a ball rolling downhill -- it builds up speed.
    Helps push through small bumps (local minima).
    
    new_velocity = 0.9 * old_velocity + gradient
    new_weight = old_weight - learning_rate * new_velocity
    
    
    3. Adam (Adaptive Moment Estimation)
    ====================================
    Adapts the learning rate for EACH weight individually.
    Weights that rarely update get larger learning rates.
    Weights that update often get smaller learning rates.
    
    Very popular, works well out of the box.
    
    
    4. Nadam (Nesterov Adam) <-- USED IN THIS PAPER
    ====================================
    Combination of Adam + Nesterov momentum.
    "Looks ahead" before computing the gradient,
    which gives better convergence.
    
    In the code (dsen2cr_main.py):
    
        optimizer = Nadam(lr=lr,           # learning rate = 7e-5
                         beta_1=0.9,       # momentum parameter
                         beta_2=0.999,     # second moment parameter
                         epsilon=1e-8,     # small number for stability
                         schedule_decay=0.004)
```

### Visualizing Different Optimizers

```
    Imagine navigating a curved valley:
    
    SGD:         Zig-zags down slowly
                 /\/\/\/\/\______
    
    Momentum:    Smoother path, builds speed
                 ~~~~~~~~~~~~~~\______
    
    Adam:        Adapts to terrain, efficient
                 ~~~~~\_________
    
    Nadam:       Looks ahead, even more efficient
                 ~~~~\________
    
    The paper uses Nadam for its efficient convergence!
```

---

## 15. Epochs, Batches, and Iterations

These three terms describe HOW the training data is processed:

### Definitions

```
    EPOCH:     One complete pass through ALL training data
    BATCH:     A small group of training examples processed together
    ITERATION: Processing one batch
    
    
    Example:
    ========
    You have 10,000 training images
    Batch size = 16
    
    One EPOCH:
    +-------+-------+-------+-------+-----+-------+
    |Batch 1|Batch 2|Batch 3|Batch 4| ... |Batch  |
    |16 imgs|16 imgs|16 imgs|16 imgs|     |625    |
    +-------+-------+-------+-------+-----+-------+
    |<---- 10000 / 16 = 625 iterations per epoch ----->|
    
    Training for 8 EPOCHS means going through all 
    10,000 images 8 times = 8 * 625 = 5000 iterations.
    
    
    In the DSen2-CR code (dsen2cr_main.py):
    
        batch_size = 16       # process 16 images at a time
        epochs_nr = 8         # go through entire dataset 8 times
```

### Why Use Batches?

```
    Why not process one image at a time?
    --> Too noisy: gradient from 1 image is unreliable
    
    Why not process ALL images at once?
    --> Too slow: gradient over 10000 images takes too long
    --> Too much memory: can't fit all images in GPU memory
    
    Batch of 16 images:
    --> Good balance of speed and gradient quality
    --> Fits comfortably in GPU memory
    
    
    Batch processing:
    
    +-----------+     +-----------+     +-----------+
    | Image 1   |     |           |     |           |
    | Image 2   |     |           |     |           |
    | Image 3   |     |  Neural   |     | 16        |
    | ...       |---->|  Network  |---->| Predicted |
    | Image 15  |     |           |     | Outputs   |
    | Image 16  |     |           |     |           |
    +-----------+     +-----------+     +-----------+
    
    All 16 images are processed simultaneously (in parallel
    on the GPU), their errors averaged, and weights updated ONCE.
```

---

## 16. Training, Validation, and Test Sets

### Why Split the Data?

You need to know if your model works on **new, unseen data** -- not just the data it was trained on. This is like the difference between a student who memorizes the answer key vs. one who truly understands the subject.

```
    ALL YOUR DATA (e.g., 10,000 image triplets)
    |
    |---> TRAINING SET (e.g., 70% = 7,000)
    |     Used to LEARN the weights
    |     The network sees these during training
    |
    |---> VALIDATION SET (e.g., 15% = 1,500)
    |     Used to MONITOR learning progress
    |     Checked after each epoch, but NOT used to update weights
    |     Helps detect overfitting (see next section)
    |
    |---> TEST SET (e.g., 15% = 1,500)
          Used to EVALUATE final performance
          Only used ONCE, after all training is done
          Gives the final "grade" for the model
```

### School Analogy

```
    TRAINING SET    = Homework assignments
                      (student practices and learns from these)
    
    VALIDATION SET  = Practice exams / quizzes
                      (student checks understanding, not graded)
    
    TEST SET        = Final exam
                      (the real test, only happens once,
                       determines the final grade)
```

### In the Code (datasetfilelist.csv)

```
    The CSV file marks each image with a number:
    
    1, s1_folder, s2cf_folder, s2cy_folder, image.tif   <-- 1 = Training
    2, s1_folder, s2cf_folder, s2cy_folder, image.tif   <-- 2 = Validation
    3, s1_folder, s2cf_folder, s2cy_folder, image.tif   <-- 3 = Test
    
    In the code (dsen2cr_main.py):
    
        train_filelist, val_filelist, test_filelist = \
            get_train_val_test_filelists(dataset_list_filepath)
        
        # During training: uses train_filelist
        # During training: checks val_filelist after each epoch
        # During prediction: uses test_filelist or val_filelist
```

---

## 17. Overfitting and Underfitting

### The Core Problem

```
    UNDERFITTING:                    JUST RIGHT:                  OVERFITTING:
    (Too Simple)                    (Good Fit)                   (Too Complex)
    
    The model hasn't learned        The model has learned        The model memorized
    enough patterns.                the real patterns.           the training data,
    Bad on training AND test.       Good on both!                including noise.
                                                                 Great on training,
                                                                 BAD on test!
    
    Data points: o                  Data points: o               Data points: o
    Model fit: ----                 Model fit: ~~~               Model fit: ~~//\\~~
    
         o   o                           o   o                        o   o
        o o                             o~o                          o/o\
       o      o                        o~  ~o                      o~    ~o
      ------o----                     o~    ~o                    o/  ----\o
     o           o                   o~      ~o                  o/       \o
    o             o                 o~        ~o                o/         \o
    
    "I just drew a                 "I captured the             "I connected every
     straight line"                 overall trend"              single dot with
                                                                a wiggly line"
```

### How to Detect Overfitting

```
    TRAINING LOSS vs VALIDATION LOSS over epochs:
    
    HEALTHY TRAINING:                    OVERFITTING:
    
    Loss                                 Loss
    ^                                    ^
    | \.                                 | \.
    |  \.  Training                      |  \.  Training
    |   \.                               |   \.________ (keeps improving)
    |    \.___                           |    
    |     \.___                          |     \. Validation
    |      \.___Validation               |      \... (improves, then...)
    |       \.____                       |         ....
    |        \._____                     |            ....______  
    |                                    |                  (gets WORSE!)
    +-------------> Epochs               +-------------> Epochs
    
    Both lines go down together          Validation starts going UP
    = the model generalizes well!        while training keeps going down
                                         = the model is MEMORIZING!
    
    
    In the code, this is monitored by:
        checkpoint = ModelCheckpoint(monitor='val_loss', ...)
    
    The validation loss is checked after every epoch!
```

---

## 18. Regularization -- Preventing Overfitting

**Regularization** is any technique that prevents overfitting. Here are the main approaches:

```
    1. DATA AUGMENTATION <-- USED IN THIS PAPER
    ============================================
    Artificially increase training data by applying
    transformations to existing images.
    
    Original        Flipped         Rotated 90d     Rotated 180d
    +--------+      +--------+      +--------+      +--------+
    | A    B |      | B    A |      | C    A |      | D    C |
    |        |      |        |      |        |      |        |
    | C    D |      | D    C |      | D    B |      | B    A |
    +--------+      +--------+      +--------+      +--------+
    
    One image becomes 8 images (4 rotations x 2 flips)!
    
    In the code (dsen2cr_main.py):
        data_augmentation = True   # flip and rotate randomly
    
    In the code (dataIO.py):
        augment_rotation_param = np.random.randint(0, 4, ...)  # 0,90,180,270 degrees
        augment_flip_param = np.random.randint(0, 3, ...)      # no flip, horizontal, vertical
    
    
    2. RANDOM CROPPING <-- USED IN THIS PAPER
    ============================================
    Instead of using the full 256x256 image, randomly
    crop a 128x128 portion each time.
    
    +------------------+        +--------+
    |                  |        |CROPPED |
    |   256 x 256      | -->    |128x128 |  (random position)
    |                  |        |        |
    +------------------+        +--------+
    
    The network sees different parts of each image every epoch.
    
    In the code:
        random_crop = True
        crop_size = 128
    
    
    3. DROPOUT (Not used in this paper, but good to know)
    ============================================
    Randomly "turn off" some neurons during training.
    
    Without dropout:          With dropout (50%):
    
    o---o---o---o             o---X---o---o
    |   |   |   |             |       |   |
    o---o---o---o             o---o---X---o
    |   |   |   |             |   |       |
    o---o---o---o             o---o---o---X
    
    X = turned off (output forced to 0)
    
    Forces the network to not rely too heavily on 
    any single neuron. Like training an employee
    to handle the job even when coworkers are absent.
    
    
    4. WEIGHT DECAY / L2 REGULARIZATION
    ============================================
    Add a penalty for large weight values to the loss:
    
    total_loss = prediction_loss + 0.001 * sum(weights^2)
    
    Encourages the network to use small weights,
    which leads to smoother, simpler models.
    
    
    5. EARLY STOPPING
    ============================================
    Stop training when validation loss starts increasing.
    
    "If your quiz scores are getting worse, stop studying
     that way -- you're starting to memorize instead of learn."
```

---

## 19. Putting It All Together -- The Training Loop

Here's the complete training process, step by step:

```
    ================================================================
    THE COMPLETE TRAINING LOOP
    ================================================================
    
    INITIALIZATION:
    ---------------
    1. Create the neural network with random weights
    2. Choose optimizer (Nadam), loss function (CARL), learning rate (7e-5)
    3. Load training data list, validation data list
    4. Set batch_size = 16, epochs = 8
    
    
    FOR EACH EPOCH (1 to 8):
      |
      |  FOR EACH BATCH (groups of 16 images):
      |    |
      |    |  1. LOAD BATCH
      |    |     Read 16 cloudy images, 16 SAR images, 16 clean images
      |    |     Apply data augmentation (random flip/rotate)
      |    |     Apply random cropping (256x256 --> 128x128)
      |    |     Normalize pixel values
      |    |
      |    |  2. FORWARD PASS
      |    |     Feed cloudy + SAR into network
      |    |     Network produces 16 predicted clean images
      |    |
      |    |  3. CALCULATE LOSS
      |    |     Compare predicted vs actual clean images using CARL loss
      |    |     Get a single number (the loss value)
      |    |
      |    |  4. BACKWARD PASS (Backpropagation)
      |    |     Calculate gradients for all ~10 million weights
      |    |
      |    |  5. UPDATE WEIGHTS
      |    |     optimizer adjusts all weights to reduce loss
      |    |
      |    |  6. LOG METRICS
      |    |     Record loss, MAE, PSNR, SSIM, etc.
      |    |
      |  END BATCH LOOP
      |
      |  VALIDATION CHECK:
      |  Run forward pass on ALL validation images (no weight updates!)
      |  Record validation loss and metrics
      |  
      |  SAVE CHECKPOINT:
      |  Save model weights to disk (in case training crashes)
      |  
    END EPOCH LOOP
    
    DONE! Model is trained and saved.
    
    
    In the code (dsen2cr_tools.py):
    
        model.fit_generator(
            generator=training_generator,        # loads batches of training data
            validation_data=validation_generator, # loads validation data
            epochs=epochs_nr,                     # number of epochs (8)
            callbacks=callbacks_list,             # checkpoint, logging, etc.
            initial_epoch=initial_epoch           # resume from specific epoch
        )
```

---

## 20. How This Connects to the DSen2-CR Paper

Now let's connect everything we learned to the actual paper:

```
    CONCEPT                    IN THE PAPER / CODE
    -------                    -------------------
    
    Type of ML:                Supervised Learning
                               (we have input-output pairs)
    
    Input data:                Cloudy Sentinel-2 (13 bands, 256x256)
                               + Sentinel-1 SAR (2 channels, 256x256)
    
    Output/Target data:        Cloud-free Sentinel-2 (13 bands, 256x256)
    
    Model:                     Deep Residual Network (DSen2-CR)
                               ~10 million parameters
    
    Loss function:             CARL (Cloud-Adaptive Regularized Loss)
                               (custom loss, see Part 7)
    
    Optimizer:                 Nadam (lr=7e-5, beta1=0.9, beta2=0.999)
    
    Batch size:                16 images per batch
    
    Number of epochs:          8
    
    Crop size:                 128x128 pixels
    
    Data augmentation:         Random flips + rotations
    
    Data split:                Train / Validation / Test
                               (marked as 1/2/3 in CSV file)
    
    Regularization:            Data augmentation + random cropping
    
    Framework:                 Keras (with TensorFlow backend)
    
    Hardware:                  GPU (NVIDIA, CUDA-enabled)
```

### A Complete Walkthrough of What Happens

```
    1. You run: python dsen2cr_main.py
    
    2. Code sets up:
       - Network architecture (16 residual blocks, 256 features)
       - Optimizer (Nadam)
       - Loss function (CARL)
       - Data generators (load images in batches)
    
    3. Training begins:
       - Epoch 1: Process all training batches, check validation
       - Epoch 2: Process all training batches, check validation
       - ...
       - Epoch 8: Process all training batches, check validation
    
    4. After training:
       - Model weights saved to .hdf5 file
       - Ready for prediction!
    
    5. For prediction: python dsen2cr_main.py --predict model.h5
       - Load trained weights
       - Feed new cloudy+SAR images
       - Network outputs cloud-free images
       - Save results and calculate metrics
```

---

## 21. Key Terminology Glossary

| Term | Simple Explanation |
|------|-------------------|
| **Machine Learning** | Computer learns patterns from data instead of being explicitly programmed |
| **Supervised Learning** | Learning from labeled examples (input-output pairs) |
| **Model** | A mathematical function with adjustable parameters |
| **Parameter/Weight** | A number in the model that gets adjusted during training |
| **Bias** | An offset parameter added to the weighted sum |
| **Neuron** | Basic computational unit: weighted sum + activation |
| **Layer** | A group of neurons that process data together |
| **Deep Network** | A network with many layers |
| **Activation Function** | Non-linear function applied after the weighted sum (e.g., ReLU) |
| **ReLU** | Rectified Linear Unit: f(x) = max(0, x) |
| **Forward Pass** | Data flowing from input through the network to output |
| **Loss Function** | Formula measuring how wrong the prediction is |
| **MAE** | Mean Absolute Error |
| **MSE** | Mean Squared Error |
| **Backpropagation** | Algorithm to compute gradients of all weights |
| **Gradient** | The slope -- how much the loss changes per unit weight change |
| **Gradient Descent** | Updating weights in the direction that reduces loss |
| **Learning Rate** | Controls how big each weight update step is |
| **Optimizer** | Algorithm for updating weights (SGD, Adam, Nadam) |
| **Nadam** | Nesterov Adam -- the optimizer used in this paper |
| **Epoch** | One complete pass through all training data |
| **Batch** | A small group of training examples processed together |
| **Batch Size** | Number of examples in one batch (16 in this paper) |
| **Iteration** | Processing one batch |
| **Training Set** | Data used to learn the weights |
| **Validation Set** | Data used to monitor learning progress |
| **Test Set** | Data used for final evaluation |
| **Overfitting** | Model memorizes training data, fails on new data |
| **Underfitting** | Model is too simple, fails on everything |
| **Regularization** | Techniques to prevent overfitting |
| **Data Augmentation** | Creating more training examples by transforming images |
| **Random Cropping** | Randomly selecting a sub-region of each image |
| **Checkpoint** | Saved model weights at a specific point in training |
| **Convergence** | When the loss stops decreasing significantly |
| **Hyperparameter** | Settings you choose before training (learning rate, batch size, etc.) |

---

## 22. What Is Coming in Part 3

In **Part 3: Deep Learning and Convolutional Neural Networks (CNNs)**, we will cover:

- Why regular neural networks are bad for images
- What is a Convolution? (with visual step-by-step examples)
- Filters/Kernels -- what they detect and how
- Feature Maps -- what the network "sees"
- Pooling layers -- reducing image size
- The full CNN architecture
- How CNNs learn hierarchical features (edges --> textures --> objects)
- Why CNNs are perfect for satellite image processing
- How this connects to the DSen2-CR network design

This will directly lead into understanding the actual network used in the paper!

---

## Quick Self-Check Questions

Before moving to Part 3, make sure you can answer these:

1. **What type of machine learning does this paper use?**
   --> Supervised learning (we have labeled input-output pairs)

2. **What does a neuron compute?**
   --> Weighted sum of inputs + bias, then an activation function

3. **What activation function does DSen2-CR use?**
   --> ReLU (Rectified Linear Unit): f(x) = max(0, x)

4. **What is the purpose of backpropagation?**
   --> To calculate how much each weight contributed to the error, so we can adjust them

5. **What optimizer does the paper use?**
   --> Nadam (Nesterov Adam) with learning rate 7e-5

6. **What is the batch size in this paper?**
   --> 16 images per batch

7. **How many epochs does training run for?**
   --> 8 epochs

8. **What is the difference between training and validation sets?**
   --> Training set is used to update weights; validation set monitors progress without updating weights

9. **What are two regularization techniques used in this paper?**
   --> Data augmentation (random flips/rotations) and random cropping

10. **What is overfitting?**
    --> When the model memorizes training data but fails on new unseen data

---

*End of Part 2. Request Part 3 when you are ready to learn about Convolutional Neural Networks!*

---

**Document Info:**
- Series: DSen2-CR Complete Beginner's Guide
- Part: 2 of 10
- Topic: Machine Learning Basics -- From Zero to Neural Networks
- Based on: "Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion" (Meraner et al., 2020)
- Repository: dsen2-cr
