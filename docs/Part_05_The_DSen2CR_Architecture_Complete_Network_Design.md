# DSen2-CR: A Complete Beginner's Guide -- Part 5 of 10

# THE DSen2-CR ARCHITECTURE: THE COMPLETE NETWORK DESIGN

---

## Document Series Overview

This is **Part 5** of a 10-part series explaining the research paper:

> *"Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion"*
> -- Meraner, Ebel, Zhu & Schmitt (2020)

### All 10 Parts at a Glance:

| Part | Title | Status |
|------|-------|--------|
| 1 | Foundations: Satellites, Remote Sensing and The Cloud Problem | COMPLETED |
| 2 | Machine Learning Basics: From Zero to Neural Networks | COMPLETED |
| 3 | Deep Learning and Convolutional Neural Networks (CNNs) | COMPLETED |
| 4 | Residual Networks: Skip Connections and Why They Work | COMPLETED |
| **5** | **The DSen2-CR Architecture: The Complete Network Design** | **THIS DOCUMENT** |
| 6 | Data Fusion: Combining SAR and Optical Imagery | Coming next |
| 7 | Loss Functions and CARL: Teaching the Network What "Good" Means | Coming soon |
| 8 | The Training Pipeline: Data Loading, Augmentation and Optimization | Coming soon |
| 9 | Evaluation Metrics: How We Measure Success | Coming soon |
| 10 | Complete Code Walkthrough: Line-by-Line Explanation | Coming soon |

---

## Table of Contents -- Part 5

1. [Overview -- What DSen2-CR Does](#1-overview----what-dsen2-cr-does)
2. [The Inputs -- What Goes Into the Network](#2-the-inputs----what-goes-into-the-network)
3. [The Concatenation Layer -- Merging Two Worlds](#3-the-concatenation-layer----merging-two-worlds)
4. [The Initial Convolution -- Entering Feature Space](#4-the-initial-convolution----entering-feature-space)
5. [The Residual Body -- 16 Blocks of Refinement](#5-the-residual-body----16-blocks-of-refinement)
6. [The Final Convolution -- Returning to Image Space](#6-the-final-convolution----returning-to-image-space)
7. [The Long Skip Connection -- Adding Back the Input](#7-the-long-skip-connection----adding-back-the-input)
8. [The Cloud Mask Mechanism -- The Keras Hack](#8-the-cloud-mask-mechanism----the-keras-hack)
9. [Complete Tensor Shape Walkthrough](#9-complete-tensor-shape-walkthrough)
10. [Complete Parameter Count -- Every Single Weight](#10-complete-parameter-count----every-single-weight)
11. [Weight Initialization -- He/Kaiming Uniform](#11-weight-initialization----hekaiming-uniform)
12. [Model Compilation -- Optimizer, Loss, Metrics](#12-model-compilation----optimizer-loss-metrics)
13. [The Hyperparameters -- Every Setting Explained](#13-the-hyperparameters----every-setting-explained)
14. [Keras vs PyTorch -- Comparing Both Implementations](#14-keras-vs-pytorch----comparing-both-implementations)
15. [Multi-GPU Support](#15-multi-gpu-support)
16. [The Model Object -- Inputs, Outputs, and the Computation Graph](#16-the-model-object----inputs-outputs-and-the-computation-graph)
17. [Architectural Decisions -- Why This Design?](#17-architectural-decisions----why-this-design)
18. [Key Terminology Glossary](#18-key-terminology-glossary)
19. [Quick Self-Check Questions](#19-quick-self-check-questions)
20. [What Is Coming in Part 6](#20-what-is-coming-in-part-6)

---

## 1. Overview -- What DSen2-CR Does

### The Task in One Sentence

DSen2-CR takes a **cloudy satellite image** and a **cloud-penetrating radar image** of the same area, and produces a **predicted cloud-free satellite image**.

```
    +---------------------+     +---------------------+
    | CLOUDY OPTICAL IMAGE|     | SAR RADAR IMAGE     |
    | (Sentinel-2)        |     | (Sentinel-1)        |
    |                     |     |                     |
    | 13 spectral bands   |     | 2 channels (VV, VH) |
    | 128 x 128 pixels    |     | 128 x 128 pixels    |
    |                     |     |                     |
    | Contains clouds     |     | Sees through clouds |
    | that hide the ground|     | but looks "grainy"  |
    +----------+----------+     +----------+----------+
               |                           |
               +-------------+-------------+
                             |
                             v
               +----------------------------+
               |                            |
               |    DSen2-CR NEURAL NETWORK |
               |                            |
               |    ~19 million parameters  |
               |    34 convolutional layers |
               |    16 residual blocks      |
               |                            |
               +-------------+--------------+
                             |
                             v
               +----------------------------+
               | PREDICTED CLOUD-FREE IMAGE |
               | (Sentinel-2 format)        |
               |                            |
               | 13 spectral bands          |
               | 128 x 128 pixels           |
               |                            |
               | Clouds removed!            |
               | Ground revealed!           |
               +----------------------------+
```

### The Name Decoded

```
    D  Sen  2  -  CR
    |  |    |     |
    |  |    |     +-- Cloud Removal
    |  |    +-------- Sentinel-2 (the satellite)
    |  +------------- Sentinel (ESA satellite family)
    +---------------- Deep (as in Deep Learning)
    
    "Deep Sentinel-2 Cloud Removal"
```

---

## 2. The Inputs -- What Goes Into the Network

### Input 1: Cloudy Optical Image (Sentinel-2)

```
    Shape: (13, 128, 128)
    
    Meaning:
    - 13 = number of spectral bands
    - 128 x 128 = spatial dimensions in pixels
    
    The 13 bands of Sentinel-2:
    
    Band  Name                    Wavelength    Resolution
    ----  ----                    ----------    ----------
    B01   Coastal Aerosol         443 nm        60 m
    B02   Blue                    490 nm        10 m
    B03   Green                   560 nm        10 m
    B04   Red                     665 nm        10 m
    B05   Red Edge 1              705 nm        20 m
    B06   Red Edge 2              740 nm        20 m
    B07   Red Edge 3              783 nm        20 m
    B08   Near Infrared (NIR)     842 nm        10 m
    B08A  Narrow NIR              865 nm        20 m
    B09   Water Vapour            945 nm        60 m
    B10   Cirrus                  1375 nm       60 m
    B11   SWIR 1                  1610 nm       20 m
    B12   SWIR 2                  2190 nm       20 m
    
    All bands resampled to the same 10m resolution for this network.
    
    
    VALUES: After normalization (done in data loading):
    - Raw Sentinel-2 values: 0 to 10,000 (surface reflectance)
    - After normalization: 0 to 5.0 (divided by scale=2000)
    - Clipped at 0 (minimum) before division
    
    Normalization formula:
    optical_normalized = clip(raw_value, 0, 10000) / 2000
```

### Input 2: SAR Radar Image (Sentinel-1)

```
    Shape: (2, 128, 128)
    
    Meaning:
    - 2 = number of channels (VV and VH polarizations)
    - 128 x 128 = spatial dimensions in pixels
    
    The 2 SAR channels:
    
    Channel  Polarization   Meaning
    -------  ------------   -------
    VV       Vertical-Vert  Signal sent vertically, received vertically
    VH       Vertical-Horiz Signal sent vertically, received horizontally
    
    
    VALUES: After normalization:
    
    VV channel:
    - Raw values (dB): approximately -25 to 0
    - After normalization: 0 to 2
    - Formula: (clip(raw, -25, 0) + 25) / 12.5
    
    VH channel:
    - Raw values (dB): approximately -32.5 to 0
    - After normalization: 0 to 2
    - Formula: (clip(raw, -32.5, 0) + 32.5) / 16.25
    
    max_val_sar = 2  (maximum value after normalization)
```

### Why Two Different Inputs?

```
    OPTICAL (Sentinel-2):
    + Rich spectral information (13 bands, colors, vegetation indices)
    + High spatial detail
    - BLOCKED by clouds!
    
    SAR (Sentinel-1):
    + Sees through clouds, rain, darkness
    + Detects surface structure (buildings, water, vegetation height)
    - No spectral/color information
    - Grainy (speckle noise)
    - Only 2 channels
    
    COMBINED (DSen2-CR):
    The network uses BOTH to get the best of both worlds:
    - Where there are no clouds: use the optical data (already good!)
    - Where there ARE clouds: use SAR to guide reconstruction
```

---

## 3. The Concatenation Layer -- Merging Two Worlds

### What Is Concatenation?

Concatenation joins two tensors along a specified axis (dimension).

```
    Optical Input:          SAR Input:
    (13, 128, 128)          (2, 128, 128)
    
    Band 1  +---------+    VV   +---------+
    Band 2  |         |    VH   |         |
    Band 3  |         |         +---------+
    ...     |  128x128|
    Band 13 |         |
            +---------+
    
    
    CONCATENATE along axis=1 (channel axis):
    
    (13 + 2, 128, 128) = (15, 128, 128)
    
    Band 1  +---------+
    Band 2  |         |
    Band 3  |         |
    ...     |         |
    Band 13 |  128x128|    These are now stacked together
    VV      |         |    into a single 15-channel "image"
    VH      |         |
            +---------+
    
    
    The spatial dimensions (128 x 128) stay the same.
    Only the channel dimension changes: 13 + 2 = 15.
```

### The Code

```python
    # Keras (dsen2cr_network.py):
    input_opt = Input(shape=input_shape[0])   # shape: (13, 128, 128)
    input_sar = Input(shape=input_shape[1])   # shape: (2, 128, 128)
    
    if include_sar_input:
        x = Concatenate(axis=1)([input_opt, input_sar])
        # axis=1 is the CHANNEL axis (channels_first format)
        # Result: (15, 128, 128)
    else:
        x = input_opt
        # Without SAR: just use optical (13, 128, 128)
        # This option exists for ablation studies
        # (testing how much SAR helps)
```

```python
    # PyTorch (dsen2cr_pytorch_model.py):
    # Concatenation happens in set_input():
    self.input = torch.cat([self.cloudy, self.sar], dim=1)
    # dim=1 is the channel axis (batch is dim=0)
    # Result: (batch, 15, 128, 128)
```

### Why axis=1? Understanding Data Formats

```
    Keras uses 'channels_first' format:
    
    Tensor shape: (Channels, Height, Width)
                   axis=0    axis=1  axis=2
    
    Or with batch dimension:
    (Batch, Channels, Height, Width)
     axis=0  axis=1    axis=2  axis=3
    
    So axis=1 (in Keras Input without batch) or
    dim=1 (in PyTorch with batch) is the CHANNEL dimension.
    
    
    Concatenating along channel dimension:
    
    Optical: (13, 128, 128)   SAR: (2, 128, 128)
                   |                      |
                   v                      v
            axis=0 is channels     axis=0 is channels
    
    Concatenate(axis=1) with Keras Input shape convention:
    Actually uses the first dimension (channels) of the Input shape.
    
    Note: K.set_image_data_format('channels_first') is set
    at the top of the file. This tells Keras that dimension
    ordering is (C, H, W), not (H, W, C).
```

---

## 4. The Initial Convolution -- Entering Feature Space

### From 15 Channels to 256 Feature Maps

```
    The first thing the network does after concatenation is
    expand from 15 input channels to 256 feature maps.
    
    
    INPUT:                          AFTER FIRST CONV + RELU:
    
    (15, 128, 128)                  (256, 128, 128)
    
    15 channels                     256 feature maps
    (13 optical + 2 SAR)            (learned representations)
    
    "Raw data"                      "Feature space"
    
    
    This is like translating from two different languages
    (optical and SAR) into one common language that the
    network can work with internally.
```

### The Code

```python
    # Keras:
    x = Conv2D(feature_size, (3, 3),
               kernel_initializer='he_uniform',
               padding='same')(x)
    x = Activation('relu')(x)
    
    # Where:
    # feature_size = 256
    # Input x has shape (15, 128, 128)
    # Output x has shape (256, 128, 128)
```

### Parameter Details

```
    Conv2D(256, (3,3)) with 15 input channels:
    
    Each filter: 3 x 3 x 15 = 135 weights
    Number of filters: 256
    Biases: 256 (one per filter)
    
    Total parameters: 135 x 256 + 256 = 34,816
    
    
    What this layer does conceptually:
    
    For each of the 256 filters:
    - Look at a 3x3 patch across ALL 15 input channels
    - Compute a weighted sum (135 multiplications + 1 bias)
    - This gives one value in the output feature map
    - Slide across all 128x128 positions
    - Result: one 128x128 feature map
    
    After ReLU: set all negative values to 0
    
    The 256 filters learn to detect 256 different low-level
    features that combine information from both optical and SAR.
```

---

## 5. The Residual Body -- 16 Blocks of Refinement

### The Core of the Network

After the initial convolution, the data passes through **16 residual blocks** (called B=16 in the paper, but note that the code default says `num_layers=32` -- this was later changed to 16 as the paper's final configuration, set in `dsen2cr_main.py`).

```
    (256, 128, 128)
         |
    +----v----+
    |ResBlock 1|  output = input + 0.1 * [Conv-ReLU-Conv](input)
    +---------+
         |
    +----v----+
    |ResBlock 2|  Each block has the SAME structure
    +---------+
         |
    +----v----+
    |ResBlock 3|  but DIFFERENT learned weights
    +---------+
         |
        ...       (blocks 4 through 15)
         |
    +----v-----+
    |ResBlock 16|  After 16 blocks of refinement
    +----------+
         |
    (256, 128, 128)      <-- Same shape throughout!
```

### Each Block Internally (Recap from Part 4)

```
    INSIDE EACH RESIDUAL BLOCK:
    
    Input: (256, 128, 128)
      |
      +-----> Conv2D(256, 3x3, same) : 590,080 params
      |            |
      |       ReLU activation
      |            |
      |       Conv2D(256, 3x3, same) : 590,080 params
      |            |
      |       Multiply by 0.1
      |            |
      +-------> ADD <----+
                  |
    Output: (256, 128, 128)
    
    Parameters per block: 1,180,160
    Total for 16 blocks: 18,882,560
```

### The Code

```python
    # Keras (dsen2cr_network.py):
    
    # main body of network as succession of resblocks
    for i in range(num_layers):   # num_layers = 16
        x = resBlock(x, feature_size, kernel_size=[3, 3])
    
    
    # PyTorch (dsen2cr_pytorch_model.py):
    
    # generate a given number of blocks
    for i in range(self.B):   # self.B = 16
        model += [ResnetBlock(self.F, use_dropout=self.dropout,
                              use_bias=True, res_scale=self.scale_res,
                              padding_size=self.padding_size)]
```

### Why 16 Blocks?

```
    The number of blocks (B) controls:
    
    - DEPTH:  More blocks = deeper network = larger receptive field
    - CAPACITY: More blocks = more parameters = can learn more
    - COMPUTE:  More blocks = more computation = slower
    
    The paper experimented and found B=16 to be a good balance:
    
    B=4:   Too shallow. Not enough capacity.
    B=8:   Decent but not optimal.
    B=16:  Best result. Good balance of depth and efficiency.
    B=32:  Slightly better but much slower. Diminishing returns.
    
    With B=16:
    - Receptive field: 1 + 2*(1 + 16*2 + 1) = 69 pixels
      (each output pixel "sees" a 69x69 area of input)
    - Total conv layers: 1 + 16*2 + 1 = 34
    - Total parameters: ~19 million
    
    NOTE: The code default in dsen2cr_network.py says num_layers=32
    but dsen2cr_main.py overrides this to num_layers=16.
    The paper's final model uses 16.
```

---

## 6. The Final Convolution -- Returning to Image Space

### From 256 Feature Maps Back to 13 Bands

```
    After the 16 residual blocks, we have (256, 128, 128).
    But we need an output with 13 bands (to match Sentinel-2).
    
    
    (256, 128, 128)
         |
    Conv2D(13, 3x3, same)
         |
    (13, 128, 128)
    
    
    This layer "translates" from the internal 256-dimensional
    feature representation back to the 13 spectral bands.
    
    
    IMPORTANT: This output is NOT the cloud-free image!
    
    It is the RESIDUAL (correction) -- the difference between
    the cloud-free image and the cloudy input.
    
    The long skip connection (next section) adds the cloudy
    input back to get the final cloud-free prediction.
```

### The Code

```python
    # Keras:
    x = Conv2D(input_shape[0][0], (3, 3),
               kernel_initializer='he_uniform',
               padding='same')(x)
    
    # input_shape[0][0] = 13  (first dimension of optical input shape)
    # This creates 13 filters of size 3x3x256
```

### Parameter Details

```
    Conv2D(13, (3,3)) with 256 input channels:
    
    Each filter: 3 x 3 x 256 = 2,304 weights
    Number of filters: 13
    Biases: 13
    
    Total parameters: 2,304 x 13 + 13 = 29,965
    
    NOTE: No activation function after this layer!
    The output can be positive or negative, which is needed
    because the residual (correction) can go either way:
    - Positive: make the pixel brighter (e.g., removing dark shadow)
    - Negative: make the pixel darker (e.g., removing bright cloud)
```

---

## 7. The Long Skip Connection -- Adding Back the Input

### The Most Important Design Decision

```
    AFTER FINAL CONV:                 ORIGINAL INPUT:
    
    (13, 128, 128)                    (13, 128, 128)
    "The correction"                  "The cloudy image"
    "What needs to change"            "What we started with"
         |                                  |
         +---> [Element-wise ADD] <---------+
                       |
                       v
               (13, 128, 128)
               "Cloud-free prediction"
    
    
    final_output[band][row][col] = 
        correction[band][row][col] + cloudy_input[band][row][col]
    
    At EVERY pixel, in EVERY band, independently.
```

### The Code

```python
    # Keras (dsen2cr_network.py):
    
    # Add first layer (long skip connection)
    x = Add()([x, input_opt])
    #          ^   ^^^^^^^^^
    #          |   The original cloudy optical input
    #          |   (13, 128, 128)
    #          |
    #          The network output after final conv
    #          (13, 128, 128)
    
    
    # PyTorch (dsen2cr_pytorch_model.py):
    
    def forward(self, input):
        # long-skip connection
        return input[:, :-2, ...] + self.model(input)
        #      ^^^^^^^^^^^^^^^^^    ^^^^^^^^^^^^^^^^
        #      Original optical     Network output
        #      (drop last 2 SAR    (the correction)
        #       channels)
    
    # input[:, :-2, ...] means:
    # - All batches (:)
    # - All channels EXCEPT the last 2 (:-2)
    #   = channels 0-12 = the 13 optical bands
    # - All spatial dimensions (...)
```

### Why the PyTorch Version Looks Different

```
    KERAS VERSION:
    - input_opt is a separate Input tensor
    - The network was built with TWO inputs: input_opt and input_sar
    - So input_opt is directly available for the skip connection
    
    PYTORCH VERSION:
    - The input is already concatenated: (15, 128, 128)
    - To get the optical part back: input[:, :-2, ...]
    - This slices off the last 2 channels (SAR)
    - Keeping channels 0 through 12 (optical)
    
    Both approaches produce IDENTICAL results:
    output = optical_input + network_residual
```

---

## 8. The Cloud Mask Mechanism -- The Keras Hack

This is the most unusual part of the code. After the long skip connection, the Keras version appends extra information for the loss function.

### What It Does

```
    After the skip connection, we have the cloud-free prediction:
    Shape: (13, 128, 128)
    
    But the LOSS FUNCTION (CARL) needs to know WHERE the clouds are.
    Why? Because it treats cloudy and clear pixels differently.
    
    The solution: APPEND the cloud mask as extra channels
    to the output, so the loss function can access it.
    
    
    Step 1: Concatenate prediction with original cloudy input
    
    prediction:     (13, 128, 128)    <-- predicted cloud-free
    input_opt:      (13, 128, 128)    <-- original cloudy input
    
    Concatenated:   (26, 128, 128)    <-- both together
    
    
    Step 2: Append a zeros channel (placeholder for cloud mask)
    
    zeros:          (1, 128, 128)     <-- will become cloud mask
    
    Final output:   (27, 128, 128)    <-- prediction + input + mask slot
    
    
    The loss function (CARL) then:
    - Channels 0-12:  predicted cloud-free image
    - Channels 13-25: original cloudy input
    - Channel 26:     cloud mask (computed from the input)
```

### The Code

```python
    if use_cloud_mask:
        # Global variable hack for Keras pickle compatibility
        shape_n = tf.shape(input_opt)

        def concatenate_array(x):
            global shape_n
            return K.concatenate(
                [x, K.zeros(shape=(batch_per_gpu, 1,
                                   shape_n[2], shape_n[3]))],
                axis=1)

        # Append original input to prediction
        x = Concatenate(axis=1)([x, input_opt])
        # Shape goes from (13, H, W) to (26, H, W)

        # Append zeros channel (cloud mask placeholder)
        x = Lambda(concatenate_array)(x)
        # Shape goes from (26, H, W) to (27, H, W)
```

### Why This Hack Is Necessary

```
    THE PROBLEM:
    
    In Keras, the loss function receives ONLY:
    1. The model's OUTPUT (y_pred)
    2. The GROUND TRUTH (y_true)
    
    The loss function does NOT have access to the MODEL'S INPUT.
    
    But CARL loss needs the original cloudy image and cloud mask
    to determine which pixels are cloudy!
    
    
    THE HACK:
    
    Pack EVERYTHING into the model output:
    - prediction (channels 0-12)
    - original input (channels 13-25)
    - cloud mask space (channel 26)
    
    Then the loss function can extract what it needs
    from y_pred alone.
    
    
    THE GLOBAL VARIABLE TRICK:
    
    Keras models need to be "picklable" (serializable).
    TensorFlow tensors are NOT picklable.
    Using a global variable + Lambda avoids this issue.
    
    The function 'concatenate_array' accesses shape_n
    through the global scope, so no tensor is stored
    as a Lambda argument (which would break pickling).
    
    
    IN PYTORCH: This hack is NOT needed because
    PyTorch computes the loss OUTSIDE the model,
    with direct access to all tensors.
```

---

## 9. Complete Tensor Shape Walkthrough

Here is every shape transformation, from raw input to final output:

```
    ================================================================
    LAYER-BY-LAYER TENSOR SHAPES
    ================================================================
    
    (Using training configuration: crop_size=128, batch_size=16)
    With batch dimension shown as B.
    
    
    INPUTS:
    -------
    input_opt:          (B, 13, 128, 128)     Cloudy Sentinel-2
    input_sar:          (B, 2, 128, 128)      Sentinel-1 SAR
    
    
    CONCATENATION:
    --------------
    Concatenate(axis=1)([opt, sar])
    
    x:                  (B, 15, 128, 128)     Combined input
    
    
    INITIAL CONV + RELU:
    --------------------
    Conv2D(256, 3x3, same) + ReLU
    
    x:                  (B, 256, 128, 128)    Feature space entry
    
    
    RESIDUAL BLOCK 1:
    -----------------
    Conv2D(256, 3x3, same)
    tmp:                (B, 256, 128, 128)
    
    ReLU
    tmp:                (B, 256, 128, 128)
    
    Conv2D(256, 3x3, same)
    tmp:                (B, 256, 128, 128)
    
    Scale by 0.1
    tmp:                (B, 256, 128, 128)
    
    Add(input, tmp)
    x:                  (B, 256, 128, 128)    Same shape!
    
    
    RESIDUAL BLOCKS 2-16:
    ---------------------
    (Each block: same shapes as Block 1)
    
    x after block 2:    (B, 256, 128, 128)
    x after block 3:    (B, 256, 128, 128)
    ...
    x after block 16:   (B, 256, 128, 128)
    
    
    FINAL CONV:
    -----------
    Conv2D(13, 3x3, same)
    
    x:                  (B, 13, 128, 128)     Back to image space
                                               This is the RESIDUAL
    
    
    LONG SKIP CONNECTION:
    ---------------------
    Add(x, input_opt)
    
    x:                  (B, 13, 128, 128)     Cloud-free prediction!
    
    
    CLOUD MASK APPENDAGE (Keras only):
    -----------------------------------
    Concatenate(x, input_opt)
    x:                  (B, 26, 128, 128)
    
    Lambda(concatenate_array)       -- appends zero channel
    x:                  (B, 27, 128, 128)     Final model output
    
    
    ================================================================
    SUMMARY:
    ================================================================
    
    Layer                      Output Shape          Channels
    -----                      ------------          --------
    Input Optical              (B, 13, 128, 128)     13
    Input SAR                  (B, 2, 128, 128)      2
    Concatenate                (B, 15, 128, 128)     15
    Conv2D + ReLU              (B, 256, 128, 128)    256
    ResBlock 1                 (B, 256, 128, 128)    256
    ResBlock 2                 (B, 256, 128, 128)    256
    ...                        ...                   256
    ResBlock 16                (B, 256, 128, 128)    256
    Final Conv2D               (B, 13, 128, 128)     13
    Add (long skip)            (B, 13, 128, 128)     13
    Cloud mask concat          (B, 27, 128, 128)     27
    
    Spatial dimensions NEVER change: always 128 x 128
    Channel dimension: 15 -> 256 -> 256 -> ... -> 256 -> 13
```

---

## 10. Complete Parameter Count -- Every Single Weight

```
    ================================================================
    DETAILED PARAMETER COUNT
    ================================================================
    
    LAYER                        WEIGHTS          BIASES    TOTAL
    -----                        -------          ------    -----
    
    Initial Conv2D(15->256)      3*3*15*256       256       34,816
                                 = 34,560
    
    ResBlock 1, Conv A           3*3*256*256      256       590,080
    (256->256)                   = 589,824
    
    ResBlock 1, Conv B           3*3*256*256      256       590,080
    (256->256)                   = 589,824
    
    ResBlock 2, Conv A           589,824          256       590,080
    ResBlock 2, Conv B           589,824          256       590,080
    
    ResBlock 3, Conv A           589,824          256       590,080
    ResBlock 3, Conv B           589,824          256       590,080
    
    ... (Blocks 4-15: same as above, x12 blocks)
    
    ResBlock 16, Conv A          589,824          256       590,080
    ResBlock 16, Conv B          589,824          256       590,080
    
    Final Conv2D(256->13)        3*3*256*13       13        29,965
                                 = 29,952
    
    
    ================================================================
    TOTALS:
    ================================================================
    
    Initial Conv:    1 layer  x  34,816  =        34,816
    Residual body:  32 layers x 590,080  =    18,882,560
    Final Conv:      1 layer  x  29,965  =        29,965
    
    GRAND TOTAL:                              18,947,341
    
    Approximately 19 MILLION parameters.
    
    
    ================================================================
    MEMORY ESTIMATE:
    ================================================================
    
    Each parameter = 32-bit float = 4 bytes
    
    Model size = 18,947,341 x 4 bytes = 75,789,364 bytes
               = approximately 72 MB
    
    During training, we also need:
    - Gradients (same size as parameters): ~72 MB
    - Optimizer state (Nadam has 2 states per param): ~144 MB
    - Activations (for backpropagation): varies
    
    Total GPU memory for training: approximately 4-8 GB
    (depending on batch size and image size)
```

---

## 11. Weight Initialization -- He/Kaiming Uniform

### Why Initialization Matters

```
    Before training, all weights must be set to some initial values.
    
    BAD INITIALIZATION:
    - All zeros: every neuron computes the same thing (symmetry)
    - Too large: signals explode through the network
    - Too small: signals vanish through the network
    
    GOOD INITIALIZATION:
    - Random (breaks symmetry)
    - Scaled correctly (signals maintain reasonable magnitude)
    - Matched to the activation function
```

### He/Kaiming Uniform Initialization

```
    The 'he_uniform' (or 'kaiming_uniform') initialization:
    
    Designed specifically for ReLU activation functions.
    
    Formula:
    weights are drawn from Uniform(-limit, +limit)
    
    Where: limit = sqrt(6 / fan_in)
    
    fan_in = number of input connections to each neuron
           = kernel_height x kernel_width x input_channels
    
    
    EXAMPLE for first Conv2D (15 -> 256, 3x3):
    
    fan_in = 3 x 3 x 15 = 135
    limit = sqrt(6 / 135) = sqrt(0.0444) = 0.211
    
    Each weight is randomly drawn from Uniform(-0.211, +0.211)
    
    
    EXAMPLE for residual Conv2D (256 -> 256, 3x3):
    
    fan_in = 3 x 3 x 256 = 2,304
    limit = sqrt(6 / 2304) = sqrt(0.0026) = 0.051
    
    Each weight is randomly drawn from Uniform(-0.051, +0.051)
    
    Notice: more input channels = smaller initial weights!
    This keeps the output variance stable regardless of input size.
```

### The Code

```python
    # Keras:
    kernel_initializer='he_uniform'
    # Built into Conv2D layer constructor
    
    
    # PyTorch (dsen2cr_pytorch_model.py):
    def init_weights(net, init_type="kaiming-uniform", gain=0.02):
        def init_func(m):
            classname = m.__class__.__name__
            if hasattr(m, 'weight') and \
               (classname.find('Conv') != -1):
                if init_type == "kaiming-uniform":
                    init.kaiming_uniform_(m.weight.data,
                                          mode='fan_in',
                                          nonlinearity='relu')
                # ...
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
                # Biases initialized to 0
    
    # Applied to entire network:
    net.apply(init_func)
    # .apply() calls init_func on every layer in the network
```

---

## 12. Model Compilation -- Optimizer, Loss, Metrics

After building the network, it must be **compiled** -- connecting the architecture to the optimizer, loss function, and monitoring metrics.

### The Compilation

```python
    # From dsen2cr_main.py:
    
    # Define loss function
    loss = img_met.carl_error
    
    # Define monitoring metrics
    metrics = [
        img_met.carl_error,
        img_met.cloud_mean_absolute_error,
        img_met.cloud_mean_squared_error,
        img_met.cloud_mean_sam,
        img_met.cloud_mean_absolute_error_clear,
        img_met.cloud_psnr,
        img_met.cloud_root_mean_squared_error,
        img_met.cloud_bandwise_root_mean_squared_error,
        img_met.cloud_mean_absolute_error_covered,
        img_met.cloud_ssim,
        img_met.cloud_mean_sam_covered,
        img_met.cloud_mean_sam_clear
    ]
    
    # Define optimizer
    lr = 7e-5   # learning rate = 0.00007
    optimizer = Nadam(lr=lr, beta_1=0.9, beta_2=0.999,
                      epsilon=1e-8, schedule_decay=0.004)
    
    # Compile
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
```

### What Each Part Does

```
    OPTIMIZER (Nadam):
    ==================
    "How should we update the weights?"
    
    Nadam = Nesterov-accelerated Adaptive Moment estimation
    
    It combines two ideas:
    1. Adam: Adaptive learning rate for each parameter
    2. Nesterov: Look-ahead momentum
    
    Parameters:
    - lr = 7e-5 (0.00007): Very small learning rate
      (small steps for stable, careful learning)
    - beta_1 = 0.9: Momentum factor (use 90% of previous direction)
    - beta_2 = 0.999: Second moment factor (track gradient variance)
    - epsilon = 1e-8: Tiny number to prevent division by zero
    
    
    LOSS FUNCTION (CARL):
    =====================
    "How do we measure how wrong the prediction is?"
    
    CARL = Cloud-Adaptive Regularized Loss
    (Detailed explanation in Part 7!)
    
    Key idea: Measure error differently in cloudy vs clear regions.
    
    
    METRICS (monitoring only, do not affect training):
    ==================================================
    "What other measurements do we track?"
    
    These are computed each epoch for monitoring but do NOT
    influence how weights are updated (only loss does that).
    
    - MAE: Mean Absolute Error (average pixel difference)
    - MSE: Mean Squared Error
    - RMSE: Root Mean Squared Error
    - SAM: Spectral Angle Mapper (spectral similarity)
    - PSNR: Peak Signal-to-Noise Ratio (image quality)
    - SSIM: Structural Similarity Index (perceptual quality)
    
    Each is computed separately for cloudy / clear / all regions.
    (Detailed explanation in Part 9!)
```

---

## 13. The Hyperparameters -- Every Setting Explained

All hyperparameters are defined in `dsen2cr_main.py`:

```
    ================================================================
    MODEL ARCHITECTURE HYPERPARAMETERS
    ================================================================
    
    Parameter         Value    Meaning
    ---------         -----    -------
    num_layers        16       Number of residual blocks (B)
    feature_size      256      Number of feature maps (F)
    include_sar_input True     Use SAR data as input
    use_cloud_mask    True     Use cloud-adaptive loss
    cloud_threshold   0.2      Threshold for binary cloud mask
    
    
    ================================================================
    DATA PREPROCESSING HYPERPARAMETERS
    ================================================================
    
    Parameter         Value          Meaning
    ---------         -----          -------
    scale             2000           Divide optical values by this
    max_val_sar       2              Max SAR value after normalization
    clip_min (SAR)    [-25, -32.5]   Min dB values for VV, VH
    clip_max (SAR)    [0, 0]         Max dB values for VV, VH
    clip_min (opt)    [0, ..., 0]    Min optical value per band
    clip_max (opt)    [10000, ...]   Max optical value per band
    crop_size         128            Training image size (pixels)
    
    
    ================================================================
    TRAINING HYPERPARAMETERS
    ================================================================
    
    Parameter            Value       Meaning
    ---------            -----       -------
    lr                   7e-5        Learning rate (0.00007)
    optimizer            Nadam       Optimizer algorithm
    beta_1               0.9         Momentum parameter
    beta_2               0.999       Second moment parameter
    batch_size           16          Images per training step
    epochs_nr            8           Number of epoch passes
    initial_epoch        0           Start from epoch 0
    shuffle_train        True        Shuffle data each epoch
    data_augmentation    True        Use flip/rotate augmentation
    random_crop          True        Random crops from 256x256
    loss                 carl_error  Loss function
    
    
    ================================================================
    SYSTEM HYPERPARAMETERS
    ================================================================
    
    Parameter            Value       Meaning
    ---------            -----       -------
    n_gpus               1           Number of GPUs to use
    batch_per_gpu        16          Batch size per GPU
    use_multi_processing True        Multi-threaded data loading
    max_queue_size       2           Data prefetch queue size
    workers              4           Number of data loader threads
    random_seed          42          For reproducibility
    log_step_freq        1           Log every N batches
```

---

## 14. Keras vs PyTorch -- Comparing Both Implementations

The repository provides two implementations. Here is a detailed comparison:

### Architecture Definition

```
    KERAS (dsen2cr_network.py):
    ===========================
    - Functional API (layers are called like functions)
    - Model defined as a computation graph
    - Separate Input objects for optical and SAR
    - Cloud mask hack included in model
    - Returns (model, shape_n) tuple
    
    
    PYTORCH (dsen2cr_pytorch_model.py):
    ====================================
    - Object-oriented (classes inherit from nn.Module)
    - Model defined as Python class with forward() method
    - Input concatenation done OUTSIDE the model
    - Loss function computed OUTSIDE the model
    - Cleaner separation of concerns
```

### Side-by-Side Comparison

```
    FEATURE              KERAS                    PYTORCH
    -------              -----                    -------
    Framework            TensorFlow backend       PyTorch
    
    Input handling       Two Input() objects       Single tensor,
                         explicitly defined        sliced in forward()
    
    Concatenation        Concatenate layer         torch.cat() in
                         inside model              set_input()
    
    ResBlock scale       Lambda(x * 0.1)          self.res_scale *
                                                  self.conv_block(x)
    
    Long skip            Add()([x, input_opt])    input[:,:-2,...] +
                                                  self.model(input)
    
    Cloud mask           Appended as extra        Handled in
                         output channels          optimize_parameters()
    
    Initialization       'he_uniform' string      kaiming_uniform_()
                                                  function
    
    Optimizer            Nadam (lr=7e-5)          Adam (lr=7e-4)
                                                  (no Nesterov in
                                                   PyTorch at the time)
    
    Batch norm           Not used                 Not used
    
    Dropout              Not used                 Available but
                                                  dropout=False
    
    Loss location        Inside model output      Outside model,
                         (hack)                   in optimize_params()
    
    Gradient clipping    Not explicit              clip_grad_norm_(5.)
```

### Key Difference: Learning Rate

```
    KERAS:   lr = 7e-5  = 0.00007     (Nadam optimizer)
    PYTORCH: lr = 7e-4  = 0.0007      (Adam optimizer)
    
    The PyTorch version uses 10x higher learning rate!
    
    Why? The code comment explains:
    "torch has no Nesterov-Adam, so long take Adam with
     lr=1*10**-3 ... saw 1*10**-3 being too large,
     changed it to 7*10**-4"
    
    Different optimizers converge at different rates,
    so the learning rate must be adjusted accordingly.
```

---

## 15. Multi-GPU Support

### Keras Multi-GPU

```python
    # From dsen2cr_main.py:
    
    if n_gpus <= 1:
        # Single GPU: build model normally
        model, shape_n = DSen2CR_model(input_shape, ...)
    else:
        # Multi-GPU: build on CPU, then replicate
        with tf.device('/cpu:0'):
            single_model, shape_n = DSen2CR_model(input_shape, ...)
        
        model = multi_gpu_model(single_model, gpus=n_gpus)
    
    # batch_per_gpu = batch_size / n_gpus
    # With batch_size=16 and n_gpus=2:
    # Each GPU processes 8 images per step
```

### PyTorch Multi-GPU

```python
    # From dsen2cr_pytorch_model.py:
    
    def init_net(net, init_type="kaiming-uniform", gpu_ids=[]):
        if len(gpu_ids) > 0:
            net.to(gpu_ids[0])
            net = torch.nn.DataParallel(net, gpu_ids)
        init_weights(net, init_type)
        return net
```

### How Data Parallelism Works

```
    DATA PARALLEL with 2 GPUs and batch_size=16:
    
    Step 1: Split batch
    GPU 0 gets images 0-7   (8 images)
    GPU 1 gets images 8-15  (8 images)
    
    Step 2: Forward pass (in parallel)
    GPU 0 computes predictions for its 8 images
    GPU 1 computes predictions for its 8 images
    
    Step 3: Compute loss (in parallel)
    GPU 0 computes loss for its 8 images
    GPU 1 computes loss for its 8 images
    
    Step 4: Backward pass (in parallel)
    GPU 0 computes gradients for its 8 images
    GPU 1 computes gradients for its 8 images
    
    Step 5: Synchronize gradients
    Average gradients from both GPUs
    
    Step 6: Update weights
    Same update applied to both GPU copies
    
    Result: ~2x speedup (not perfect due to synchronization overhead)
```

---

## 16. The Model Object -- Inputs, Outputs, and the Computation Graph

### What Is a Model Object?

```
    In Keras, a Model is a container that connects:
    - INPUT tensors (what goes in)
    - OUTPUT tensors (what comes out)
    - All the LAYERS in between (the computation graph)
    
    
    model = Model(inputs=[input_opt, input_sar], outputs=x)
    
    This single line creates the entire computation graph.
    Keras traces the connections between layers to determine
    the full path from inputs to outputs.
    
    
    The model can then:
    1. model.compile(...)    Set optimizer, loss, metrics
    2. model.fit(...)        Train on data
    3. model.predict(...)    Make predictions
    4. model.save(...)       Save to disk
    5. model.summary()      Print architecture summary
    6. model.get_weights()  Access all parameters
```

### What model.summary() Would Show

```
    ================================================================
    Model: "model_1"
    ________________________________________________________________
    Layer (type)              Output Shape         Param #
    ================================================================
    input_1 (InputLayer)      (None, 13, 128, 128) 0
    ________________________________________________________________
    input_2 (InputLayer)      (None, 2, 128, 128)  0
    ________________________________________________________________
    concatenate_1 (Concat)    (None, 15, 128, 128) 0
    ________________________________________________________________
    conv2d_1 (Conv2D)         (None, 256, 128, 128) 34,816
    ________________________________________________________________
    activation_1 (ReLU)       (None, 256, 128, 128) 0
    ________________________________________________________________
    conv2d_2 (Conv2D)         (None, 256, 128, 128) 590,080
    ________________________________________________________________
    activation_2 (ReLU)       (None, 256, 128, 128) 0
    ________________________________________________________________
    conv2d_3 (Conv2D)         (None, 256, 128, 128) 590,080
    ________________________________________________________________
    lambda_1 (Lambda *0.1)    (None, 256, 128, 128) 0
    ________________________________________________________________
    add_1 (Add)               (None, 256, 128, 128) 0
    ________________________________________________________________
    ...                       (ResBlocks 2-16)
    ________________________________________________________________
    conv2d_34 (Conv2D)        (None, 13, 128, 128) 29,965
    ________________________________________________________________
    add_17 (Add / long skip)  (None, 13, 128, 128) 0
    ________________________________________________________________
    concatenate_2 (Concat)    (None, 26, 128, 128) 0
    ________________________________________________________________
    lambda_17 (cloud mask)    (None, 27, 128, 128) 0
    ================================================================
    Total params: 18,947,341
    Trainable params: 18,947,341
    Non-trainable params: 0
    ================================================================
    
    Note: "None" in output shapes means the batch size is variable.
```

---

## 17. Architectural Decisions -- Why This Design?

### Design Decision 1: Why 3x3 Kernels?

```
    Two 3x3 convolutions have the same receptive field as
    one 5x5 convolution, but with FEWER parameters:
    
    Two 3x3: 2 x (3 x 3 x C x C) = 18 C^2  parameters
    One 5x5: 1 x (5 x 5 x C x C) = 25 C^2  parameters
    
    Plus, two layers have two ReLU activations (more non-linearity).
    
    This is why nearly ALL modern CNNs use 3x3 kernels exclusively.
```

### Design Decision 2: Why No Batch Normalization?

```
    For IMAGE RESTORATION (unlike classification):
    
    - BatchNorm normalizes feature maps to zero mean, unit variance
    - This REMOVES information about absolute brightness
    - But in image restoration, absolute brightness MATTERS
    - Removing BatchNorm preserves more precise pixel values
    - Also saves ~40% GPU memory (important for big images)
    
    This follows the EDSR approach (Lim et al., 2017).
```

### Design Decision 3: Why 256 Feature Maps?

```
    F=256 was chosen as a balance between:
    
    - Expressiveness (more features = better representations)
    - Memory (256 x 128 x 128 x 4 bytes = 16 MB per activation)
    - Computation (more features = more multiply-add operations)
    
    Common choices in the literature:
    F=64:   Too small for complex tasks
    F=128:  Adequate for simple tasks
    F=256:  Good for complex image restoration
    F=512:  Very powerful but requires much more memory
```

### Design Decision 4: Why No Encoder-Decoder (No U-Net)?

```
    Many image-to-image networks use an ENCODER-DECODER structure
    (like U-Net) where the image is first shrunk then expanded:
    
    U-Net:  128 -> 64 -> 32 -> 16 -> 32 -> 64 -> 128
            (encoder)    (bottleneck)    (decoder)
    
    DSen2-CR: 128 -> 128 -> 128 -> ... -> 128
              (same size throughout!)
    
    Why no encoder-decoder?
    
    1. No spatial information is lost by downsampling
    2. Full resolution processing preserves fine details
    3. The residual+skip connection approach is simpler
    4. Cloud removal needs precise spatial detail preservation
    5. The paper showed this works BETTER than U-Net for this task
```

### Design Decision 5: Why Concatenation (Not Addition) for SAR+Optical?

```
    Two ways to combine inputs:
    
    Addition:
    combined = optical + SAR           <-- BAD
    (requires same number of channels!)
    (mixes information destructively)
    
    Concatenation:
    combined = stack(optical, SAR)     <-- GOOD
    (works with different channel counts)
    (preserves all information from both)
    (lets the network learn HOW to combine them)
    
    With concatenation, the first Conv2D layer learns
    which SAR features are related to which optical features.
```

---

## 18. Key Terminology Glossary

| Term | Simple Explanation |
|------|-------------------|
| **DSen2-CR** | Deep Sentinel-2 Cloud Removal -- the name of this network |
| **Input Shape** | The dimensions of the input: (channels, height, width) |
| **Concatenation** | Joining tensors along the channel dimension |
| **Feature Space** | The internal 256-dimensional representation |
| **Channels First** | Data format (C, H, W) where channels come first |
| **Compilation** | Connecting model architecture to optimizer and loss |
| **Nadam** | Nesterov-accelerated Adam optimizer |
| **Learning Rate** | Step size for weight updates (7e-5 in Keras) |
| **Batch Size** | Number of images processed together (16) |
| **Epoch** | One complete pass through all training data |
| **Cloud Mask** | Binary map indicating where clouds are |
| **Cloud Threshold** | Value (0.2) above which a pixel is considered cloudy |
| **Data Parallelism** | Splitting data across multiple GPUs for speed |
| **batch_per_gpu** | How many images each GPU processes |
| **Pickle** | Python serialization format for saving objects |
| **Lambda Layer** | A Keras layer that wraps a simple function |
| **Functional API** | Keras style where layers are called like functions |
| **Computation Graph** | The directed graph of operations from input to output |
| **model.compile()** | Prepares the model for training |
| **model.fit()** | Starts the training loop |
| **model.predict()** | Runs inference (no training) |
| **Hyperparameter** | A setting chosen by the human (not learned by the network) |
| **Ablation Study** | Removing one component to measure its contribution |
| **Scale** | The division factor for optical normalization (2000) |
| **Gradient Clipping** | Capping gradient magnitudes to prevent exploding gradients |

---

## 19. Quick Self-Check Questions

Before moving to Part 6, make sure you can answer these:

1. **What are the two inputs to DSen2-CR?**
   --> Cloudy optical (13 channels, 128x128) and SAR radar (2 channels, 128x128).

2. **What does concatenation do?**
   --> Joins optical and SAR along the channel axis: 13+2=15 channels.

3. **What does the initial Conv2D do?**
   --> Expands from 15 input channels to 256 feature maps ("enters feature space").

4. **How many residual blocks are there?**
   --> 16 blocks, each with 2 Conv2D layers.

5. **What does the final Conv2D do?**
   --> Reduces from 256 feature maps back to 13 bands (the residual/correction).

6. **What is the long skip connection?**
   --> Adding the original cloudy optical input back to the network's residual output.

7. **Why does the Keras version append extra channels to the output?**
   --> Because the CARL loss function needs the original input and cloud mask, and Keras loss functions only receive prediction and ground truth.

8. **How many total parameters does DSen2-CR have?**
   --> Approximately 19 million.

9. **What optimizer is used in the Keras version?**
   --> Nadam with learning rate 7e-5, beta_1=0.9, beta_2=0.999.

10. **Why does DSen2-CR use concatenation instead of addition to combine SAR and optical?**
    --> Concatenation preserves all information from both sources and works with different channel counts; the network learns how to combine them.

11. **What does 'channels_first' mean?**
    --> Data format where tensor shape is (Channels, Height, Width), not (Height, Width, Channels).

12. **What weight initialization is used?**
    --> He/Kaiming uniform initialization, designed for ReLU networks.

---

## 20. What Is Coming in Part 6

In **Part 6: Data Fusion -- Combining SAR and Optical Imagery**, we will cover:

- What is data fusion? Types and taxonomy
- SAR basics: how radar imaging works
- VV and VH polarizations explained
- Why SAR sees through clouds (the physics)
- What SAR "sees" that optical cannot
- How the network learns to fuse SAR and optical information
- The normalization pipeline: how raw data becomes network input
- Clipping ranges for SAR (-25/0 dB for VV, -32.5/0 dB for VH)
- Optical normalization (division by scale=2000)
- The DataGenerator class and how it handles both inputs
- Real-world examples of SAR-optical fusion
- When SAR helps the most and when it helps less

This is where we understand the fundamental insight of the paper: using radar to help reconstruct what is hidden under clouds!

---

*End of Part 5. Request Part 6 when you are ready to learn about Data Fusion!*

---

**Document Info:**
- Series: DSen2-CR Complete Beginner's Guide
- Part: 5 of 10
- Topic: The DSen2-CR Architecture -- The Complete Network Design
- Based on: "Cloud removal in Sentinel-2 imagery using a deep residual neural network and SAR-optical data fusion" (Meraner et al., 2020)
- Code files referenced: dsen2cr_network.py, dsen2cr_main.py, dsen2cr_pytorch_model.py
- Repository: dsen2-cr
