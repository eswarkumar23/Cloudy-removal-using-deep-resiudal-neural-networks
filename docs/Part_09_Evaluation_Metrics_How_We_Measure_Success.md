# Part 9: Evaluation Metrics --- How We Measure Success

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
| 7 | Loss Functions & CARL: Teaching the Network What "Good" Means | Complete |
| 8 | The Training Pipeline: Data Loading, Augmentation & Optimization | Complete |
| **9** | **Evaluation Metrics: How We Measure Success** | **You Are Here** |
| 10 | Complete Code Walkthrough: Line-by-Line Explanation | Next |

---

## Chapter Overview

Once the network is trained, how do we know if it actually works well?
Saying "the cloud removal looks good" is subjective --- different people 
might disagree. Science needs **objective, numerical measurements** that 
anyone can reproduce and compare.

DSen2-CR uses **twelve different metrics** simultaneously. Each metric 
captures a different aspect of image quality. Some measure pixel-level 
accuracy; others measure structural similarity or spectral fidelity. 
Together, they give a comprehensive picture of quality.

This part covers:

- Why we need multiple metrics (no single metric tells the whole story)
- MAE, MSE, RMSE --- pixel-level error metrics
- PSNR --- the standard decibel-scale quality metric
- SSIM --- structural similarity (the human-perception metric)
- SAM --- spectral angle (the remote-sensing-specific metric)
- Clear vs covered evaluation --- the split metric approach
- How CARL relates to evaluation metrics
- How metrics are computed in the code
- Interpreting the eval.csv output
- What "good" numbers look like
- Limitations of each metric

---

## 9.1 Why Multiple Metrics?

### The Problem with a Single Number

Imagine two different cloud removal results:

```
SAME MAE, VERY DIFFERENT QUALITY
==================================

Result A: Smooth, blurry cloud removal
  - Every pixel is close to the target on average
  - But fine details (edges, textures) are smoothed out
  - MAE = 0.02

Result B: Sharp cloud removal with occasional artifacts
  - Most pixels are excellent (better than A)
  - But a few pixels have large errors (bright spots)
  - MAE = 0.02 (same average error!)

  Result A (blurry):        Result B (sharp+artifacts):
  +------------------+      +------------------+
  |                  |      | ####  ###  ####  |
  |  ~~~  ~~~  ~~~   |      | ####  ###  ####  |
  |  ~~~  ~~~  ~~~   |      | ####  ###  ####  |
  |  ~~~  ~~~  ~~~   |      | ####  ### *####  |  * = artifact
  |                  |      | ####  ###  ####  |
  +------------------+      +------------------+
  
  MAE says they're equal.
  But for mapping: B is much better (sharp features)
  For aesthetic: A might look smoother
  
  We need MULTIPLE metrics to see the full picture!
```

### What Each Metric Family Captures

```
METRIC FAMILIES
================

1. PIXEL ERROR METRICS (MAE, MSE, RMSE)
   "How far is each pixel from the truth?"
   Simple, intuitive, but blind to structure.
   
2. SIGNAL-TO-NOISE METRIC (PSNR)
   "How much signal vs how much error?"
   Industry standard, in decibels (dB).
   Higher = better.
   
3. STRUCTURAL METRIC (SSIM)
   "Does the image LOOK similar to human eyes?"
   Considers luminance, contrast, and structure.
   Range: -1 to 1 (1 = perfect).
   
4. SPECTRAL METRIC (SAM)
   "Are the colors/spectra preserved correctly?"
   Critical for remote sensing applications.
   Measured in radians or degrees.
   Lower = better.
   
5. SPLIT METRICS (clear vs covered)
   "How well does it handle cloudy vs clear areas?"
   Separates quality in different image regions.

Together: pixel accuracy + visual quality + spectral 
fidelity + spatial awareness = complete evaluation.
```

---

## 9.2 MAE: Mean Absolute Error

### The Simplest Metric

MAE averages the absolute difference between predicted and target pixels:

```
MAE = Mean Absolute Error
===========================

Formula:
         1     N
  MAE = ---  SUM  |predicted_i - target_i|
         N   i=1
  
  N = total number of pixel values
    = batch_size x 13_bands x height x width
  
Example (tiny 2x2 single-band image):

  Predicted:    Target:      |Difference|:
  +----+----+   +----+----+   +----+----+
  | 85 | 90 |   | 80 | 92 |   |  5 |  2 |
  +----+----+   +----+----+   +----+----+
  | 76 | 65 |   | 78 | 60 |   |  2 |  5 |
  +----+----+   +----+----+   +----+----+
  
  MAE = (5 + 2 + 2 + 5) / 4 = 14 / 4 = 3.5
  
  On average, each pixel is 3.5 units away from truth.
```

### MAE in the Code

```python
def cloud_mean_absolute_error(y_true, y_pred):
    """Computes the MAE over the full image."""
    return K.mean(K.abs(y_pred[:, 0:13, :, :] - y_true[:, 0:13, :, :]))
```

```
CODE BREAKDOWN
===============

y_pred[:, 0:13, :, :]
  Take the FIRST 13 channels of prediction
  These are the predicted optical bands
  Shape: [batch, 13, height, width]
  
  (Channels 13-26 are the cloudy input, channel 27 
   is the cloud mask --- we don't evaluate those)

y_true[:, 0:13, :, :]
  Take the FIRST 13 channels of target
  These are the cloud-free ground truth bands
  Shape: [batch, 13, height, width]

y_pred - y_true
  Element-wise subtraction
  Positive where prediction is brighter than truth
  Negative where prediction is darker than truth
  
K.abs(...)
  Take absolute value of every difference
  All values become non-negative
  
K.mean(...)
  Average over ALL dimensions: batch, bands, height, width
  Result: a single number

The values are NORMALIZED (divided by 2000 during preprocessing):
  Raw pixel values: 0 to 10000
  Normalized values: 0 to 5
  So MAE of 0.05 normalized = 100 raw reflectance units
```

### MAE Properties

```
MAE CHARACTERISTICS
====================

Strengths:
  + Simple and intuitive
  + Same units as the data
  + Robust to outliers (unlike MSE)
  + Linear: double the error = double the MAE
  
Weaknesses:
  - Doesn't consider spatial structure
  - A blurry image can have low MAE
  - Treats all bands equally
  - Doesn't distinguish between types of errors
  
  Example of why MAE alone is insufficient:
  
  Image A: every pixel is off by exactly 5 units
    MAE = 5.0
    Visual quality: could be a slight color shift (acceptable)
    
  Image B: 95% of pixels are perfect, 5% are off by 100
    MAE = 5.0 (same!)
    Visual quality: has bright/dark splotches (terrible!)
    
  MAE treats both cases as equally good/bad.
```

---

## 9.3 MSE and RMSE: Squared Error Metrics

### MSE: Mean Squared Error

MSE squares the errors before averaging, which penalizes large errors more:

```
MSE = Mean Squared Error
==========================

Formula:
         1     N
  MSE = ---  SUM  (predicted_i - target_i)^2
         N   i=1

Example (same 2x2 image):

  Differences:   Squared:
  +----+----+    +----+----+
  |  5 |  2 |    | 25 |  4 |
  +----+----+    +----+----+
  |  2 |  5 |    |  4 | 25 |
  +----+----+    +----+----+
  
  MSE = (25 + 4 + 4 + 25) / 4 = 58 / 4 = 14.5
  
  Compare: if all errors were 3.5 (same as MAE):
  MSE_uniform = (3.5^2 * 4) / 4 = 12.25
  
  Actual MSE (14.5) > uniform MSE (12.25)
  MSE punishes the larger errors (5) more than 
  it rewards the smaller ones (2).
```

```python
def cloud_mean_squared_error(y_true, y_pred):
    """Computes the MSE over the full image."""
    return K.mean(K.square(y_pred[:, 0:13, :, :] - y_true[:, 0:13, :, :]))
```

### RMSE: Root Mean Squared Error

RMSE takes the square root of MSE, returning to the original units:

```
RMSE = Root Mean Squared Error
================================

Formula:
  RMSE = sqrt(MSE)
  
  From our example:
  RMSE = sqrt(14.5) = 3.81
  
  Compare to MAE = 3.5
  RMSE >= MAE always (equality only when all errors are equal)
  The gap between RMSE and MAE tells you about error spread:
    RMSE ~ MAE: errors are uniform (all similar size)
    RMSE >> MAE: some errors are much larger than others
```

```python
def cloud_root_mean_squared_error(y_true, y_pred):
    """Computes the RMSE over the full image."""
    return K.sqrt(K.mean(K.square(y_pred[:, 0:13, :, :] - y_true[:, 0:13, :, :])))
```

### Bandwise RMSE

DSen2-CR also computes RMSE per spectral band, then averages:

```python
def cloud_bandwise_root_mean_squared_error(y_true, y_pred):
    return K.mean(K.sqrt(K.mean(K.square(
        y_pred[:, 0:13, :, :] - y_true[:, 0:13, :, :]), axis=[2, 3])))
```

```
BANDWISE RMSE
==============

Standard RMSE: average error across ALL bands at once

Bandwise RMSE:
  Step 1: Compute MSE for EACH band separately
          axis=[2,3] means average over height and width only
          Result: [batch, 13] (one MSE per band)
          
  Step 2: Take sqrt of each band's MSE
          Result: [batch, 13] (one RMSE per band)
          
  Step 3: Average across bands and batch
          Result: single number

Why this matters:
  
  Standard RMSE:   Bandwise RMSE:
  
  Band 1: RMSE=2   Band 1: RMSE=2 --> included equally
  Band 2: RMSE=2   Band 2: RMSE=2 --> included equally
  Band 3: RMSE=20  Band 3: RMSE=20 --> included equally
  
  Standard: sqrt((4 + 4 + 400)/3) = sqrt(136) = 11.66
  Bandwise: (2 + 2 + 20)/3 = 8.0
  
  Standard RMSE is dominated by the worst band.
  Bandwise RMSE gives each band equal importance.
  
  For remote sensing, bandwise RMSE is often more meaningful:
  it tells you how well EACH spectral channel is reconstructed.
```

---

## 9.4 PSNR: Peak Signal-to-Noise Ratio

### The Decibel Scale

PSNR is the standard image quality metric used across all image processing. 
It measures the ratio between the maximum possible signal and the noise (error):

```
PSNR = Peak Signal-to-Noise Ratio
====================================

Formula:
  PSNR = 20 * log10(MAX_VALUE / RMSE)
  
  MAX_VALUE = maximum possible pixel value = 10000
  RMSE = root mean squared error (in original units)
  
  The result is in DECIBELS (dB).

Why decibels?
  Decibels use a logarithmic scale:
  
  RMSE = 1000 --> PSNR = 20 * log10(10000/1000) = 20 * 1 = 20 dB
  RMSE = 100  --> PSNR = 20 * log10(10000/100)  = 20 * 2 = 40 dB  
  RMSE = 10   --> PSNR = 20 * log10(10000/10)   = 20 * 3 = 60 dB
  RMSE = 1    --> PSNR = 20 * log10(10000/1)     = 20 * 4 = 80 dB
  
  Each 20 dB improvement = 10x reduction in RMSE!
  
  This is useful because human perception is roughly 
  logarithmic: we notice the RATIO of improvement, 
  not the absolute amount.
  
  Going from RMSE 1000 to 900 (100 improvement):
    PSNR goes from 20.0 to 20.9 dB (+0.9 dB)
    
  Going from RMSE 100 to 10 (90 improvement):
    PSNR goes from 40.0 to 60.0 dB (+20 dB!)
    
  The second is FAR more impressive despite 
  a similar absolute improvement.
```

### PSNR in the Code

```python
def cloud_psnr(y_true, y_predict):
    """Computes the PSNR over the full image."""
    y_true *= 2000       # de-normalize: [0,5] --> [0,10000]
    y_predict *= 2000    # de-normalize: [0,5] --> [0,10000]
    rmse = K.sqrt(K.mean(K.square(
        y_predict[:, 0:13, :, :] - y_true[:, 0:13, :, :])))

    return 20.0 * (K.log(10000.0 / rmse) / K.log(10.0))
```

```
CODE BREAKDOWN
===============

Step 1: DE-NORMALIZE
  y_true *= 2000
  y_predict *= 2000
  
  During preprocessing, values were divided by 2000.
  PSNR needs the ORIGINAL scale to be meaningful.
  Normalized: 0 to 5 --> De-normalized: 0 to 10000
  
Step 2: COMPUTE RMSE
  rmse = sqrt(mean(square(predicted - true)))
  Across all 13 bands, all pixels, all batch samples.
  
Step 3: COMPUTE PSNR
  20.0 * log10(10000.0 / rmse)
  
  But TensorFlow hasn't got log10(), only natural log.
  So: log10(x) = ln(x) / ln(10)
  Code: K.log(10000.0 / rmse) / K.log(10.0)

Note: MAX_VALUE = 10000
  Sentinel-2 reflectance values range from 0 to 10000.
  This is set as the maximum possible "signal" strength.
```

### PSNR Scale Reference

```
PSNR QUALITY SCALE
====================

For Sentinel-2 imagery (max_val = 10000):

  PSNR (dB)   Quality         What it means
  ---------   -------         -------------
  < 20        Poor            Very noticeable artifacts
  20-25       Fair            Obvious differences from target
  25-30       Good            Minor differences visible
  30-35       Very Good       Hard to see differences
  35-40       Excellent       Nearly indistinguishable
  > 40        Outstanding     Essentially perfect
  
  DSen2-CR typically achieves PSNR > 30 dB (very good).
  
  IMPORTANT: PSNR depends on max_val!
  Same RMSE with different max_val:
    max_val=255 (8-bit images):  PSNR = 48 dB
    max_val=10000 (Sentinel-2):  PSNR = 80 dB
    
  So you can NOT compare PSNR values between papers 
  unless they use the same max_val!
```

### PSNR Limitations

```
PSNR PROBLEMS
===============

PSNR is simple but flawed for image quality:

1. INSENSITIVE TO STRUCTURE
   Shifting all pixels by +50 and randomly 
   scattering +50/-50 noise both give same PSNR.
   But the shifted image looks fine; noise looks terrible!
   
2. NOT PERCEPTUAL
   PSNR doesn't model human perception.
   Errors in bright areas are less visible than
   errors in dark areas, but PSNR treats them equally.
   
3. SINGLE GLOBAL NUMBER
   PSNR averages over the entire image.
   A mostly-perfect image with one bad region 
   might still have decent PSNR.
   
4. SCALE-DEPENDENT
   Must compare PSNR values computed with same max_val.
   
That's why SSIM was invented -- to better match 
human perception of image quality.
```

---

## 9.5 SSIM: Structural Similarity Index

### Beyond Pixels: Measuring Structure

SSIM was designed to model how humans perceive image quality. Humans are 
very sensitive to **structural** changes (edges, textures, patterns) but 
less sensitive to uniform brightness changes:

```
SSIM = Structural Similarity Index Measure
=============================================

SSIM compares images based on THREE components:

1. LUMINANCE (l): Are the average brightnesses similar?
2. CONTRAST (c): Are the brightness ranges similar?
3. STRUCTURE (s): Are the patterns/textures similar?

  SSIM(x, y) = l(x,y) * c(x,y) * s(x,y)

Each component ranges from -1 to 1:
  1 = perfect match
  0 = no similarity
  -1 = perfect inverse (very rare)
```

### The Three Components

```
SSIM COMPONENTS EXPLAINED
===========================

Given two image patches x (predicted) and y (target):

  mu_x = mean(x)         # average brightness of predicted
  mu_y = mean(y)         # average brightness of target
  sigma_x = std(x)       # contrast (spread) of predicted
  sigma_y = std(y)       # contrast (spread) of target
  sigma_xy = cov(x,y)    # how they vary together

LUMINANCE comparison:
  l(x,y) = (2*mu_x*mu_y + C1) / (mu_x^2 + mu_y^2 + C1)
  
  If both have similar mean brightness: l ~ 1
  If very different brightness: l < 1
  
  Example:
    Predicted avg = 500, Target avg = 510
    l = (2*500*510 + C1) / (500^2 + 510^2 + C1) ~ 0.9998
    Very close! Small brightness shift barely matters.

CONTRAST comparison:
  c(x,y) = (2*sigma_x*sigma_y + C2) / (sigma_x^2 + sigma_y^2 + C2)
  
  If both have similar contrast: c ~ 1
  If one is washed out and one is vivid: c < 1
  
  Example:
    Predicted has low contrast (oversmoothed by network)
    Target has high contrast (sharp details)
    c = (2*30*100 + C2) / (30^2 + 100^2 + C2) ~ 0.55
    Significant difference!

STRUCTURE comparison:
  s(x,y) = (sigma_xy + C3) / (sigma_x*sigma_y + C3)
  
  If patterns match: s ~ 1 (positive correlation)
  If inverted: s ~ -1 (negative correlation)
  If random: s ~ 0 (no correlation)
  
  This captures edges, textures, and spatial arrangements.

C1, C2, C3: small constants to avoid division by zero
```

### SSIM Visual Intuition

```
SSIM vs PIXEL METRICS: A VISUAL EXAMPLE
==========================================

Three different reconstructions of a forest image:

Original:          
  +------------------+
  |  #####           |  Dark trees
  |  #####           |
  |       ~~~~~~     |  Light meadow
  |       ~~~~~~     |
  +------------------+

Reconstruction A (blurred):
  +------------------+
  |  =====           |  Trees are fuzzy
  |  =====           |
  |       ------     |  Meadow is fuzzy
  |       ------     |
  +------------------+
  MAE: 0.02   (low - pixels close to average)
  SSIM: 0.70  (low - structure is lost!)
  Person: "It looks soft and detailed are gone"

Reconstruction B (shifted):
  +------------------+
  |   #####          |  Trees shifted 1 pixel right
  |   #####          |
  |        ~~~~~~    |  Meadow shifted 1 pixel right
  |        ~~~~~~    |
  +------------------+
  MAE: 0.08   (high - edge pixels are very wrong)
  SSIM: 0.95  (high - structure is preserved!)
  Person: "Looks almost identical"

Reconstruction C (noisy):
  +------------------+
  |  ##*##           |  Trees with random noise
  |  ###*#           |
  |   *   ~*~~~~     |  Meadow with random noise
  |       ~~*~~~     |
  +------------------+
  MAE: 0.03   (low - small random errors average out)
  SSIM: 0.60  (very low - pattern is disrupted!)
  Person: "It looks grainy and noisy"

SSIM better matches HUMAN JUDGMENT than MAE/PSNR!
```

### SSIM in the Code

```python
def cloud_ssim(y_true, y_pred):
    """Computes the SSIM over the full image."""
    y_true = y_true[:, 0:13, :, :]
    y_pred = y_pred[:, 0:13, :, :]

    y_true *= 2000
    y_pred *= 2000

    y_true = tf.transpose(y_true, [0, 2, 3, 1])
    y_pred = tf.transpose(y_pred, [0, 2, 3, 1])

    ssim = tf.image.ssim(y_true, y_pred, max_val=10000.0)
    ssim = tf.reduce_mean(ssim)

    return ssim
```

```
CODE BREAKDOWN
===============

Step 1: Extract first 13 channels (optical bands only)
  y_true = y_true[:, 0:13, :, :]
  y_pred = y_pred[:, 0:13, :, :]

Step 2: De-normalize to original scale
  y_true *= 2000
  y_pred *= 2000

Step 3: Transpose from channels-first to channels-last
  [batch, 13, H, W] --> [batch, H, W, 13]
  tf.image.ssim expects channels-last format
  
Step 4: Compute SSIM using TensorFlow's built-in
  tf.image.ssim(y_true, y_pred, max_val=10000.0)
  
  max_val=10000: tells SSIM the data range
  Returns: one SSIM value per image in batch
  Shape: [batch_size]

Step 5: Average across batch
  tf.reduce_mean(ssim)
  Result: single SSIM number

The tf.image.ssim function internally:
  - Uses 11x11 Gaussian window
  - Computes luminance, contrast, structure per window
  - Averages across all windows in the image
  - Handles all 13 bands as a single "image"
```

---

## 9.6 SAM: Spectral Angle Mapper

### The Remote Sensing Metric

SAM is uniquely important for satellite imagery. It measures how well the 
**spectral signature** (the pattern of values across bands) is preserved:

```
SAM = Spectral Angle Mapper
==============================

For each PIXEL, we have a 13-dimensional vector 
(one value per spectral band).

SAM measures the ANGLE between the predicted and 
target spectral vectors.

  Target pixel spectrum:    [200, 350, 1500, 2200, ...]  (13 values)
  Predicted pixel spectrum: [210, 340, 1480, 2210, ...]  (13 values)
  
  Think of these as arrows pointing in 13D space.
  SAM asks: "How different are the DIRECTIONS?"

Simplified 2D example:
  
  Target: (3, 4)     Predicted: (6, 8)
  
  These point in the SAME direction (angle = 0)!
  SAM = 0 radians (perfect spectral match)
  Even though the magnitudes differ (5 vs 10)!
  
     /|                 /|
    / |                / |
   /  | 4             /  | 8
  /   |              /   |
  -----              -----
    3                  6
    
  Both arrows point at same angle: arctan(4/3) = 53.13 deg
  SAM = 0 degrees = 0 radians
  
  Target: (3, 4)     Predicted: (4, 3)
  
  Different directions!
  
    /               ___
   /              /
  / 53.13 deg    / 36.87 deg
  
  SAM = 53.13 - 36.87 = 16.26 degrees = 0.284 radians
```

### Why SAM Matters for Remote Sensing

```
SAM'S UNIQUE VALUE
====================

In remote sensing, SPECTRAL SIGNATURE is everything!

Each material has a unique spectral fingerprint:
  Water:       low in all bands, very low in infrared
  Vegetation:  low red, HIGH near-infrared
  Bare soil:   moderate everywhere, high in SWIR
  Urban:       high in visible, moderate in infrared
  
  Band:   B1  B2  B3  B4  B5  B6  B7  B8  B9 B10 B11 B12 B13
  
  Veg:    |   |   |   |   ##  ##  ##  ##  |   |   #   #   |
  Water:  |   |   |   |   |   |   |   |   |   |   |   |   |
  Soil:   ##  ##  ##  ##  ##  ##  ##  ##  ##  ##  ##  ##  ##
  
  (#=high, |=low)

If cloud removal changes the spectral SHAPE:
  Before: pixel identified as "vegetation" 
  After:  pixel might be misidentified as "soil"!
  
  This would break downstream applications:
  - Crop classification
  - Land cover mapping
  - Change detection
  - Vegetation health monitoring
  
MAE/PSNR might look fine (pixel values are close),
but SAM would catch the spectral shape distortion!

SAM is INVARIANT to brightness:
  A darker version of vegetation still has SAM = 0
  because the spectral SHAPE is preserved.
  This is important when clouds cast shadows.
```

### SAM in the Code

```python
def get_sam(y_true, y_predict):
    """Computes the SAM array."""
    mat = tf.multiply(y_true, y_predict)
    mat = tf.reduce_sum(mat, 1)
    mat = tf.div(mat, K.sqrt(tf.reduce_sum(
        tf.multiply(y_true, y_true), 1)))
    mat = tf.div(mat, K.sqrt(tf.reduce_sum(
        tf.multiply(y_predict, y_predict), 1)))
    mat = tf.acos(K.clip(mat, -1, 1))

    return mat


def cloud_mean_sam(y_true, y_predict):
    """Computes the SAM over the full image."""
    mat = get_sam(y_true[:, 0:13, :, :], y_predict[:, 0:13, :, :])
    return tf.reduce_mean(mat)
```

```
SAM COMPUTATION STEP BY STEP
==============================

The formula for the angle between two vectors a and b:

  angle = arccos( (a . b) / (|a| * |b|) )
  
  where:
    a . b = dot product = sum(a_i * b_i)
    |a| = magnitude = sqrt(sum(a_i^2))
    |b| = magnitude = sqrt(sum(b_i^2))

Step 1: DOT PRODUCT
  mat = tf.multiply(y_true, y_predict)
    Element-wise multiplication: a_i * b_i for all i
    Shape: [batch, 13, H, W]
    
  mat = tf.reduce_sum(mat, 1)
    Sum across bands (axis=1): sum(a_i * b_i)
    Shape: [batch, H, W]
    Result: dot product at every pixel

Step 2: MAGNITUDE OF TRUE
  tf.reduce_sum(tf.multiply(y_true, y_true), 1)
    = sum(a_i^2) across bands
  K.sqrt(...) = |a| (magnitude per pixel)

Step 3: MAGNITUDE OF PREDICTED
  tf.reduce_sum(tf.multiply(y_predict, y_predict), 1)
    = sum(b_i^2) across bands
  K.sqrt(...) = |b| (magnitude per pixel)

Step 4: COSINE OF ANGLE
  mat = dot_product / (|a| * |b|)
    = cos(angle) at every pixel
  
Step 5: ANGLE
  mat = tf.acos(K.clip(mat, -1, 1))
    arccos to get the angle in RADIANS
    K.clip ensures input stays in [-1, 1]
    (floating point errors could give 1.00001, 
     which would make arccos crash)
    
  Result: SAM value at every pixel
  Shape: [batch, H, W]

Step 6: AVERAGE (in cloud_mean_sam)
  tf.reduce_mean(mat)
  Average SAM across all pixels and batch

SAM = 0 means perfect spectral preservation
SAM > 0 means spectral distortion (worse = higher)
```

### SAM Scale Reference

```
SAM QUALITY SCALE
==================

SAM is in RADIANS (can convert to degrees with * 180/pi):

  SAM (rad)   SAM (deg)   Quality
  ---------   ---------   -------
  0.00        0.0         Perfect spectral match
  0.01-0.03   0.6-1.7     Excellent
  0.03-0.07   1.7-4.0     Good
  0.07-0.15   4.0-8.6     Fair
  0.15-0.30   8.6-17.2    Poor (spectral distortion visible)
  > 0.30      > 17.2      Very poor (spectra significantly altered)
  
  DSen2-CR typically achieves SAM < 0.05 radians (good to excellent).
```

---

## 9.7 Split Metrics: Clear vs Covered Evaluation

### Why Split the Evaluation?

Cloud removal must do TWO things simultaneously:

1. **Remove clouds** (reconstruct hidden areas)
2. **Preserve clear areas** (don't damage what's already good)

These are very different tasks, and a single metric blends them together:

```
WHY SPLIT EVALUATION MATTERS
===============================

Scenario: Image is 50% cloudy, 50% clear

  +------------------+
  | @@@@@@  ######   |   @ = cloud covered
  | @@@@@@  ######   |   # = clear
  | @@@@@@  ######   |
  | @@@@@@  ######   |
  +------------------+

Full-image MAE = 0.04

But what if:
  MAE on cloudy part  = 0.07 (cloud removal has errors)
  MAE on clear part   = 0.01 (clear area is well preserved)
  Average = (0.07 + 0.01) / 2 ~ 0.04

Or alternatively:
  MAE on cloudy part  = 0.04 (decent cloud removal)
  MAE on clear part   = 0.04 (clear area is damaged!)
  Average = 0.04

Both give the same overall MAE, but the second case 
is MUCH WORSE: the network is damaging clear areas!

Split metrics reveal this difference.
```

### The Two Split Regions

```
COVERED vs CLEAR REGIONS
==========================

COVERED (cloud_cloudshadow_mask = 1):
  Pixels where clouds or cloud shadows were detected.
  The network must RECONSTRUCT these from scratch.
  Compare: predicted vs ground_truth (cloud-free target)
  
  This measures: "How good is the cloud removal?"

CLEAR (clearmask = 1 - cloud_cloudshadow_mask):
  Pixels that were NOT cloudy.
  The network should PRESERVE these unchanged.
  Compare: predicted vs cloudy_input (the original clear pixels)
  
  This measures: "Does the network damage clear areas?"
  
  NOTE: clear regions compare predicted to the CLOUDY INPUT,
  not the ground truth! Because the cloudy input IS the 
  ground truth for clear pixels --- they were never obscured.
```

### Covered MAE (Cloud Removal Quality)

```python
def cloud_mean_absolute_error_covered(y_true, y_pred):
    """Computes the MAE over the covered image parts."""
    cloud_cloudshadow_mask = y_true[:, -1:, :, :]
    predicted = y_pred[:, 0:13, :, :]
    target = y_true[:, 0:13, :, :]

    if K.sum(cloud_cloudshadow_mask) == 0:
        return 0.0

    ccmaec = cloud_cloudshadow_mask * K.abs(predicted - target)
    ccmaec = K.sum(ccmaec) / (K.sum(cloud_cloudshadow_mask) * 13)

    return ccmaec
```

```
COVERED MAE BREAKDOWN
=======================

Step 1: Get the cloud mask
  cloud_cloudshadow_mask = y_true[:, -1:, :, :]
  The LAST channel of y_true is the binary cloud mask.
  1 = cloudy pixel, 0 = clear pixel

Step 2: Get predictions and target
  predicted = y_pred[:, 0:13, :, :]  (network output)
  target = y_true[:, 0:13, :, :]     (cloud-free truth)

Step 3: Check for clouds
  if K.sum(cloud_cloudshadow_mask) == 0:
      return 0.0
  If there are NO cloudy pixels, return 0 (nothing to evaluate)

Step 4: Masked error
  ccmaec = cloud_cloudshadow_mask * K.abs(predicted - target)
  
  This is element-wise:
  - Where mask = 1 (cloudy): error is kept
  - Where mask = 0 (clear): error is zeroed out
  
  Only errors under clouds are counted!

Step 5: Normalized average
  K.sum(ccmaec) / (K.sum(cloud_cloudshadow_mask) * 13)
  
  Divide by the NUMBER of cloudy pixels times 13 bands.
  This gives the average error per cloudy pixel per band.
  
  Without the "* 13": error would be 13x too high because
  we sum across 13 bands but only count spatial cloud pixels.
```

### Clear MAE (Preservation Quality)

```python
def cloud_mean_absolute_error_clear(y_true, y_pred):
    """Computes the MAE over the clear image parts."""
    clearmask = K.ones_like(y_true[:, -1:, :, :]) - y_true[:, -1:, :, :]
    predicted = y_pred[:, 0:13, :, :]
    input_cloudy = y_pred[:, -14:-1, :, :]

    if K.sum(clearmask) == 0:
        return 0.0

    clti = clearmask * K.abs(predicted - input_cloudy)
    clti = K.sum(clti) / (K.sum(clearmask) * 13)

    return clti
```

```
CLEAR MAE BREAKDOWN
=====================

Step 1: Create the CLEAR mask (inverse of cloud mask)
  clearmask = 1 - cloud_cloudshadow_mask
  1 = clear pixel, 0 = cloudy pixel

Step 2: Get prediction and CLOUDY INPUT
  predicted = y_pred[:, 0:13, :, :]     (network output)
  input_cloudy = y_pred[:, -14:-1, :, :] (original cloudy input!)
  
  CRITICAL DIFFERENCE: 
  Covered MAE compares:  predicted vs TARGET (cloud-free truth)
  Clear MAE compares:    predicted vs INPUT (cloudy original)
  
  For clear pixels, the input IS already correct.
  We want: predicted == input (don't change clear pixels!)

Step 3: Zero out cloudy regions, keep clear
  clti = clearmask * |predicted - input|
  
Step 4: Normalize
  K.sum(clti) / (K.sum(clearmask) * 13)
  
  Average error per clear pixel per band.
  
Ideal value: 0.0 (network passes clear pixels unchanged)
Any value > 0: network is modifying clear areas (bad!)
```

### Split SAM Metrics

The same split logic applies to SAM:

```
SPLIT SAM METRICS
==================

cloud_mean_sam_covered:
  SAM computed ONLY on cloudy pixels
  predicted vs target
  "Is the spectral reconstruction good under clouds?"
  
cloud_mean_sam_clear:
  SAM computed ONLY on clear pixels
  predicted vs cloudy_input
  "Are clear area spectra preserved?"
  
The ideal cloud removal system:
  - SAM_covered is low (good spectral reconstruction)
  - SAM_clear is very low or zero (clear areas unchanged)
  
If SAM_clear > 0:
  The network is altering spectral signatures of 
  pixels that didn't even need correction!
  This could mislead downstream analysis.
```

---

## 9.8 The Complete Metrics List

### All 12 Monitoring Metrics

```python
# From dsen2cr_main.py:
metrics = [
    img_met.carl_error,                           # CARL loss
    img_met.cloud_mean_absolute_error,             # MAE (full)
    img_met.cloud_mean_squared_error,              # MSE (full)
    img_met.cloud_mean_sam,                        # SAM (full)
    img_met.cloud_mean_absolute_error_clear,       # MAE (clear only)
    img_met.cloud_psnr,                            # PSNR
    img_met.cloud_root_mean_squared_error,         # RMSE (full)
    img_met.cloud_bandwise_root_mean_squared_error,# RMSE (per-band)
    img_met.cloud_mean_absolute_error_covered,     # MAE (covered only)
    img_met.cloud_ssim,                            # SSIM
    img_met.cloud_mean_sam_covered,                # SAM (covered only)
    img_met.cloud_mean_sam_clear                   # SAM (clear only)
]
```

```
COMPLETE METRIC REFERENCE
===========================

Full Image Metrics (all pixels):
  MAE    cloud_mean_absolute_error         lower = better
  MSE    cloud_mean_squared_error          lower = better
  RMSE   cloud_root_mean_squared_error     lower = better
  bRMSE  cloud_bandwise_root_mean_squared  lower = better
  PSNR   cloud_psnr                        HIGHER = better
  SSIM   cloud_ssim                        HIGHER = better
  SAM    cloud_mean_sam                     lower = better
  CARL   carl_error                        lower = better

Split Metrics (by region):
  MAE_cov   cloud_mean_absolute_error_covered    lower = better
  MAE_clr   cloud_mean_absolute_error_clear      lower = better
  SAM_cov   cloud_mean_sam_covered               lower = better
  SAM_clr   cloud_mean_sam_clear                 lower = better

  Full = Clear + Covered combined
  "cov" = covered regions only (under clouds)
  "clr" = clear regions only (no clouds)
  
  MAE_cov >> MAE_clr: normal (clouds are harder)
  MAE_clr ~ 0: great (clear areas preserved)
  MAE_clr >> 0: bad (network damages clear areas)

Which direction is "better":
  MAE:   lower (0 = perfect)
  MSE:   lower (0 = perfect)
  RMSE:  lower (0 = perfect)
  bRMSE: lower (0 = perfect)
  CARL:  lower (0 = perfect)
  SAM:   lower (0 = perfect angle match)
  PSNR:  HIGHER (infinity = perfect)  <-- opposite!
  SSIM:  HIGHER (1.0 = perfect match) <-- opposite!
```

---

## 9.9 CARL as Both Loss and Metric

### CARL's Dual Role

CARL is used both for training (as the loss function) AND for evaluation 
(as a metric). This is worth understanding:

```
CARL: LOSS vs METRIC
======================

During TRAINING:
  CARL is the OBJECTIVE --- the number the optimizer 
  tries to minimize by adjusting weights.
  Gradients are computed with respect to CARL.
  
During EVALUATION:
  CARL is just another number to report.
  It's computed alongside MAE, SSIM, etc.
  But now it describes quality, not driving optimization.
  
Why include CARL as a metric too?
  - Allows comparing training loss with evaluation performance
  - Shows whether the metric the network optimized for 
    correlates with other quality measures
  - Useful for debugging: if CARL is low but SSIM is also 
    low, the loss function might not capture everything
    
CARL re-stated without the cloud mask trick:

  CARL = mean( clear_mask * |pred - input| 
             + cloud_mask * |pred - target| )
       + lambda * mean( |pred - target| )
       
  First term: region-specific error (clear vs cloudy)
  Second term: global regularization toward target
  
  During evaluation, this gives a balanced view of 
  clear preservation AND cloud removal quality.
```

---

## 9.10 The Prediction Evaluation Pipeline

### How Metrics Are Generated at Prediction Time

```
PREDICTION EVALUATION FLOW
=============================

For each test image:

Step 1: LOAD
  DataGenerator provides (data, y) pair
  data = [cloudy_optical, SAR]
  y = [target_with_cloud_mask]

Step 2: EVALUATE (test_on_batch)
  eval_results = model.test_on_batch(data, y)
  
  This runs:
    1. Forward pass (prediction)
    2. Compute ALL 12 metrics
    3. Return list of metric values
    
  eval_results = [carl, mae, mse, sam, mae_clear, psnr,
                  rmse, brmse, mae_covered, ssim, 
                  sam_covered, sam_clear]

Step 3: LOG
  eval_writer.writerow(eval_results)
  
  Writes one row per test image to eval.csv

Step 4: PREDICT (predict_on_batch)
  predicted = model.predict_on_batch(data)
  
  Returns the raw prediction array
  Shape: [1, 27, 128, 128]
  
Step 5: VISUALIZE (process_predicted)
  Generate PNG preview images for visual inspection
```

### The eval.csv Output

```
EVALUATION CSV FORMAT
======================

eval.csv content:

carl_error, cloud_mae, cloud_mse, cloud_sam, mae_clear, 
  cloud_psnr, cloud_rmse, cloud_brmse, mae_covered, 
  cloud_ssim, sam_covered, sam_clear

0.0421, 0.0312, 0.0018, 0.0423, 0.0089, 34.21, 
  0.0423, 0.0401, 0.0534, 0.9123, 0.0612, 0.0234

0.0389, 0.0298, 0.0015, 0.0389, 0.0075, 35.12, 
  0.0389, 0.0371, 0.0502, 0.9234, 0.0578, 0.0198
...

Each row = one test scene
Each column = one metric

To get the OVERALL performance, average all rows:
  mean_PSNR = mean(column 6) = e.g., 34.5 dB
  mean_SSIM = mean(column 10) = e.g., 0.92
  
These averages are what the paper reports.
```

---

## 9.11 How to Read the Results

### Interpreting Metric Values

```
READING THE NUMBERS
=====================

Example eval.csv entry for one scene:

  CARL:        0.0421     (combined loss, lower = better)
  MAE:         0.0312     (avg pixel error ~ 62 reflectance units)
  MSE:         0.0018     (squared error, hard to interpret)
  RMSE:        0.0423     (~ 85 reflectance units avg error)
  bRMSE:       0.0401     (similar, per-band averaged)
  PSNR:        34.21 dB   (very good! > 30 is standard)
  SSIM:        0.9123     (excellent structural similarity)
  SAM:         0.0423 rad (~ 2.4 deg, good spectral fidelity)
  
  MAE_clear:   0.0089     (clear areas barely changed -- great!)
  MAE_covered: 0.0534     (clouds harder to reconstruct)
  SAM_clear:   0.0234 rad (clear spectra well preserved)
  SAM_covered: 0.0612 rad (cloud spectra harder to get right)
  
  Observations:
  1. Clear metrics << Covered metrics
     Cloud removal is harder than preservation (expected)
  
  2. SSIM ~ 0.91
     Strong structural similarity to ground truth
     
  3. SAM_clear ~ 0.02
     Network barely alters clear area spectra (good!)
  
  4. PSNR ~ 34 dB
     Very good signal quality
```

### Metric Relationships

```
HOW METRICS RELATE TO EACH OTHER
===================================

MAE, MSE and RMSE:
  All measure pixel-level error
  MSE = average of MAE^2-ish (not exactly)
  RMSE = sqrt(MSE) ~ same scale as MAE
  If RMSE >> MAE: some pixels have large errors (outliers)
  If RMSE ~ MAE: errors are uniform
  
PSNR and RMSE:
  PSNR = 20 * log10(10000 / (RMSE * 2000))
  Direct mathematical relationship
  Lower RMSE = higher PSNR always
  
SSIM and MAE:
  Often correlated but can diverge
  Low MAE + Low SSIM = blurry output (common failure mode)
  Low MAE + High SSIM = good output
  
SAM and MAE:
  Can be independent!
  Low MAE + high SAM: pixels are close but spectra distorted
  High MAE + low SAM: pixels are scaled but spectra correct
  
Split metrics:
  MAE = weighted average of MAE_clear and MAE_covered
  Weights proportional to number of clear/covered pixels
  
  Full_MAE ~ (n_clear * MAE_clear + n_covered * MAE_covered) 
             / (n_clear + n_covered)
```

---

## 9.12 What "Good" Results Look Like

### Benchmarking DSen2-CR

```
TYPICAL DSen2-CR PERFORMANCE
===============================

Based on the paper (Meraner et al., 2020):

Metric          DSen2-CR    Interpretation
------          --------    --------------
MAE             ~0.02-0.04  Very low pixel error
RMSE            ~0.03-0.05  Consistent with low MAE
PSNR            ~30-35 dB   Very good to excellent
SSIM            ~0.88-0.95  High structural fidelity
SAM             ~0.03-0.06  Good spectral preservation
MAE_clear       ~0.005-0.01 Excellent clear preservation
MAE_covered     ~0.04-0.08  Good cloud reconstruction
SAM_clear       ~0.01-0.03  Spectra barely affected

These vary by scene: 
  Easy (thin clouds, small coverage): better numbers
  Hard (thick clouds, 90% coverage): worse numbers
  
Performance also varies by land cover:
  Water:     easier (uniform spectra)
  Forest:    moderate
  Urban:     harder (complex spatial structure)
  Snow/ice:  hardest (easily confused with clouds!)
```

### Comparing with Baseline Methods

```
COMPARISON WITH ALTERNATIVES
===============================

The paper compares DSen2-CR against several baselines:

1. CLOUDY INPUT (no processing):
   Just use the cloudy image as-is
   Clear areas: MAE=0 (already correct)
   Covered areas: MAE very high (clouds present!)
   Overall: poor (the whole point is to remove clouds)

2. SAR-ONLY PREDICTION:
   Use only SAR to predict optical image
   Reasonable for simple scenes
   Poor spectral detail (SAR has 2 bands vs 13)
   
3. OPTICAL-ONLY:
   Use only cloudy optical input (no SAR)
   Good for thin clouds, poor for thick
   Cannot hallucinate what SAR reveals
   
4. DSen2-CR (SAR + optical FUSION):
   Best overall performance
   Combines SAR's cloud-penetration with
   optical's spectral detail
   Key advantage: SAR provides information 
   about the ground UNDER the cloud

   SAR-only       Optical-only   DSen2-CR
   MAE: ~0.06     MAE: ~0.04     MAE: ~0.03
   SSIM: ~0.75    SSIM: ~0.85    SSIM: ~0.92
   SAM: ~0.10     SAM: ~0.05     SAM: ~0.04
   
   Fusion clearly wins on all metrics!
```

---

## 9.13 The Visual Outputs: process_predicted

### Beyond Numbers: Visual Inspection

Numbers alone can be misleading. The code also generates visual outputs for 
human inspection:

```
VISUAL OUTPUT FILES
====================

For each predicted scene, 6 images are generated:

1. inputsar.png
   SAR composite (VV, VH channels)
   Shows what the radar sees
   Cloud-free but grainy, no spectral info
   
2. input.png
   Cloudy optical input (RGB composite)
   What the network receives
   Shows where clouds are
   
3. inputtarg.png
   Cloud-free ground truth (RGB composite)
   What we're trying to reconstruct
   The "correct answer"
   
4. inputpred.png
   Network prediction (RGB composite)
   The cloud removal result
   Compare this to inputtarg.png!
   
5. inputbr.png
   Brightened version of input/prediction
   Enhanced contrast for easier visual comparison
   
6. cloudmask.png
   Binary cloud/shadow mask
   White = detected cloud/shadow
   Black = clear
   Shows which areas needed reconstruction

Visual comparison layout:
  +----------+  +----------+  +----------+
  |  SAR     |  |  Cloudy  |  |  Ground  |
  |  Input   |  |  Input   |  |  Truth   |
  +----------+  +----------+  +----------+
  
  +----------+  +----------+  +----------+
  |  Cloud   |  | Network  |  |Brightened|
  |  Mask    |  |Prediction|  |  Views   |
  +----------+  +----------+  +----------+
  
When prediction ~ ground truth: SUCCESS!
When visible artifacts remain: needs more training/data
```

---

## 9.14 Understanding Metric Limitations

### No Metric Is Perfect

```
METRIC LIMITATIONS
====================

MAE / MSE / RMSE:
  PROBLEM: Pixel-level metrics reward BLURRY outputs.
  A blurry prediction averages out errors.
  The average pixel is close, but no pixel is truly right.
  
  |Blurry pred|           |Goal truth|
  |  ========  |           |  ####    |
  |  ========  |           |    ####  |
  |  ========  |           |  ####    |
  
  MAE is low, but the image is useless for analysis.

PSNR:
  PROBLEM: Logarithmic scale can mask differences.
  Going from 30 to 31 dB seems small but is a 
  significant RMSE reduction (~12% improvement).
  Going from 40 to 41 dB is even more significant 
  but looks the same on the dB scale.

SSIM:
  PROBLEM: Inherently LOCAL metric.
  Computed on small windows (11x11).
  Can miss large-scale structural problems.
  Also: high SSIM doesn't guarantee spectral accuracy.
  SSIM was designed for grayscale/RGB, not 13-band imagery.

SAM:
  PROBLEM: Invariant to brightness.
  A prediction that's 50% too bright everywhere 
  would get SAM = 0 (perfect!) because the spectral
  SHAPE is preserved. But the absolute values are wrong!
  That's why we need MAE too.

SPLIT METRICS:
  PROBLEM: Cloud mask accuracy matters.
  If the cloud mask misses some cloudy pixels, those 
  pixels are evaluated as "clear" (compared to cloudy 
  input, not target). This could hide errors.
  Conversely, if clear pixels are falsely marked as 
  cloudy, they're compared to a target that should 
  match the input anyway, so it's less problematic.
  
THE BOTTOM LINE:
  No single metric tells the complete story.
  That's precisely why DSen2-CR uses TWELVE metrics!
  If all twelve are good, we can be confident.
```

---

## 9.15 Normalized vs De-normalized Values

### A Common Source of Confusion

```
NORMALIZATION AND METRICS
===========================

During training, data is NORMALIZED:
  Optical: pixel_value / 2000 --> range roughly [0, 5]
  SAR: clipped and scaled --> range roughly [0, 2]

Some metrics work on normalized values:
  MAE, MSE, RMSE, CARL, bRMSE --> computed on [0, 5] range
  
Some metrics DE-NORMALIZE first:
  PSNR and SSIM --> multiply by 2000 before computing
  
  cloud_psnr:   y_true *= 2000; y_predict *= 2000
  cloud_ssim:   y_true *= 2000; y_pred *= 2000
  
Why the difference?

  PSNR NEEDS the original scale:
    PSNR = 20 * log10(MAX_VAL / RMSE)
    MAX_VAL must be the true maximum (10000)
    RMSE must be in the same units (reflectance)
    If normalized: MAX_VAL=5, RMSE~0.04
      PSNR = 20*log10(5/0.04) = 20*2.097 = 41.9 dB (wrong scale!)
    If de-normalized: MAX_VAL=10000, RMSE~80
      PSNR = 20*log10(10000/80) = 20*2.097 = 41.9 dB (same number!)
    Actually same result here, but the code explicitly 
    de-normalizes to be unambiguous and standard.
    
  SSIM NEEDS the original scale:
    tf.image.ssim(y_true, y_pred, max_val=10000.0)
    Internal constants C1, C2 depend on max_val.
    Wrong max_val = wrong SSIM value!
    
  MAE doesn't care:
    Normalized MAE = 0.04
    De-normalized MAE = 80
    Both are valid; just different scales.
    The code reports normalized MAE.

SAM doesn't need de-normalization:
  SAM measures angles, which are scale-invariant.
  Multiplying all values by 2000 doesn't change the angle.
```

---

## 9.16 The Metrics During Training vs Prediction

### Two Different Evaluation Contexts

```
TRAINING METRICS vs PREDICTION METRICS
=========================================

DURING TRAINING (each batch):

  model.fit_generator() computes ALL 12 metrics:
  
  Batch 1: CARL=0.085 MAE=0.042 PSNR=32.1 SSIM=0.89 ...
  Batch 2: CARL=0.081 MAE=0.040 PSNR=32.4 SSIM=0.90 ...
  ...
  
  Epoch-end validation:
  val_CARL=0.078 val_MAE=0.038 val_PSNR=33.0 val_SSIM=0.91 ...
  
  These metrics are logged by:
    CSVLogger (per epoch)
    CSV_NBatchLogger (per batch)
    NBatchLogger (per batch)
    TensorBoard (visualized)
    
  Purpose: MONITOR training progress
  Are metrics improving? Is the network learning?

DURING PREDICTION (each test image):

  model.test_on_batch() computes same 12 metrics:
  
  Scene 1: CARL=0.042 MAE=0.031 PSNR=34.2 SSIM=0.91 ...
  Scene 2: CARL=0.039 MAE=0.030 PSNR=35.1 SSIM=0.92 ...
  ...
  
  Logged to eval.csv
  
  Purpose: EVALUATE final performance
  How well does the trained model actually perform?

Key differences:
  Training metrics:
    - Computed on CROPS (128x128)
    - WITH data augmentation
    - Averaged over many batches
    - Change as weights update
    
  Prediction metrics:
    - Computed on FULL images
    - NO data augmentation
    - One value per test scene
    - Fixed (weights don't change)
    
  Prediction metrics are the "final answer".
  Training metrics show the learning journey.
```

---

## 9.17 Aggregating Results Across Scenes

### From Per-Scene to Overall Performance

```
AGGREGATING TEST RESULTS
==========================

eval.csv has one row per test scene:

  Scene    PSNR    SSIM    SAM     MAE
  -----    ----    ----    ----    ----
  001      34.21   0.912   0.042   0.031
  002      35.12   0.923   0.039   0.030
  003      28.45   0.834   0.078   0.054
  004      36.78   0.945   0.031   0.022
  005      32.56   0.889   0.051   0.038
  ...
  
Overall performance = MEAN across all scenes:
  Mean PSNR = 33.42 dB
  Mean SSIM = 0.901
  Mean SAM  = 0.048
  Mean MAE  = 0.035
  
Standard deviation shows consistency:
  PSNR std = 3.2 dB  (some scenes much harder)
  SSIM std = 0.04    (fairly consistent)
  
Scene 003 stands out: PSNR=28.45 (worst)
  Probably heavy cloud coverage or complex scene.

Histogram of PSNR across all test scenes:

  Count
  |
  |        ####
  |      ########
  |    ############
  |  ################
  | ##################
  +---+---+---+---+---+---> PSNR (dB)
     25   30   35   40   45
     
  The distribution shows that most scenes achieve
  30-35 dB, with some outliers on both sides.
```

---

## 9.18 Understanding Error Maps

### Spatial Distribution of Errors

```
ERROR MAPS: WHERE ARE THE ERRORS?
====================================

Beyond a single number, we can visualize 
WHERE the errors are in the image:

Error Map = |predicted - target| at each pixel

  Ground Truth:         Prediction:         Error Map:
  +---------------+    +---------------+    +---------------+
  | Forest  Lake  |    | Forest  Lake  |    | . . .   . . . |
  | Forest  Lake  |    | Forest  Lake  |    | . . .   . . . |
  | ----edge----- |    | ---edge------ |    | . . XXXXX . . |
  | Field  Road   |    | Field  Road   |    | . . .   . . . |
  | Field  Road   |    | Field  Road   |    | . . .   . . . |
  +---------------+    +---------------+    +---------------+
  
  X = high error, . = low error
  
  Errors are often concentrated at:
  1. CLOUD EDGES: transition between cloud and clear
  2. COMPLEX STRUCTURES: urban areas, coastlines
  3. THIN CLOUDS: partially transparent, hard to detect
  4. CLOUD SHADOWS: dark areas adjacent to clouds
  
  The cloud mask determines which pixels are 
  in the "covered" vs "clear" categories for 
  split metrics. Misclassified cloud edges 
  can cause noise in split metric values.
```

---

## 9.19 Summary: The Complete Metric Framework

```
PART 9 SUMMARY
================

1. TWELVE METRICS provide comprehensive quality assessment:
   - 4 pixel-level: MAE, MSE, RMSE, bRMSE
   - 1 signal-quality: PSNR (in dB, higher = better)
   - 1 structural: SSIM (0-1, higher = better)
   - 1 spectral: SAM (in radians, lower = better)
   - 1 combined: CARL (the training loss)
   - 4 split: MAE_clear, MAE_covered, SAM_clear, SAM_covered

2. SPLIT METRICS separate cloud removal quality from 
   clear area preservation:
   - Covered: predicted vs target (reconstruction quality)
   - Clear: predicted vs input (preservation quality)

3. Each metric has LIMITATIONS:
   - MAE/MSE reward blurriness
   - PSNR is scale-dependent  
   - SSIM is local, designed for grayscale
   - SAM ignores brightness
   That's why ALL metrics are needed together.

4. NORMALIZATION matters:
   - MAE/MSE/RMSE use normalized [0,5] values
   - PSNR/SSIM de-normalize to [0,10000] first
   - SAM is scale-invariant

5. The PREDICTION PIPELINE generates:
   - eval.csv: per-scene numerical metrics
   - Visual outputs: 6 PNG files per scene
   - Overall performance: mean across all test scenes

6. Good DSen2-CR performance:
   - PSNR > 30 dB
   - SSIM > 0.88
   - SAM < 0.06 radians
   - MAE_clear near zero (clear areas preserved)

7. DATA FUSION (SAR+optical) consistently outperforms 
   single-source approaches on ALL metrics.
```

---

## Coming Up in Part 10: Complete Code Walkthrough

In the final part, we'll walk through every file in the codebase 
line by line, connecting everything from Parts 1--9:

- Main entry point: `dsen2cr_main.py` from top to bottom
- Network architecture: `dsen2cr_network.py` layer by layer
- Training and prediction: `dsen2cr_tools.py` function by function
- Data loading: `tools/dataIO.py` and the DataGenerator class
- All metrics: `tools/image_metrics.py` formula by formula
- Feature detection: `tools/feature_detectors.py` cloud masking
- Callbacks: `tools/myCallbacks.py` logging system
- PyTorch alternative: `dsen2cr_pytorch_model.py` and how it differs
- How everything connects: the complete execution flow
- Running the code yourself: practical setup guide

---

*End of Part 9: Evaluation Metrics --- How We Measure Success*
