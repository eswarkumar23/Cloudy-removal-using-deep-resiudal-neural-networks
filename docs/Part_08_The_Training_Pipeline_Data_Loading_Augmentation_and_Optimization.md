# Part 8: The Training Pipeline --- Data Loading, Augmentation and Optimization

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
| **8** | **The Training Pipeline: Data Loading, Augmentation & Optimization** | **You Are Here** |
| 9 | Evaluation Metrics: How We Measure Success | Next |
| 10 | Complete Code Walkthrough: Line-by-Line Explanation | Upcoming |

---

## Chapter Overview

In Parts 5--7, we learned the network architecture, how data is prepared, and 
how CARL measures prediction quality. Now it's time to connect everything 
into the **training pipeline** --- the complete system that takes an untrained 
network and transforms it into a cloud removal expert.

Training a neural network involves far more than just running data through the 
model. There are optimizers, learning rates, callbacks, checkpoints, multi-GPU 
strategies, random seeds, and many design decisions that affect whether training 
succeeds or fails.

This part covers:

- The complete training pipeline from start to finish
- How the optimizer works: from SGD to Adam to Nadam
- Momentum, adaptive learning rates, and Nesterov acceleration
- Learning rate selection: why 7e-5 was chosen
- Keras callbacks: ModelCheckpoint, CSVLogger, TensorBoard
- Custom callbacks: NBatchLogger and CSV_NBatchLogger
- Multi-GPU training and how data is distributed
- Random seeds for reproducibility
- The fit_generator pattern for large datasets
- Training for 8 epochs: why stop there?
- Resuming training from checkpoints
- The prediction pipeline at inference time

---

## 8.1 The Big Picture: Training Pipeline Overview

### The Complete Flow

Before diving into details, let's see the entire training pipeline at once:

```
THE COMPLETE TRAINING PIPELINE
=================================

  +------ dsen2cr_main.py ------+
  |                              |
  | 1. Set hyperparameters       |
  | 2. Configure TensorFlow      |
  | 3. Set random seeds          |
  | 4. Build model               |
  | 5. Compile model             |
  | 6. Load file lists           |
  +-------------|----------------+
                |
                v    
  +------ dsen2cr_tools.py ------+
  |  train_dsen2cr()             |
  |                              |
  | 7.  Save model metadata      |
  | 8.  Initialize callbacks     |
  | 9.  Create training generator|
  | 10. Create validation gen    |
  | 11. Resume if checkpoint     |
  | 12. model.fit_generator()    |
  +-------------|----------------+
                |
                v
  +------ Keras Training Loop ---+
  |  For epoch in range(8):      |
  |    For batch in generator:   |
  |      prediction = model(X)   |
  |      loss = CARL(y, pred)    |
  |      grads = backprop(loss)  |
  |      weights -= lr * grads   |
  |    Run validation            |
  |    Call callbacks             |
  |    Save checkpoint           |
  +------------------------------+
```

### What Happens When You Run the Code

```
EXECUTION SEQUENCE
===================

$ python dsen2cr_main.py

1. SETUP PHASE (~5 seconds)
   - Parse arguments (--predict or --resume)
   - Set all hyperparameters 
   - Configure GPU memory (allow_growth=True)
   - Set random seeds (42 for reproducibility)
   
2. MODEL BUILDING (~10 seconds)
   - Construct DSen2-CR network
   - 16 residual blocks, 256 features, 3x3 kernels
   - Compile with Nadam optimizer and CARL loss
   - Print "Model compiled successfully!"
   
3. DATA LOADING (~2 seconds)
   - Read CSV file listing all training/val/test images
   - Print counts: "Number of train files: XXXX"
   
4. TRAINING (~hours to days)
   - Create DataGenerators for train and validation
   - Initialize callbacks (checkpointing, logging)
   - Run model.fit_generator() for 8 epochs
   - Each epoch: process all training batches
   - After each epoch: run validation, save checkpoint
   
5. COMPLETE
   - All 8 checkpoints saved
   - Training logs saved as CSV
   - TensorBoard logs saved
```

---

## 8.2 Optimizers: From Basic to Advanced

### What Is an Optimizer?

An optimizer is the algorithm that updates the network's weights based on 
the gradients computed by backpropagation:

```
THE OPTIMIZER'S JOB
====================

  After backpropagation computes gradients:
  
  gradient = dLoss/dWeight
  
  This tells us: "If I increase this weight slightly, 
  the loss will change by THIS MUCH in THIS DIRECTION"
  
  The optimizer uses this gradient to update the weight:
  
  new_weight = old_weight - (something based on gradient)
  
  The "something" is what differentiates optimizers.
  Simple ones just use the gradient directly.
  Advanced ones use history, momentum, and adaptation.
```

### Level 1: Stochastic Gradient Descent (SGD)

The simplest optimizer:

```
SGD: STOCHASTIC GRADIENT DESCENT
==================================

  Update rule:
    weight = weight - learning_rate * gradient
    
  Example:
    weight = 3.5
    gradient = 0.8 (loss increases when weight increases)
    learning_rate = 0.01
    
    new_weight = 3.5 - 0.01 * 0.8 = 3.5 - 0.008 = 3.492
    
  The weight moved SLIGHTLY in the direction that 
  REDUCES the loss.
  
  Problems with SGD:
  1. SLOW: Same speed in all directions
  2. NOISY: Each batch gives a noisy gradient estimate
  3. STUCK: Can get trapped in local minima
  4. SENSITIVE: Very sensitive to learning rate choice
  
  Think of SGD like walking downhill with a blindfold:
  - You can feel the slope under your feet (gradient)
  - You take small steps downhill (learning_rate)
  - But you might stumble, zigzag, or get stuck
```

### Level 2: SGD with Momentum

Momentum adds "inertia" to the updates, like a ball rolling downhill:

```
SGD WITH MOMENTUM
==================

  Update rule:
    velocity = beta * velocity + gradient
    weight = weight - learning_rate * velocity
    
  beta = momentum coefficient (typically 0.9)
  
  Think of pushing a ball downhill:
  
  Without momentum (SGD):
    Step 1: roll a bit right
    Step 2: roll a bit left  (gradient changed)
    Step 3: roll a bit right (gradient changed back)
    --> Zigzag pattern, slow progress!
    
       ->
      <--
       ->
      <--
       ->    Very slow net progress -->
      <--
      
  With momentum:
    Step 1: roll right, accumulate speed
    Step 2: gradient says left, but momentum
            keeps going right (with slight left)
    Step 3: smooth forward progress!
    
       ->
        ->
         ->
          ->    Fast, smooth progress ---------->
           ->
           
  The velocity AVERAGES OUT the noisy zigzag gradients,
  keeping only the consistent downhill direction.
```

### Level 3: Adam (Adaptive Moment Estimation)

Adam is the most popular optimizer. It combines momentum with **per-parameter 
adaptive learning rates**:

```
ADAM OPTIMIZER
===============

Adam maintains TWO running averages for each weight:

  m = running average of gradient        (1st moment = "mean")
  v = running average of gradient^2      (2nd moment = "variance")
  
  Update rule (simplified):
    m = beta1 * m + (1-beta1) * gradient
    v = beta2 * v + (1-beta2) * gradient^2
    
    weight = weight - lr * m / (sqrt(v) + epsilon)
    
  What this does:
  
  m / sqrt(v) is the key:
  - If gradient is CONSISTENTLY large:
      m is large, v is large
      m / sqrt(v) ~ sqrt(v) / sqrt(v) = moderate step
      
  - If gradient is CONSISTENTLY small:
      m is small, v is small
      m / sqrt(v) ~ still a reasonable step
      
  - If gradient OSCILLATES (noisy):
      m is small (positives and negatives cancel)
      v is large (squares of oscillations add up)
      m / sqrt(v) is SMALL
      --> Slows down in noisy directions!
      
  - If gradient is STEADY (informative):
      m is large (all pointing same way)
      v is moderate
      m / sqrt(v) is LARGE
      --> Speeds up in consistent directions!
      
  Result: Adam automatically adjusts the effective 
  learning rate for each weight individually!

  DSen2-CR Adam parameters:
    beta1 = 0.9     (momentum decay)
    beta2 = 0.999   (variance decay)
    epsilon = 1e-8  (prevents division by zero)
```

### Level 4: Nadam (Nesterov-Accelerated Adam)

DSen2-CR uses Nadam, which adds one more trick: Nesterov momentum.

```
NADAM: NESTEROV + ADAM
========================

Standard momentum:
  "Look at current position, compute gradient, 
   then take a step based on momentum + gradient"
   
Nesterov momentum:
  "Look AHEAD to where momentum would take you, 
   compute gradient THERE, then correct course"

  Standard:           Nesterov:
  
  Current ---->       Current ---- momentum ---> Look-ahead
  Compute gradient    Compute gradient THERE
  here                Then correct
  
  Standard:            Nesterov:
  "Where am I?         "Where am I GOING?
   What's the slope?    What's the slope THERE?
   Step that way"       Adjust course"
   
  Nesterov is like looking ahead before you step:
  If momentum is taking you toward a cliff,
  Nesterov sees it SOONER and corrects!

In Keras code:
  optimizer = Nadam(lr=7e-5, 
                    beta_1=0.9,      # momentum decay
                    beta_2=0.999,    # variance decay
                    epsilon=1e-8,    # numerical stability
                    schedule_decay=0.004)  # Nadam-specific

Note: PyTorch uses plain Adam (no Nadam available):
  self.optimizer = torch.optim.Adam(
      self.netResNet.parameters(), 
      lr=7*10**-4,   # 10x higher than Keras!
      betas=(0.9, 0.999))
```

### Optimizer Comparison Summary

```
OPTIMIZER EVOLUTION
====================

  SGD:      Basic, slow, noisy
            weight -= lr * gradient
            
  +Momentum: Adds velocity, smoother
              velocity = 0.9*velocity + gradient
              weight -= lr * velocity
              
  Adam:     + Adaptive per-parameter rates
            + Second moment (variance tracking)
            weight -= lr * m / (sqrt(v) + eps)
            
  Nadam:    + Nesterov look-ahead
            Best convergence properties
            Used by DSen2-CR (Keras version)
            
  Each level adds intelligence to the update rule,
  making training faster and more reliable.
```

---

## 8.3 Learning Rate: The Most Important Hyperparameter

### What Is the Learning Rate?

The learning rate (lr) controls the SIZE of weight updates:

```
LEARNING RATE EFFECT
=====================

  Too high (lr = 0.1):
  
  Loss
  |     *
  |  *     *
  | *       *    * 
  |*         *  * *   <-- Bouncing around!
  |           **   *      Never converges
  +-------------------> steps
  
  Too low (lr = 0.000001):
  
  Loss
  |*
  |*
  | *
  | *
  |  *
  |  *                <-- Crawling... will take
  |   *                   forever to converge
  +-------------------> steps
  
  Just right (lr = 7e-5 = 0.00007):
  
  Loss
  |*
  | *
  |  **
  |    ***
  |       ****
  |           ******  <-- Smooth, steady decrease
  +-------------------> steps
```

### Why 7e-5?

```
LEARNING RATE SELECTION: lr = 7e-5
=====================================

7e-5 = 7 x 10^(-5) = 0.00007

This is a VERY small number! Why?

1. LARGE NETWORK (256 features x 16 blocks = millions of params)
   Large networks need small learning rates.
   Each parameter interacts with many others.
   Large steps would destabilize these interactions.
   
2. NADAM OPTIMIZER
   Nadam is already adaptive and uses momentum.
   It effectively amplifies the learning rate for 
   consistent gradients, so a small base lr is fine.
   
3. CARL LOSS IS IN ABSOLUTE VALUES
   CARL uses L1 (absolute) errors, not squared.
   L1 gradient is always +1 or -1 (constant magnitude).
   Without a small lr, constant gradients would cause 
   constant-sized jumps that never settle down.
   
4. EMPIRICAL TUNING
   The researchers likely tried several values:
   
   lr = 1e-3: too high, training unstable
   lr = 1e-4: works but some oscillation
   lr = 7e-5: sweet spot (stable, good convergence)
   lr = 1e-5: too slow, doesn't converge in 8 epochs
   
Note: PyTorch version uses lr = 7e-4 (10x higher!)
  This is because it uses Adam (not Nadam) and the 
  researchers found Adam needs a larger lr in their setup.
  Comment in code: "saw 1e-3 being too large, changed to 7e-4"
```

### No Learning Rate Schedule

An important design choice --- DSen2-CR uses a **constant** learning rate:

```
NO LEARNING RATE SCHEDULE
===========================

Many networks use a schedule that reduces lr over time:
  - Start high (fast initial learning)
  - Gradually decrease (fine-tune later)
  
  lr schedule example:
    Epoch 1-3:  lr = 1e-3
    Epoch 4-6:  lr = 1e-4
    Epoch 7-8:  lr = 1e-5
    
DSen2-CR does NOT do this.
  - lr = 7e-5 from start to finish
  - All 8 epochs use the same learning rate
  
Why no schedule?
  - Nadam already adapts per-parameter
  - Only 8 epochs (not much time for a schedule)
  - The researchers found constant lr works well enough
  - Simpler = fewer things to tune
  
The PyTorch code explicitly notes this:
  # no learning rate schedule is applied, see section 7.1
```

---

## 8.4 Model Compilation: Connecting Everything

### What model.compile() Does

Before training can begin, the model must be "compiled" --- meaning the 
optimizer, loss function, and metrics are connected to the network:

```python
# From dsen2cr_main.py:

model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
```

```
MODEL COMPILATION
==================

  model.compile() does three things:
  
  1. ATTACH OPTIMIZER
     optimizer = Nadam(lr=7e-5, ...)
     "Use Nadam to update weights"
     
  2. SET LOSS FUNCTION
     loss = carl_error
     "Minimize CARL loss during training"
     
  3. DEFINE METRICS
     metrics = [carl_error, cloud_mae, cloud_mse, 
                cloud_ssim, cloud_psnr, cloud_sam, ...]
     "Also compute and display these during training"
     (Metrics don't affect training, only monitoring)
     
  After compilation, model is ready for training.
  
  Think of compilation as "assembling the machine":
  - Network = the engine
  - Loss = the fuel gauge (tells us how far from goal)
  - Optimizer = the steering (directs weight updates)
  - Metrics = the dashboard (shows driving conditions)
```

### The Compile Step in Detail

```
WHAT KERAS DOES INTERNALLY AT COMPILE
=======================================

  1. Creates the COMPUTATIONAL GRAPH:
     input --> network --> prediction --> loss function
     
  2. Computes GRADIENTS symbolically:
     For every weight w_i in the network,
     creates the formula: dLoss/dw_i
     (This uses automatic differentiation)
     
  3. Creates UPDATE RULES:
     For every weight w_i:
       m_i = beta1 * m_i + (1-beta1) * gradient_i   (Nadam)
       v_i = beta2 * v_i + (1-beta2) * gradient_i^2
       w_i = w_i - lr * m_i / (sqrt(v_i) + eps)
       
  4. Creates METRIC COMPUTATIONS:
     After each batch:
       compute CARL, MAE, MSE, SSIM, PSNR, SAM, etc.
       
  All of this is set up BEFORE training starts.
  No new graph construction happens during training.
```

---

## 8.5 Random Seeds: Reproducibility

### Why Set Random Seeds?

Neural network training involves many random operations. Without fixing seeds, 
every run produces different results:

```python
# From dsen2cr_main.py:

random_seed_general = 42
random.seed(random_seed_general)       # Python random module
np.random.seed(random_seed_general)    # NumPy random
tf.set_random_seed(random_seed_general)  # TensorFlow random
```

```
RANDOM OPERATIONS IN TRAINING
===============================

What uses randomness?

1. WEIGHT INITIALIZATION
   Weights start as random numbers (He initialization)
   seed=42 --> same starting weights every time
   
2. DATA SHUFFLING
   Training samples are shuffled each epoch
   seed=42 --> same shuffle order every time
   
3. DATA AUGMENTATION
   Random crop position, flip, and rotation
   seed=42 --> same augmentations every time
   
4. DROPOUT (if used)
   Random neurons are disabled during training
   DSen2-CR doesn't use dropout, but seed would fix it
   
5. GPU OPERATIONS
   Some GPU operations are non-deterministic
   Even with seeds, GPU results may vary slightly!

Why seed = 42?
  It's a tradition in CS (from Hitchhiker's Guide to 
  the Galaxy: "The answer to life, universe, and 
  everything is 42"). Any number would work.
  
  The point is: SAME seed = SAME results = reproducible 
  experiments = publishable research.
```

---

## 8.6 GPU Memory Configuration

### TensorFlow GPU Setup

```python
# From dsen2cr_main.py:

config = tf.ConfigProto()
config.gpu_options.allow_growth = True
K.tensorflow_backend.set_session(tf.Session(config=config))
```

```
GPU MEMORY MANAGEMENT
======================

By default, TensorFlow GRABS ALL GPU MEMORY when it starts:
  GPU has 16 GB --> TF takes all 16 GB immediately!
  Even if the model only needs 4 GB.
  
  Problem: if you want to run TWO training experiments 
  on the same GPU, the second one gets "out of memory!"

With allow_growth = True:
  TF starts with minimal memory
  Allocates more as needed
  Only uses what it actually needs
  
  GPU memory usage over time:
  
  Default:            allow_growth=True:
  |################|  |##              |  (start: small)
  |################|  |#####           |  (loading data)
  |################|  |########        |  (training)
  |################|  |########        |  (stable)
  All 16 GB grabbed   Only ~8 GB used
  immediately          

The commented-out alternative:
  config.gpu_options.per_process_gpu_memory_fraction = 0.3
  # Only allow 30% of GPU memory (4.8 GB of 16 GB)
  # Guarantees space for other processes
```

---

## 8.7 Multi-GPU Training

### Distributing Across GPUs

The code supports training on multiple GPUs:

```python
# From dsen2cr_main.py:

n_gpus = 1  # default: single GPU

if n_gpus <= 1:
    model, shape_n = DSen2CR_model(input_shape, ...)
else:
    with tf.device('/cpu:0'):
        single_model, shape_n = DSen2CR_model(input_shape, ...)
    model = multi_gpu_model(single_model, gpus=n_gpus)
```

```
MULTI-GPU TRAINING STRATEGY
=============================

Single GPU (n_gpus = 1):
  +-------+
  | GPU 0 |
  | Full  |
  | batch |
  | (16)  |
  +-------+
  
  One GPU processes all 16 samples in the batch.

Multi-GPU (n_gpus = 4):
  
  Batch of 16 samples split across 4 GPUs:
  
  +-------+ +-------+ +-------+ +-------+
  | GPU 0 | | GPU 1 | | GPU 2 | | GPU 3 |
  | 4 samp| | 4 samp| | 4 samp| | 4 samp|
  +---+---+ +---+---+ +---+---+ +---+---+
      |          |          |          |
      v          v          v          v
  gradients  gradients  gradients  gradients
      |          |          |          |
      +----+-----+-----+----+
           |
           v
    Average gradients (on CPU)
           |
           v
    Update weights (on CPU)
    Broadcast to all GPUs

  batch_per_gpu = batch_size / n_gpus = 16 / 4 = 4
  
  Why build model on CPU first?
    with tf.device('/cpu:0'):
        single_model = DSen2CR_model(...)
    
  The "master" model lives on CPU.
  Keras copies it to each GPU for parallel computation.
  Gradients are averaged and applied to the CPU master.
  Updated weights are then broadcast back to GPUs.
  
  Speedup: nearly linear with number of GPUs
  4 GPUs ~ 3.5x faster (some overhead for communication)
```

### Multiprocessing Parameters

```python
# From dsen2cr_main.py:

use_multi_processing = True
max_queue_size = 2 * n_gpus    # = 2 (for 1 GPU)
workers = 4 * n_gpus           # = 4 (for 1 GPU)
```

```
DATA LOADING PARALLELISM
==========================

The bottleneck in training is often DATA LOADING, 
not GPU computation:

  Without multiprocessing:
  
  Time: [Load batch 1][Train batch 1][Load batch 2][Train batch 2]...
         GPU idle!      GPU working   GPU idle!      GPU working
  
  With multiprocessing (workers=4):
  
  Worker 1: [Load batch 3][Load batch 7]...
  Worker 2: [Load batch 4][Load batch 8]...
  Worker 3: [Load batch 5][Load batch 9]...
  Worker 4: [Load batch 6][Load batch 10]...
  
  Queue:    [B3|B4|B5] --> ready for GPU!
  
  GPU:     [Train B1][Train B2][Train B3][Train B4]...
            Always has data waiting in queue!
            
  max_queue_size = 2: keep 2 batches pre-loaded
  workers = 4: use 4 CPU processes for data loading
  
  Result: GPU is never waiting for data!
  Data loading happens WHILE the GPU is training.
```

---

## 8.8 The File List: Organizing Training Data

### Dataset Split

The training data is organized in a CSV file:

```python
# From dsen2cr_main.py:
dataset_list_filepath = '../Data/datasetfilelist.csv'

# From dataIO.py:
train_filelist, val_filelist, test_filelist = get_train_val_test_filelists(
    dataset_list_filepath)
```

```
DATASET FILE LIST FORMAT
=========================

CSV file with tab-separated values:

  split, sar_folder, cloudfree_folder, cloudy_folder, filename
  
  1, s1_folder, s2_cloudfree, s2_cloudy, scene_001.tif
  1, s1_folder, s2_cloudfree, s2_cloudy, scene_002.tif
  ...
  2, s1_folder, s2_cloudfree, s2_cloudy, scene_500.tif
  ...
  3, s1_folder, s2_cloudfree, s2_cloudy, scene_800.tif
  
  Column 0 (split): 
    1 = training
    2 = validation  
    3 = test
    
  Columns 1-3: folder paths for each data type
  Column 4: filename of the scene
  
  Typical split:
    Training:   ~70% of scenes
    Validation: ~15% of scenes
    Test:       ~15% of scenes
```

### Train / Validation / Test: What Each Does

```
THREE-WAY DATA SPLIT
=====================

TRAINING DATA (split=1):
  - Used to TRAIN the model
  - Weights are updated based on this data
  - Data augmentation applied (flip, rotate, crop)
  - Shuffled each epoch
  - The model SEES this data during training
  
VALIDATION DATA (split=2):
  - Used to MONITOR training progress
  - Run after each epoch (no weight updates!)
  - NO data augmentation (want consistent measurement)
  - NO random cropping (use full 256x256... or fixed crop)
  - The model is EVALUATED on this data
  - If validation loss stops improving: overfitting signal
  
TEST DATA (split=3):
  - Used ONLY for final evaluation
  - NEVER seen during training or validation
  - Provides unbiased performance estimate
  - Used for paper results and comparisons

  Why separate validation and test?
  
  If we tune hyperparameters to minimize validation loss,
  the model becomes indirectly fit to validation data.
  Test data gives a truly unbiased final assessment.
```

---

## 8.9 Callbacks: Automated Actions During Training

### What Are Callbacks?

Callbacks are functions that Keras calls automatically at specific points 
during training:

```
CALLBACK TIMING
================

  Training Loop:
  
  for epoch in range(8):              <-- on_epoch_begin()
      for batch in training_data:     <-- on_batch_begin()
          train_on_batch(X, y)
                                      <-- on_batch_end()
      validate(val_data)
                                      <-- on_epoch_end()

  Five callbacks are used in DSen2-CR:
  
  callbacks_list = [
      checkpoint,        # Save model weights
      csv_logger,        # Log metrics to CSV
      batch_logger,      # Custom per-batch logging
      csv_batch_logger,  # Custom per-batch CSV logging
      tensorboard        # TensorBoard visualization
  ]
```

### Callback 1: ModelCheckpoint

Saves the model after each epoch:

```python
model_filepath = os.path.join(out_path_train, 
    model_name + '_{epoch:02d}-{val_loss:.4f}' + '.hdf5')

checkpoint = ModelCheckpoint(
    model_filepath,
    monitor='val_loss',      # watch validation loss
    verbose=1,               # print when saving
    save_best_only=False,    # save ALL epochs, not just best
    save_weights_only=False, # save full model (weights + architecture)
    mode='auto'              # auto-detect if lower or higher is better
)
```

```
ModelCheckpoint EXPLAINED
==========================

After each epoch, this callback saves the entire model:

  File naming pattern:
    DSen2-CR_001_01-0.1234.hdf5
    DSen2-CR_001_02-0.1100.hdf5
    DSen2-CR_001_03-0.1050.hdf5
    ...
    DSen2-CR_001_08-0.0890.hdf5
    
  {epoch:02d} = epoch number, 2 digits (01, 02, ...)
  {val_loss:.4f} = validation loss, 4 decimal places
  
  save_best_only=False:
    Saves EVERY epoch, not just the best one.
    This lets you go back and pick any epoch's weights.
    
    Why save all?
    - Epoch 5 might be best for some scenes
    - Epoch 8 might be best for others
    - Sometimes later epochs overfit slightly
    - Having all checkpoints gives maximum flexibility
    
  HDF5 format stores:
    - All weight values (millions of numbers)
    - Model architecture (layer structure)
    - Optimizer state (momentum, variance estimates)
    - Training metadata
    
  File size: typically 50-200 MB per checkpoint
```

### Callback 2: CSVLogger

Logs all metrics to a CSV file after each epoch:

```python
csv_filepath = os.path.join(out_path_train, model_name + '_csvlog.csv')
csv_logger = CSVLogger(csv_filepath, append=True, separator=";")
```

```
CSVLogger OUTPUT
=================

Creates a CSV file like:

epoch;loss;carl_error;cloud_mae;cloud_mse;...;val_loss;val_carl_error;...
0;0.2345;0.2345;0.1123;0.0234;...;0.2100;0.2100;...
1;0.1890;0.1890;0.0912;0.0178;...;0.1800;0.1800;...
2;0.1650;0.1650;0.0801;0.0145;...;0.1680;0.1680;...
...

  Each row = one epoch
  Columns = all metrics (train and validation)
  separator=";" (semicolon, not comma -- European style)
  append=True: if training resumes, new epochs are added 
               to the existing file
  
  This file is used for:
  - Plotting learning curves later
  - Comparing different training runs
  - Deciding which epoch to use for prediction
```

### Callback 3: NBatchLogger (Custom)

A custom callback that logs metrics every N batches:

```python
# From tools/myCallbacks.py:

class NBatchLogger(Callback):
    def __init__(self, display, out_path, model_nr, initial_epoch, lr):
        self.display = display      # log every N batches
        self.step = 0               # global step counter
        self.metric_cache = {}      # accumulate metrics
        self.epochnr = initial_epoch
```

```
NBatchLogger EXPLAINED
========================

Purpose: Log training progress WITHIN an epoch, not just 
at the end. If an epoch has 1000 batches and takes 2 hours,
you want to see progress during those 2 hours!

How it works:
  Every self.display batches (=1 in DSen2-CR):
  
  1. Accumulate metrics from on_batch_end()
  2. Average them over the display period
  3. Write to a text file:
     step  total_steps  epoch  metrics...  current_lr
     1     1000         0      0.2345 ...  7e-05
     2     1000         0      0.2301 ...  7e-05
     
  Also tracks timing:
    "50 batches done in X seconds"
    "100 batches done in X seconds"
    
  This lets you estimate:
    "If 100 batches took 120 seconds,
     900 remaining will take ~18 minutes"
```

### Callback 4: CSV_NBatchLogger (Custom)

Similar to NBatchLogger but writes in proper CSV format:

```python
class CSV_NBatchLogger(Callback):
    def __init__(self, display, out_path, model_nr, initial_epoch, separator=';'):
        self.display = display  # save every step (display=1)
```

```
CSV_NBatchLogger EXPLAINED
============================

On the FIRST batch, writes the CSV header:
  loss;carl_error;cloud_mae;...;lr
  
On EVERY subsequent batch:
  0.2345;0.2345;0.1123;...;7e-05
  0.2301;0.2301;0.1098;...;7e-05
  
  Appends the current learning rate at the end of each row.
  
  With display=1, this logs EVERY SINGLE BATCH.
  
  For 1000 batches x 8 epochs = 8000 rows.
  This gives extremely fine-grained training curves.
  
  Useful for:
  - Detecting training instability (sudden loss spikes)
  - Verifying learning rate is correct
  - Researching batch-level dynamics
```

### Callback 5: TensorBoardWrapper (Custom)

Wraps Keras TensorBoard callback to work with data generators:

```python
class TensorBoardWrapper(TensorBoard):
    def __init__(self, batch_gen, nb_steps, input_dim, 
                 batch_nr, learning_phase, **kwargs):
        super().__init__(**kwargs)
        self.batch_gen = batch_gen
```

```
TensorBoardWrapper EXPLAINED
===============================

Standard TensorBoard callback needs validation_data as 
numpy arrays. But DSen2-CR uses a DataGenerator!

This wrapper:
  1. Takes a special validation DataGenerator
     (small: just 1 batch of 16 samples)
  2. At each epoch end, extracts data from generator
  3. Sets self.validation_data for parent TensorBoard
  4. Calls parent's on_epoch_end()

The validation data for TensorBoard:
  self.validation_data = [
      ib[0],    # optical input  [16, 13, 128, 128]
      ib[1],    # SAR input      [16, 2, 128, 128]
      tb[0],    # target output  [16, 14, 128, 128]
      np.ones((batch_nr,))  # sample weights (all 1)
  ]

TensorBoard parameters:
  histogram_freq=1:  compute weight histograms every epoch
  write_graph=False: don't save the full computation graph
  write_grads=True:  save gradient histograms
  update_freq=500:   update summaries every 500 batches
  
What TensorBoard shows:
  - Loss curves (train and validation)
  - Metric curves (all 12 metrics)
  - Weight histograms (distribution of each layer's weights)
  - Gradient histograms (are gradients healthy?)
  - Learning rate over time
```

---

## 8.10 The Three DataGenerators

### Training, Validation, and TensorBoard Generators

The code creates THREE separate DataGenerator instances, each with different 
settings:

```
THREE GENERATORS COMPARISON
=============================

                    Training        Validation      TensorBoard
                    Generator       Generator       Generator
                    ---------       ----------      -----------
shuffle:            True            True            True
data_augmentation:  True            FALSE           FALSE
random_crop:        True            FALSE           FALSE
crop_size:          128             128             128
include_target:     True            True            True
use_cloud_mask:     True            True            True
data size:          All train       All val         16 samples
batch_size:         16              16              16

Key differences:
  Training:    Augmentation ON  (maximize variety)
  Validation:  Augmentation OFF (consistent measurement)
  TensorBoard: Tiny subset (just for visualization)

Why no augmentation during validation?
  Validation must be CONSISTENT across epochs.
  If we flip/rotate randomly, validation metrics 
  would vary due to augmentation, not learning!
  
Why no random crop during validation?
  Same reason: consistent measurement.
  Also, we want to evaluate on the full image 
  (or at least a consistent crop).
```

### Generator Initialization for Training

```python
# Training generator:
params = {'input_dim': input_shape,        # ((13,128,128),(2,128,128))
          'batch_size': batch_size,         # 16
          'shuffle': shuffle_train,         # True
          'scale': scale,                   # 2000
          'include_target': True,           # need ground truth
          'data_augmentation': data_augmentation,  # True
          'random_crop': random_crop,       # True
          'crop_size': crop_size,           # 128
          'clip_min': clip_min,             # [[-25,-32.5],[0...],[0...]]
          'clip_max': clip_max,             # [[0,0],[10000...],[10000...]]
          'input_data_folder': input_data_folder,
          'use_cloud_mask': use_cloud_mask, # True
          'max_val_sar': max_val_sar,       # 2
          'cloud_threshold': cloud_threshold}  # 0.2
          
training_generator = DataGenerator(train_filelist, **params)
```

---

## 8.11 The fit_generator Call: Where Training Happens

### The Central Training Command

```python
model.fit_generator(
    generator=training_generator,
    validation_data=validation_generator,
    epochs=epochs_nr,            # 8
    verbose=1,                   # show progress bar
    callbacks=callbacks_list,    # all 5 callbacks
    shuffle=False,               # generator handles shuffling
    initial_epoch=initial_epoch, # 0 (or resume epoch)
    use_multiprocessing=use_multi_processing,  # True
    max_queue_size=max_queue_size,  # 2
    workers=workers                 # 4
)
```

```
fit_generator BREAKDOWN
========================

generator = training_generator:
  Provides (X, y) batches on demand.
  X = [optical_input, sar_input]
  y = [target_with_cloud_mask]

validation_data = validation_generator:
  Used after each epoch to compute validation metrics.
  No weight updates from validation!

epochs = 8:
  Train for 8 complete passes through the training data.
  
verbose = 1:
  Show a progress bar with metrics:
  Epoch 1/8
  [============================] 1000/1000 - 720s - loss: 0.2345 
  - carl_error: 0.2345 - cloud_mae: 0.1123 ...
  - val_loss: 0.2100 - val_carl_error: 0.2100 ...

shuffle = False:
  DON'T shuffle batches (the generator already shuffles 
  via its on_epoch_end() method).
  If True, Keras would shuffle the BATCH ORDER, but the 
  generator's internal shuffling is sufficient.

initial_epoch = 0:
  Start from epoch 0. If resuming, this would be 
  the epoch number to continue from.

use_multiprocessing = True:
  Use separate processes (not threads) for data loading.
  Avoids Python's GIL (Global Interpreter Lock).

max_queue_size = 2:
  Pre-load up to 2 batches in a queue.
  While GPU trains on batch N, workers prepare N+1 and N+2.

workers = 4:
  Use 4 parallel workers for data loading.
  Each worker loads and preprocesses batches independently.
```

### What Happens Inside fit_generator

```
INTERNAL TRAINING LOOP
========================

for epoch in range(initial_epoch, epochs_nr):
    
    callbacks.on_epoch_begin(epoch)
    
    # TRAINING PHASE
    for batch_idx in range(len(training_generator)):
        
        callbacks.on_batch_begin(batch_idx)
        
        # Workers pre-load this batch
        X_batch, y_batch = training_generator[batch_idx]
        
        # Forward pass
        y_pred = model(X_batch)         # shape: [16, 27, 128, 128]
        
        # Compute loss
        loss_val = carl_error(y_batch, y_pred)  # single number
        
        # Compute ALL metrics (for monitoring)
        metric_vals = [metric(y_batch, y_pred) for metric in metrics]
        
        # Backward pass
        gradients = compute_gradients(loss_val, model.weights)
        
        # Optimizer step (Nadam)
        for w, g, m, v in zip(weights, gradients, momentums, variances):
            m = 0.9 * m + 0.1 * g           # update momentum
            v = 0.999 * v + 0.001 * g**2     # update variance
            w -= 7e-5 * m / (sqrt(v) + 1e-8) # Nadam update
        
        callbacks.on_batch_end(batch_idx, logs={loss, metrics})
    
    # VALIDATION PHASE (no gradient computation!)
    val_metrics = []
    for batch_idx in range(len(validation_generator)):
        X_val, y_val = validation_generator[batch_idx]
        y_pred_val = model(X_val)   # forward only!
        val_loss = carl_error(y_val, y_pred_val)
        val_metric_vals = [m(y_val, y_pred_val) for m in metrics]
        val_metrics.append(val_metric_vals)
    
    avg_val_metrics = mean(val_metrics)
    
    callbacks.on_epoch_end(epoch, logs={train_metrics, val_metrics})
    # --> ModelCheckpoint saves model
    # --> CSVLogger writes epoch summary
    # --> TensorBoard updates plots
    
    # DataGenerator reshuffles for next epoch
    training_generator.on_epoch_end()
```

---

## 8.12 What Happens Each Epoch

### Epoch Anatomy

```
ANATOMY OF ONE EPOCH
=====================

Total training samples: ~10,000 (example)
Batch size: 16
Batches per epoch: 10000 / 16 = 625

EPOCH 1: (~12 minutes on a single GPU)
  
  t=0:00  Batch 1/625
    Load: Read 16 GeoTIFF triplets from disk
    Crop: Random 128x128 from each 256x256
    Augment: Random flip + rotation per sample
    Normalize: SAR to [0,2], optical to [0,5]
    Cloud mask: Detect clouds, binarize
    Forward: Compute prediction [16, 13, 128, 128]
    Loss: CARL = 0.2345
    Backward: Compute gradients for all ~7M parameters
    Update: Nadam adjusts all weights
    Log: NBatchLogger records loss
    
  t=0:01  Batch 2/625
    ... (same process, different 16 samples)
    CARL = 0.2301
    
  t=0:02  Batch 3/625
    CARL = 0.2289
    ...
    
  t=5:00  Batch 312/625 (halfway)
    CARL = 0.1800  (loss is decreasing!)
    
  t=10:00 Batch 625/625 (last training batch)
    CARL = 0.1650
    
  t=10:01 VALIDATION BEGINS
    Run all validation samples through model
    No weight updates!
    Compute all metrics
    val_CARL = 0.1700
    
  t=11:30 EPOCH 1 COMPLETE
    Print: "Epoch 1/8 - loss: 0.1850 - val_loss: 0.1700"
    Save: DSen2-CR_001_01-0.1700.hdf5 (checkpoint)
    Log: Write epoch metrics to CSV
    TensorBoard: Update histograms and plots
    Shuffle: Reshuffle training data for epoch 2
    
EPOCH 2: (starts immediately)
  Different order of samples, different augmentations
  Loss starts where epoch 1 ended and continues to decrease
  ...
```

### Learning Curve Across 8 Epochs

```
TYPICAL LEARNING CURVE
========================

  Loss (CARL)
  |*
  | *
  |  **
  |    ***
  |       ****
  |           *****
  |                *****
  |                     *****
  +--+--+--+--+--+--+--+--+-->  Epoch
     1  2  3  4  5  6  7  8

  Approximate progression:
  Epoch 1: CARL ~ 0.18  (big improvement, learning basics)
  Epoch 2: CARL ~ 0.14  (still improving quickly)
  Epoch 3: CARL ~ 0.12  (learning to handle diverse clouds)
  Epoch 4: CARL ~ 0.11  (improvements slowing down)
  Epoch 5: CARL ~ 0.105 (fine-tuning)
  Epoch 6: CARL ~ 0.100 (minor refinements)
  Epoch 7: CARL ~ 0.098 (nearly converged)
  Epoch 8: CARL ~ 0.096 (small final improvements)
  
  Train loss vs Validation loss:
  
  Loss
  |*                        Train loss (solid)
  |.*                       Val loss (dotted)
  | *..                     
  |  **..                   If val >> train: overfitting!
  |    **...                If val ~ train: good!
  |       **.....           
  |           **......      
  +---+---+---+---+---+--> Epoch
      1   2   3   4   5
  
  DSen2-CR trains for only 8 epochs: no overfitting observed.
```

---

## 8.13 Why Only 8 Epochs?

### The Short Training Duration

8 epochs might seem surprisingly few. Some networks train for hundreds!

```
WHY 8 EPOCHS IS ENOUGH
========================

1. LARGE DATASET
   The SEN12MS-CR dataset is large (tens of thousands of patches).
   Each epoch sees enough variety that the network learns quickly.
   8 epochs x 10k samples = 80k training iterations.
   
2. DATA AUGMENTATION (12x)
   Each sample is seen in 12 different orientations.
   Effective dataset size = actual_size x 12.
   The network sees far more variety than raw count suggests.
   
3. RANDOM CROPPING
   Each epoch crops different 128x128 regions from 256x256.
   Same image, different spatial content each epoch.
   Further multiplies effective diversity.
   
4. RESIDUAL LEARNING
   The network only learns the RESIDUAL (difference from input).
   This is easier than learning the full image from scratch.
   The identity mapping (skip connection) provides a strong 
   starting point, reducing what needs to be learned.
   
5. PRE-DEFINED ARCHITECTURE
   The architecture was carefully designed.
   It doesn't need to "discover" structure -- it 
   just needs to fill in the weights.
   
6. DIMINISHING RETURNS
   After 8 epochs, loss improvement plateaus.
   Epochs 9-100 would improve very little but cost 
   12x more compute time.
   
7. OVERFITTING RISK
   More epochs = higher risk the network memorizes 
   training data. 8 epochs stays safely before this.
```

---

## 8.14 Resuming Training from Checkpoints

### The Resume Feature

```python
# From dsen2cr_main.py:

parser.add_argument('--resume', action='store', dest='resume_file',
                    help='Resume training from model checkpoint.')

# Usage:
# python dsen2cr_main.py --resume path/to/checkpoint_03-0.1200.hdf5
```

```
RESUMING TRAINING
==================

Why resume?
  - Training was interrupted (power failure, timeout)
  - Want to continue with different learning rate
  - Training on shared cluster with time limits
  
How it works:
  1. Load the checkpoint file:
     model.load_model(resume_file)
     This restores ALL weights AND optimizer state
     
  2. Set initial_epoch to the checkpoint epoch:
     initial_epoch = 3  (if resuming from epoch 3)
     
  3. Call fit_generator with initial_epoch:
     Training continues from epoch 4
     
     Without correct initial_epoch:
       Epoch numbering restarts at 0
       Checkpoint files overwrite previous ones!
       
     With correct initial_epoch:
       Epoch numbering continues: 4, 5, 6, 7, 8
       Previous checkpoints preserved

  The CSVLogger uses append=True:
    Epoch 1-3 metrics already in file
    Epoch 4-8 metrics appended seamlessly
    
  The optimizer state (momentum, variance) is restored:
    Training continues as if it was never interrupted
    No "warm-up" period needed
```

---

## 8.15 The Prediction Pipeline

### Inference After Training

Once training is complete, the model is used to make predictions:

```python
# Usage:
# python dsen2cr_main.py --predict path/to/best_checkpoint.hdf5

def predict_dsen2cr(predict_file, model, ...):
    # Load trained weights
    model.load_weights(predict_file)
    
    # Create prediction generator (no augmentation!)
    predict_generator = DataGenerator(predict_filelist, 
        batch_size=1,              # one at a time
        shuffle=False,             # maintain order
        data_augmentation=False,   # no augmentation
        random_crop=False,         # full image
        include_target=True)       # need for evaluation
    
    for i, (data, y) in enumerate(predict_generator):
        # Evaluate metrics
        eval_results = model.test_on_batch(data, y)
        
        # Generate prediction
        predicted = model.predict_on_batch(data)
        
        # Save output images
        process_predicted(predicted, ...)
```

```
PREDICTION PIPELINE
====================

Step 1: LOAD MODEL
  model.load_weights(checkpoint_file)
  Restores all trained weights
  
Step 2: CREATE PREDICTION GENERATOR
  batch_size = 1  (one image at a time)
  shuffle = False (maintain original order)
  augmentation = False (want exact predictions)
  random_crop = False (process full image)
  include_target = True (to evaluate quality)
  
Step 3: FOR EACH TEST IMAGE
  
  a) test_on_batch(data, y):
     Forward pass + metric computation
     Returns: [CARL, MAE, MSE, SSIM, PSNR, SAM, ...]
     Written to eval.csv for later analysis
     
  b) predict_on_batch(data):
     Forward pass only (no metrics)
     Returns: predicted image [1, 27, 128, 128]
     First 13 channels = the cloud-free prediction
     
  c) process_predicted():
     - Multiply by scale (2000) to de-normalize
     - Generate RGB preview images
     - Generate SAR composite preview
     - Generate cloud mask visualization
     - Save all as PNG files for visual inspection
     
Step 4: SAVE RESULTS
  - eval.csv: all metrics for all test scenes
  - images_output/scene_name/: 
      inputsar.png     (SAR composite)
      input.png        (cloudy input)
      inputtarg.png    (ground truth)
      inputpred.png    (prediction)
      inputbr.png      (brightened input)
      cloudmask.png    (cloud/shadow mask)
```

### Prediction vs Training Differences

```
TRAINING vs PREDICTION COMPARISON
===================================

                    Training           Prediction
                    --------           ----------
batch_size:         16                 1
shuffle:            True               False
augmentation:       True               False
random_crop:        True               False
weight updates:     YES                NO
optimizer:          Active             Not used
callbacks:          All 5              None
GPU memory:         High               Low
Speed:              Limited by GPU     Limited by I/O
Output:             Updated weights    Predicted images
```

---

## 8.16 The Output Files: What Training Produces

### Complete Output Directory

```
OUTPUT DIRECTORY STRUCTURE
============================

base_out_path/DSen2-CR_001/
|
|-- DSen2-CR_001model.png          # Architecture diagram
|-- DSen2-CR_001model.yaml         # Architecture in YAML 
|
|-- DSen2-CR_001_01-0.1700.hdf5   # Checkpoint epoch 1
|-- DSen2-CR_001_02-0.1500.hdf5   # Checkpoint epoch 2
|-- DSen2-CR_001_03-0.1350.hdf5   # Checkpoint epoch 3
|-- DSen2-CR_001_04-0.1250.hdf5   # Checkpoint epoch 4
|-- DSen2-CR_001_05-0.1180.hdf5   # Checkpoint epoch 5
|-- DSen2-CR_001_06-0.1130.hdf5   # Checkpoint epoch 6
|-- DSen2-CR_001_07-0.1100.hdf5   # Checkpoint epoch 7
|-- DSen2-CR_001_08-0.1080.hdf5   # Checkpoint epoch 8
|
|-- DSen2-CR_001_csvlog.csv        # Per-epoch metrics
|-- DSen2-CR_001_steplossesinfoCSV.csv  # Per-batch metrics
|-- DSen2-CR_001_steplossesinfo.txt     # Per-batch text log
|
|-- events.out.tfevents.XXXXX      # TensorBoard event file
|
|-- images_output/                 # Prediction outputs
|   |-- scene_001/
|   |   |-- inputsar.png
|   |   |-- input.png
|   |   |-- inputtarg.png
|   |   |-- inputpred.png
|   |   |-- inputbr.png
|   |   |-- cloudmask.png
|   |-- scene_002/
|   |   |-- ...
|   ...
|
|-- eval.csv                       # Prediction evaluation
```

### Model Metadata Files

```
MODEL METADATA
===============

model.png (plot_model):
  Visual diagram of the network architecture.
  Shows layer types, shapes, and connections.
  Generated by:
    plot_model(model, show_shapes=True, show_layer_names=True)
    
model.yaml (to_yaml):
  Text description of the architecture.
  Can be used to reconstruct the model:
    from keras.models import model_from_yaml
    model = model_from_yaml(yaml_string)
  
  Contains:
  - Layer types (Conv2D, Add, Concatenate, etc.)
  - Layer parameters (filters, kernel_size, padding)
  - Layer connections (which layer feeds into which)
  - Input/output shapes
```

---

## 8.17 Weight Initialization: He Uniform

### How Weights Start

Before training, all weights need initial values. DSen2-CR uses 
**He uniform initialization** (also called Kaiming uniform):

```python
# From dsen2cr_network.py:
Conv2D(feature_size, kernel_size, 
       kernel_initializer='he_uniform', 
       padding='same')

# From dsen2cr_pytorch_model.py:
init.kaiming_uniform_(m.weight.data, mode='fan_in', 
                       nonlinearity='relu')
```

```
He UNIFORM INITIALIZATION
===========================

For a layer with fan_in input connections:

  weight ~ Uniform(-limit, +limit)
  
  where limit = sqrt(6 / fan_in)
  
  For the first Conv2D (15 input channels, 3x3 kernel):
    fan_in = 15 * 3 * 3 = 135
    limit = sqrt(6 / 135) = sqrt(0.0444) = 0.211
    weights initialized in [-0.211, +0.211]
    
  For residual block Conv2D (256 input channels, 3x3 kernel):
    fan_in = 256 * 3 * 3 = 2304
    limit = sqrt(6 / 2304) = sqrt(0.0026) = 0.051
    weights initialized in [-0.051, +0.051]

Why He initialization?
  
  Designed specifically for ReLU activations.
  Ensures that the VARIANCE of activations stays constant 
  as data flows through the network.
  
  Too small initial weights:
    Activations shrink layer by layer
    Gradients vanish (can't learn)
    
  Too large initial weights:
    Activations explode layer by layer
    Gradients explode (unstable learning)
    
  He init: 
    Activations stay healthy through all 16 blocks!
    sqrt(6/fan_in) is the mathematically optimal scale.
```

---

## 8.18 Batch Size: Why 16?

### The Batch Size Trade-off

```
BATCH SIZE EFFECTS
===================

batch_size = 16 in DSen2-CR

What batch size controls:

  Small batch (e.g., 1):
  + More frequent weight updates
  + Less GPU memory needed
  + Better generalization (more noise = regularization)
  - Noisy gradients (each sample is different)
  - Slow (can't parallelize across samples)
  - Unstable training
  
  Large batch (e.g., 256):
  + Smooth, stable gradients (averaged over many samples)
  + Fast (GPU parallelism fully utilized)
  - HUGE GPU memory needed
  - Fewer updates per epoch
  - May converge to sharp minima (poor generalization)
  - Each image is (15, 128, 128) floats = 245 KB
    16 images = 3.9 MB per batch (manageable)
    256 images = 62 MB per batch (might not fit!)
  
  batch_size = 16: a practical compromise
  + Fits comfortably in GPU memory
  + Enough samples for stable gradient estimates
  + Standard choice for image processing tasks
  + 625 updates per epoch (with 10k training samples)

Memory calculation:
  Input:  16 * 15 * 128 * 128 * 4 bytes = 15 MB
  Output: 16 * 27 * 128 * 128 * 4 bytes = 28 MB
  Target: 16 * 14 * 128 * 128 * 4 bytes = 14 MB
  Feature maps (256 channels per block):
          16 * 256 * 128 * 128 * 4 bytes = 268 MB per layer
  Total for 16 blocks: ~4-8 GB
  
  This fits on a modern GPU with 8-16 GB memory.
```

---

## 8.19 The Complete Hyperparameter Summary

### All Training Hyperparameters in One Place

```
COMPLETE HYPERPARAMETER REFERENCE
====================================

MODEL ARCHITECTURE:
  num_layers      = 16          # residual blocks (B)
  feature_size    = 256         # feature maps (F)
  kernel_size     = (3, 3)      # convolution kernel
  res_scale       = 0.1         # residual scaling
  activation      = 'relu'      # activation function
  init            = 'he_uniform'# weight initialization

DATA PROCESSING:
  scale           = 2000        # optical normalization divisor
  max_val_sar     = 2           # SAR normalization max
  clip_min_sar    = [-25, -32.5]# SAR clipping minimums (dB)
  clip_max_sar    = [0, 0]      # SAR clipping maximums (dB)
  clip_min_opt    = [0]*13      # optical clipping minimums
  clip_max_opt    = [10000]*13  # optical clipping maximums
  crop_size       = 128         # random crop size
  cloud_threshold = 0.2         # cloud mask binarization

TRAINING:
  optimizer       = Nadam       # optimizer type
  lr              = 7e-5        # learning rate
  beta_1          = 0.9         # Adam momentum
  beta_2          = 0.999       # Adam variance
  epsilon         = 1e-8        # numerical stability
  schedule_decay  = 0.004       # Nadam decay
  loss            = carl_error  # loss function
  lambda_reg      = 1.0         # CARL regularization weight
  batch_size      = 16          # samples per batch
  epochs          = 8           # number of passes
  shuffle         = True        # shuffle training data
  augmentation    = True        # flip + rotate
  random_crop     = True        # random spatial crop

SYSTEM:
  n_gpus          = 1           # number of GPUs
  workers         = 4           # data loading workers
  max_queue_size  = 2           # pre-loaded batches
  random_seed     = 42          # for reproducibility
  gpu_memory      = allow_growth# dynamic allocation

PyTorch DIFFERENCES:
  optimizer       = Adam        # no Nadam
  lr              = 7e-4        # 10x higher
  max_val_sar     = 5           # higher SAR range
  grad_clip       = 5.0         # gradient clipping
```

---

## 8.20 Training Timeline: What Happens When

### Minute-by-Minute During Training

```
TRAINING TIMELINE (APPROXIMATE)
=================================

t = 0:00:00   START
  - Parse arguments
  - Print hyperparameters
  
t = 0:00:02   GPU SETUP
  - Configure TensorFlow session
  - Set random seeds
  
t = 0:00:05   MODEL BUILDING
  - Construct DSen2-CR network
  - ~7 million parameters
  - Print: "Model compiled successfully!"
  
t = 0:00:08   DATA PREPARATION
  - Read file list CSV
  - Print: "Train: 8000, Val: 1000, Test: 1000"
  - Create DataGenerators
  - Initialize callbacks
  - Save model metadata (PNG, YAML)
  
t = 0:00:15   EPOCH 1 BEGINS
  - Print: "Epoch 1/8"
  - Progress bar starts
  
t = 0:12:00   EPOCH 1 TRAINING DONE
  - Begin validation
  
t = 0:14:00   EPOCH 1 COMPLETE
  - Print: "loss: 0.1850 - val_loss: 0.1700"
  - Save checkpoint (epoch 01)
  - Update TensorBoard
  
t = 0:14:01   EPOCH 2 BEGINS
  - DataGenerator reshuffles, new augmentations
  
t = 0:26:00   EPOCH 2 COMPLETE
  - Save checkpoint (epoch 02)
  ...
  
t = 1:50:00   EPOCH 8 COMPLETE
  - Final checkpoint saved
  - All logs finalized
  - Training finished!

Total time: ~2 hours on modern GPU (estimated)
  Varies with: dataset size, GPU speed, I/O speed
  Single NVIDIA V100: ~90 minutes
  Single NVIDIA GTX 1080: ~3 hours
  Multiple GPUs: proportionally faster
```

---

## 8.21 Summary: The Training Pipeline

```
PART 8 SUMMARY
================

1. The TRAINING PIPELINE connects architecture (Part 5),
   data fusion (Part 6), and CARL loss (Part 7) into a 
   complete learning system.

2. NADAM OPTIMIZER combines:
   - SGD (basic gradient descent)
   - Momentum (smooths noisy gradients)
   - Adam (per-parameter adaptive rates)
   - Nesterov look-ahead (anticipates future gradient)

3. LEARNING RATE = 7e-5 (constant, no schedule)
   Small enough for stability with L1 loss gradients.
   Nadam's adaptive nature compensates for constant rate.

4. FIVE CALLBACKS monitor and save training:
   - ModelCheckpoint: save after each epoch
   - CSVLogger: per-epoch metrics
   - NBatchLogger: per-batch text logging
   - CSV_NBatchLogger: per-batch CSV logging
   - TensorBoardWrapper: visualization

5. THREE GENERATORS serve different purposes:
   - Training: augmentation ON, random crop ON
   - Validation: augmentation OFF, consistent eval
   - TensorBoard: tiny subset for visualization

6. MULTI-GPU splits batch across GPUs, averages gradients.
   Workers pre-load batches to keep GPU busy.

7. 8 EPOCHS is sufficient due to:
   - Large dataset
   - 12x augmentation multiplier
   - Residual learning (easier task)
   - Diminishing returns beyond 8

8. REPRODUCIBILITY ensured by setting random seeds (42)
   for Python, NumPy, and TensorFlow.

9. PREDICTION uses trained checkpoints with batch_size=1,
   no augmentation, and saves visual outputs.
```

---

## Coming Up in Part 9: Evaluation Metrics

In the next part, we'll dive deep into how DSen2-CR's performance is measured 
and compared. You will learn:

- How each metric is computed on the final predictions
- PSNR, SSIM, SAM, MAE --- what they tell us and their limitations
- Split evaluation: clear vs cloudy performance
- How to interpret the eval.csv output
- Comparison with other cloud removal methods
- What the paper's results actually show
- Statistical significance and ablation studies
- Visual assessment: when numbers don't tell the full story

---

*End of Part 8: The Training Pipeline --- Data Loading, Augmentation and Optimization*
