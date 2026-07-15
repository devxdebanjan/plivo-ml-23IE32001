# Run Log

This log documents the iterative search runs performed to find the optimal style tensor for voice cloning.

## Run 1: Naive Blend Baseline
- **Fitness Design**: Naive 50/50 mix of the top 2 stock voices (`af_nova` + `zm_yunxia`). No optimization.
- **Settings**: Linear interpolation of voice tensors, $v = 0.5 \cdot v_{\text{af\_nova}} + 0.5 \cdot v_{\text{zm\_yunxia}}$.
- **Score (Speaker Similarity)**: `0.6203` (against baseline stock `af_nova` of `0.6279`).
- **Audio Observations**: Sounded very clear and natural, but vocal characteristics were split between the two speakers and didn't match the target's unique timbre perfectly.
- **What We Changed**: Decided we needed a fine-grained optimization method to explore the voice space rather than static blending.

## Run 2: Random Walk in High-Dimensional Tensor Space
- **Fitness Design**: Cosine similarity to the target's Resemblyzer embedding on a single validation sentence.
- **Settings**: Random mutation of all 130,560 elements of the style tensor ($510 \times 1 \times 256$), step size = 0.02, 100 iterations.
- **Score (Speaker Similarity)**: `0.6480`
- **Audio Observations**: The audio became extremely raspy, metallic, and corrupted by high-frequency static noise. Although the similarity score went up, it was completely unintelligible.
- **What We Changed**: Identified that optimizing directly in the high-dimensional space leads the search to drift into adversarial regions that trick the Resemblyzer embedder. We need to restrict the search to a low-dimensional manifold.

## Run 3: PCA-Guided Manifold Search (Adaptive ES)
- **Fitness Design**: Average cosine similarity over a rotating validation pool of 3 sentences to prevent overfitting.
- **Settings**: 
  - PCA space: 15 full-tensor components (capturing main vocal structures) + 10 shared components (capturing core identity shifts across all sequence frames).
  - Optimizer: Adaptive (1+1) Evolution Strategy.
  - Bounds: Parameter clamps at $\pm 3.0$ standard deviations.
  - Iterations: 150.
- **Score (Speaker Similarity)**: `0.6314`
- **Audio Observations**: Outstanding clarity and voice naturalness. Zero distortion, zero raspiness. The voice maintains a high-quality human tone while achieving a higher robust similarity score than the naive blend.
- **What We Changed**: This is our final submission candidate since it balances high similarity with perfect intelligibility, avoiding the adversarial pitfalls of unconstrained search.
