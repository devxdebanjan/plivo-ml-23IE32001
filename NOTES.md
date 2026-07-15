# Research Notes

1. Our final fitness function evaluates candidates by taking the average cosine similarity of their synthesized audio against the target speaker's Resemblyzer embedding over three rotating validation sentences.
2. The best similarity score achieved under this robust setup is 0.6314 (improving upon the best single-voice baseline of 0.6279).
3. The similarity score plateaued around this range because the synthesis process in Kokoro-82M is highly non-linear, meaning small changes in the style tensor do not correspond linearly to speaker embeddings.
4. Additionally, we found that further maximizing the similarity score in an unconstrained search space results in adversarial, raspy audio that fools the Resemblyzer embedder but is completely unintelligible to human ears.
5. To combat this, we constrained the search to a low-dimensional manifold using PCA components (15 tensor components + 10 row-averaged components) derived from the 54 stock voices.
6. This constraint keeps the voice candidate within the bounds of natural human speech, effectively trading off unsafe proxy similarity gains for guaranteed audio quality and intelligibility.
7. Thus, the score plateaus because we are bound to the natural voice manifold where the maximum similarity to the target is bounded by the stock voice distribution.
