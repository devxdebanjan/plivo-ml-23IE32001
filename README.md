# Voice Cloning Assignment Submission

This directory contains the final deliverables for the voice cloning assignment. The implementation leverages a low-rank PCA projection of Kokoro stock voices to perform an optimized search in a restricted voice manifold. This constraint keeps the voice candidate within the bounds of natural human speech and prevents the optimization search from drifting into adversarial, noisy regions that can trick the speaker embedding model.

## Directory Structure

The submission directory contains the following files:
- voice.pt: The final optimized style tensor.
- search.py: The manifold search script.
- synth.py: Supporting script for speech synthesis.
- similarity.py: Supporting script for similarity calculations.
- RUNLOG.md: A run log documenting our optimization path and experiments.
- NOTES.md: Research notes regarding the fitness function and score plateau.
- SUMMARY.html: An HTML summary page showing our performance compared to baselines.

## How to Run

To run the PCA-guided search optimization:
```bash
python3 search.py --reference_dir ../reference --start ../starter/blend_baseline.pt --iters 150 --out voice.pt
```

To synthesize a new audio file using our final optimized voice:
```bash
python3 synth.py --text "Your text here" --voice voice.pt --out output.wav
```
