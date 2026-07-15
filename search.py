"""Optimized search: PCA-guided low-rank search over Kokoro voice space.
Uses PCA on the 54 stock voices to project the 130,560-dimensional tensor space
into a low-dimensional voice manifold space plus a shared row perturbation space.
Supports variable PCA components for coarse-to-fine tuning.

    python3 search.py --reference_dir ../reference --start blend_baseline.pt \
        --iters 150 --out voice.pt --q_tensor 15 --q_shared 10
"""
import argparse
import glob
import os
import sys
import numpy as np
import torch
import soundfile as sf

import synth
import similarity as sim

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Please confirm your order number after the beep.",
    "I will call you back tomorrow at three thirty.",
]

def perform_pca(stock_voices_dict, q_tensor, q_shared):
    """Computes PCA components for both full tensors and row-averaged style vectors."""
    names = list(stock_voices_dict.keys())
    # Shape: [54, 510, 1, 256] -> [54, 130560]
    X = torch.stack([stock_voices_dict[n] for n in names])
    X_flat = X.view(len(names), -1)
    
    mean_voice = X_flat.mean(dim=0, keepdim=True)
    X_centered = X_flat - mean_voice
    
    # 1. Full-tensor PCA (captures multi-row correlation)
    U_tensor, S_tensor, V_tensor = torch.pca_lowrank(X_centered, q=q_tensor)
    projections_tensor = U_tensor * S_tensor
    stds_tensor = projections_tensor.std(dim=0)
    stds_tensor = torch.clamp(stds_tensor, min=1e-6)
    
    # 2. Row-averaged PCA (captures shared vocal shift across all rows)
    X_mean = X.squeeze(2).mean(dim=1) # [54, 256]
    mean_shared = X_mean.mean(dim=0, keepdim=True)
    X_mean_centered = X_mean - mean_shared
    
    U_shared, S_shared, V_shared = torch.pca_lowrank(X_mean_centered, q=q_shared)
    projections_shared = U_shared * S_shared
    stds_shared = projections_shared.std(dim=0)
    stds_shared = torch.clamp(stds_shared, min=1e-6)
    
    return mean_voice, V_tensor, stds_tensor, V_shared, stds_shared

def get_voice_from_params(params, mean_voice, V_tensor, stds_tensor, V_shared, stds_shared, q_tensor, q_shared):
    """Reconstructs the [510, 1, 256] voice tensor from search parameters."""
    c_tensor_norm = params[:q_tensor]
    c_shared_norm = params[q_tensor:]
    
    # Scale back by standard deviations to keep parameters on natural scales
    c_tensor = c_tensor_norm * stds_tensor
    c_shared = c_shared_norm * stds_shared
    
    # Base voice reconstruction
    voice_flat = mean_voice + torch.matmul(c_tensor, V_tensor.t())
    voice = voice_flat.view(510, 1, 256)
    
    # Add shared vocal shift perturbation (broadcasted to all 510 rows)
    shared_perturb = torch.matmul(c_shared, V_shared.t()).view(1, 1, 256)
    
    return voice + shared_perturb

def project_voice_to_params(voice, mean_voice, V_tensor, stds_tensor, q_tensor, q_shared):
    """Projects any voice tensor into the PCA parameter space."""
    v_flat = voice.flatten().view(1, -1)
    v_centered = v_flat - mean_voice
    
    c_tensor_norm = torch.matmul(v_centered, V_tensor) / stds_tensor
    c_shared_norm = torch.zeros(q_shared) # start with zero shared perturbation
    
    return torch.cat([c_tensor_norm.squeeze(0), c_shared_norm])

def fitness(voice, target_emb, texts):
    """Computes mean similarity across validation sentences."""
    total = 0.0
    for t in texts:
        wav = synth.synthesize(t, voice)
        if len(wav) == 0 or np.abs(wav).max() < 1e-4:
            return 0.0
        s = sim.similarity_to_target(wav, target_emb)
        total += s
    return total / len(texts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference_dir", required=True)
    ap.add_argument("--start", required=True, help="starting .pt tensor")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--step", type=float, default=0.1, help="initial mutation step size")
    ap.add_argument("--out", default="voice.pt")
    ap.add_argument("--listen_every", type=int, default=10)
    ap.add_argument("--q_tensor", type=int, default=15, help="number of full-tensor PCA components")
    ap.add_argument("--q_shared", type=int, default=10, help="number of row-shared PCA components")
    args = ap.parse_args()

    q_tot = args.q_tensor + args.q_shared

    # Load target reference speaker embedding
    target = sim.target_embedding(args.reference_dir)
    
    # Load all stock voices and run PCA
    stock = synth.stock_voices()
    print(f"Loaded {len(stock)} stock voices. Computing PCA manifolds...")
    mean_voice, V_tensor, stds_tensor, V_shared, stds_shared = perform_pca(stock, args.q_tensor, args.q_shared)
    print("PCA computation complete. Manifold setup:")
    print(f"  Tensor PCA Components: {args.q_tensor} (explaining major vocal structures)")
    print(f"  Shared PCA Components: {args.q_shared} (explaining core identity shift)")
    
    # Initialize parameters
    start_voice = synth.load_voice(args.start)
    best_params = project_voice_to_params(start_voice, mean_voice, V_tensor, stds_tensor, args.q_tensor, args.q_shared)
    
    # Evaluate start voice
    best_voice = get_voice_from_params(best_params, mean_voice, V_tensor, stds_tensor, V_shared, stds_shared, args.q_tensor, args.q_shared)
    best_f = fitness(best_voice, target, SENTENCES)
    print(f"Starting fitness: {best_f:.4f}")

    # Set up Adaptive (1+1) Evolution Strategy (ES)
    step_size = args.step
    success_count = 0
    accepted_count = 0
    
    print(f"Beginning search optimization ({args.iters} iterations, initial step {step_size})...")
    for i in range(1, args.iters + 1):
        noise = torch.randn(q_tot)
        cand_params = best_params + step_size * noise
        
        # Clip parameters to [-3.0, 3.0] to keep them within 3 std devs of stock voices
        cand_params = torch.clamp(cand_params, min=-3.0, max=3.0)
        
        # Reconstruct voice and evaluate
        cand_voice = get_voice_from_params(cand_params, mean_voice, V_tensor, stds_tensor, V_shared, stds_shared, args.q_tensor, args.q_shared)
        f = fitness(cand_voice, target, SENTENCES)
        
        if f > best_f:
            best_params, best_f = cand_params, f
            accepted_count += 1
            success_count += 1
            print(f"Iter {i:3d}/{args.iters} | ACCEPTED #{accepted_count} | Fitness: {best_f:.4f} (improved by {f - best_f:.4f})")
            
            best_voice = get_voice_from_params(best_params, mean_voice, V_tensor, stds_tensor, V_shared, stds_shared, args.q_tensor, args.q_shared)
            torch.save(best_voice, args.out)
            
            if accepted_count % args.listen_every == 0:
                sf.write(f"listen_{accepted_count}.wav", synth.synthesize(SENTENCES[0], best_voice), synth.SR)
                print(f"  -> wrote listen_{accepted_count}.wav — GO LISTEN")
        else:
            if i % 10 == 0:
                print(f"Iter {i:3d}/{args.iters} | Best Fitness: {best_f:.4f} | Current step: {step_size:.4f}")
        
        if i % 10 == 0:
            if success_count >= 2:
                step_size *= 1.2
            else:
                step_size *= 0.85
            step_size = max(min(step_size, 0.5), 0.01)
            success_count = 0

    final_voice = get_voice_from_params(best_params, mean_voice, V_tensor, stds_tensor, V_shared, stds_shared, args.q_tensor, args.q_shared)
    torch.save(final_voice, args.out)
    sf.write("listen_final.wav", synth.synthesize(SENTENCES[0], final_voice), synth.SR)
    print(f"\nFinal search complete! Best fitness: {best_f:.4f} -> saved {args.out}")
    print("Wrote listen_final.wav — LISTEN BEFORE YOU SUBMIT")

if __name__ == "__main__":
    main()
