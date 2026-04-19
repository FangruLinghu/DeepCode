# Robust CLIP Reproduction Plan

Paper: "Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings for Robust Large Vision-Language Models"

## Overview

This paper introduces FARE (Fine-tuning for Adversarially Robust Embeddings), an unsupervised adversarial fine-tuning method for CLIP vision encoders that makes them robust to adversarial perturbations while preserving the original embeddings.

## Core Contribution

FARE minimizes embedding drift under adversarial attacks without requiring any labels - it simply ensures the fine-tuned encoder produces similar embeddings to the original CLIP on adversarially perturbed images.

## Implementation Priority

1. Core FARE training implementation
2. PGD attack for adversarial training
3. Evaluation pipelines (zero-shot, LVLM)
4. Attack evaluation scripts
5. Documentation (README, requirements)
