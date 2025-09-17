# Synergistic Alignment Network (SynAlign-Net) for Cross-Subject EEG Decoding

 This repository contains the official PyTorch implementation for the paper: **"SYNERGISTIC ALIGNMENT NETWORK FOR ROBUST CROSS-SUBJECT RSVP-EEG DECODING"**.

 SynAlign-Net is a novel framework designed to address the significant challenge of inter-subject variability in EEG-based Brain-Computer Interfaces (BCIs).  This variability causes a domain shift between users, which typically degrades the performance of classifiers for new subjects.  Our solution, SynAlign-Net, introduces a dynamic alignment adapter that synergistically aligns both the center and boundary of feature distributions across subjects, leading to more robust and accurate cross-subject EEG decoding.

 On a large 64-subject public dataset, SynAlign-Net achieves state-of-the-art performance with an AUC of **0.9383**.

## Key Features

*  **Dual-View Feature Extractor:** Captures comprehensive spatio-temporal and spectral features from raw EEG signals through parallel processing streams.
    *  A **Temporal Stream** with ResBlocks to learn dynamic waveform features.
    *  A **Graph Channel Attention** module to model the spatial relationships between EEG channels.
    *  A **Spectral Stream** to extract features from canonical frequency bands.
    *  A **Transformer Encoder** to fuse the streams and model long-range contextual dependencies.
*  **Dynamic Global Feature Alignment Adapter:** The core innovation, which performs a comprehensive domain adaptation.
    *  **Dynamic Center Alignment:** Utilizes an attention-weighted Maximum Mean Discrepancy (MMD) loss to precisely align the centers of the feature distributions.
    *  **Adversarial Boundary Alignment:** Employs a domain discriminator with a Gradient Reversal Layer (GRL) to align the boundaries of the feature space.
*  **Systematic Three-Stage Training Strategy:** Ensures stable convergence and effective personalization for new subjects.
    1.   **Reconstructive Pre-training:** A self-supervised stage on the source domain to learn robust initial representations.
    2.   **Cross-Domain Alignment:** The main adaptation stage where the model is trained on labeled source data and unlabeled target data.
    3.   **Classifier Fine-tuning:** A final, brief stage to personalize the model using a small, 10% fraction of labeled data from the target subject.

