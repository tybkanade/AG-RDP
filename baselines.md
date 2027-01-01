# Baseline Methods: Source Code and Reproduction Notes

All baseline methods were adapted to the AG-RDP task setting: patient-level five-fold cross-validation on CT + frozen-section WSI inputs, with the same fold-specific TITAN/CONCH feature encoders as AG-RDP. Conventional fusion methods received CT and FS inputs only; generative/knowledge-transfer methods additionally used postoperative pathology WSIs as training-time privileged supervision.

| Method | Source Repository (commit) | Notes |
|--------|---------------------------|-------|
| **Perceiver** | https://github.com/lucidrains/perceiver-pytorch (commit `202cd4e`) | PyTorch reimplementation of Jaegle et al. (ICML 2021). We adapted the latent-bottleneck attention to accept concatenated CT and FS feature tokens. |
| **HFBSurv** | https://github.com/Liruiqing-ustc/HFBSurv (commit `587a000`) | Official code for Li et al., Bioinformatics 2022. We replaced genomic inputs with CT features and adapted the factorized bilinear fusion to the two-modality setting. |
| **iMD4GC** | https://github.com/ft-zhou-zzz/imd4gc (commit `bac1b9f`) | Official code for Zhou et al., The Innovation Informatics 2025. We adapted the missing-modality handling to the CT + FS setting. |
| **DPMM** | https://github.com/HKU-MedAI/DPMM (commit `17d0314`) | Official code for Chan et al., NeurIPS 2025. We used the variational Dirichlet process fusion module with CT and FS inputs. |
| **MUST** | https://github.com/KyleKWKim/MUST (commit `c5a8cdb`) | Official code for Kim & Hwang, CVPR 2026. We adapted the modality-specific representation decomposition and diffusion component to the CT + FS + postoperative pathology setting. |
| **ProtoKD** | https://github.com/SakurajimaMaiii/ProtoKD (commit `fa96162`) | Official code for Wang et al., ICASSP 2023. We adapted the prototype knowledge distillation from postoperative pathology to the FS representation. |
| **PAGHC** | https://github.com/iMoonLab/PAGHC (commit to be confirmed — repository currently unreachable) | Official code for Yan et al., MICCAI 2025. We adapted the multimodal hypergraph learning to CT and FS features. |
| **MDLM** | — | No public repository found. Reimplemented from Tian et al., npj Digital Medicine 2025 (doi:10.1038/s41746-025-01712-0). |
| **AFT-KD** | — | No public repository found. Reimplemented from Yang et al., Scientific Reports 2023, vol. 13, p. 18369. |
| **SGHF-Net** | — | No public repository found. Reimplemented from Zhu et al., Medical Image Analysis 2024, vol. 95, 103199 (arXiv:2308.04663). |
| **OSA** | — | No public repository found. Reimplemented from Yoo et al., IEEE J. Biomed. Health Inform. 2026, vol. 30, pp. 8635–8644. |
