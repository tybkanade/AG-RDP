# Lung Adenocarcinoma Invasiveness Prediction

Research code for three-class lung adenocarcinoma invasiveness prediction using CT, intraoperative frozen-section WSI features, and generated postoperative WSI features.

The workflow includes modality encoders, a trimodal teacher, anchor-guided residual diffusion, and Stage-3 fusion classification. See `train.py` for the available training stages.

Patient data, pretrained weights, experiment logs, local IDE settings, project memory, and the reference paper are excluded from this repository. Configure data and checkpoint paths for your own environment before running training.
