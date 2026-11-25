# Figure brief

- User request: redraw the model workflow for the Multimedia Systems special issue, remove EHR, and preserve the method meaning.
- Language: English, matching the manuscript.
- Required inputs at inference: CT and intraoperative frozen-section WSI only.
- Training-only target: postoperative pathology WSI, aggregated as a feature target for residual diffusion.
- Main relations: dual-modal CMAA forms the condition; the anchor is predicted from intraoperative WSI; diffusion learns the residual between the postoperative feature and anchor; inference adds the sampled residual to the anchor; three-modal CMAA predicts invasiveness.
- Output: editable SVG, native-shape PPTX, vector PDF, and PNG preview.
- Source model checked: `models/integrated_model.py`, `models/featureExtraction.py`, `models/diffusion/anchor.py`, `models/TriModalFusionNetwork.py`.
- Prohibited content: EHR/tabular branch or postoperative WSI shown as an inference requirement.
- Visual baseline: VA-002 staged pipeline SVG asset, structurally reorganized into training-supervision and inference lanes.
