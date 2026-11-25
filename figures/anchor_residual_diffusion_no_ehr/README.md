# Anchor-Guided Residual Diffusion figure

This figure depicts the training-only postoperative WSI supervision path and
the CT + intraoperative frozen-section WSI inference path. No EHR input is
shown. Internal module sketches follow the implementation in `models/`.

## Files

- `fig.svg`: editable vector source and canonical figure.
- `fig.pdf`: vector PDF rendered from the SVG.
- `fig.png`: 2x PNG preview rendered from the SVG.
- `fig.pptx`: PowerPoint built from native editable vector shapes and text.

## Rebuild

From the repository root:

```powershell
python figures/anchor_residual_diffusion_no_ehr/render_svg.py
python C:/Users/tyb/.codex/skills/vivid-illustration-skill-main/scripts/export_architecture_pptx.py figures/anchor_residual_diffusion_no_ehr/fig.svg --out figures/anchor_residual_diffusion_no_ehr/fig.pptx --force
```

The SVG uses Arial/sans-serif. The PDF and PNG are generated directly from the
same SVG source. The PPTX contains native shapes and text rather than a
flattened image; move or edit components in PowerPoint as needed.
