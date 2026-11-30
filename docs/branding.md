# Branding & Visual Identity

The **rinfer** visual identity reflects bare-metal GPU throughput, paged memory geometry, unified multimodal serving, and single-binary operational simplicity.

---

## Logo Suite

All official vector assets live in [`assets/`](../assets/):

| Asset | File | Dimensions (`viewBox`) | Intended Use |
|---|---|---|---|
| **App Icon / Mark** | `assets/logo-mark.svg` | `256 x 256` | Favicons, avatars, crates.io badge, square icons |
| **Dark Mode Lockup** | `assets/logo-dark.svg` | `640 x 160` | GitHub dark theme README, dark slides, dark docs |
| **Light Mode Lockup** | `assets/logo-light.svg` | `640 x 160` | Light theme README, whitepapers, light docs |
| **System Architecture** | `assets/architecture.svg` | `960 x 440` | Technical documentation, README architecture overview |

### Dark & Light Responsive Embedding

GitHub and CommonMark renderers that support `<picture>` media queries automatically adapt using:

```html
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
  <img alt="rinfer - Unified AI Inference Engine" src="assets/logo-dark.svg" width="520">
</picture>
```

---

## Color Palette

| Token | Hex | Role |
|---|---|---|
| **Ember Light** | `#FF8A3D` | Primary monogram highlight, top KV slice, gradient start |
| **Ember Core** | `#E85D2A` | Primary Ember copper identity, active Metal accent |
| **Ember Deep** | `#B83B14` | Shadow gradient stop, bottom spine block |
| **Silicon Cyan** | `#22D3EE` | Tensor spark node, runtime layer highlights, CUDA accent |
| **Obsidian Slate** | `#0D1117` | Mark container background, architecture card surface |
| **Surface Slate** | `#161B22` | Component boxes, UI cards |
| **Ink Dark (Light Theme)** | `#0F172A` | Wordmark color on light backgrounds |
| **Ink Light (Dark Theme)** | `#F8FAFC` | Wordmark color on dark backgrounds |
| **Muted Metadata** | `#94A3B8` / `#475569` | Monospace subtitles and secondary labels |

---

## Symbol Geometry & Usage Rules

1. **Stacked-Slice `R` Monogram**: The three segmented vertical spine blocks represent physical KV cache pages and layer sharding, while the angled forward leg denotes directional token throughput.
2. **Silicon Cyan Compute Node**: The cyan vector link at the upper right anchors the hardware compute connection across Metal, CUDA, and CPU targets.
3. **Clear Space**: Maintain at least 25% of the mark width (`64px` on a `256px` badge) around all sides of the mark and horizontal lockups.
4. **No Distortion or Recoloring**: Keep SVG aspect ratios locked (`1:1` for `logo-mark.svg`, `4:1` for horizontal lockups) and do not recolor the Ember / Cyan gradient pair with unrelated hues.
