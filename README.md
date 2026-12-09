<div align="center">

# OracleGraphMamba

### GraphMamba-Based Stroke Topology Encoding for Skeleton-Guided Oracle Bone Script Modernization

**AAAI 2027** · Main Technical Track

Yijie Xu<sup>1</sup>, Shiyi Weng<sup>1</sup>, Jinxuan Fang<sup>1</sup>, Chenghang Li<sup>1</sup>, Fei Chao<sup>1,2*</sup>, Xiang Chang<sup>2</sup>, Changjing Shang<sup>2</sup>, Qiang Shen<sup>2</sup>

<sup>1</sup>School of Informatics, Xiamen University  <sup>2</sup>Department of Computer Science, Aberystwyth University

[**🌐 Project Page**](https://onejie6.github.io/Oracle-Graphmamba/) · **Paper** (proceedings link coming soon) · [**Code**](#code) · [**Citation**](#citation)

<img src="assets/teaser.gif" width="90%" alt="From an oracle bone glyph to its stroke graph to the modern character">

<sub>The stroke graph lights up in Fiedler order, then the diffusion model draws the modern character in 50 DDIM steps.</sub>

</div>

---

## TL;DR

An oracle bone glyph is often eroded and fragmented, yet its modern counterpart must be complete, legible and
faithful to the source. OracleGraphMamba turns the thinned oracle skeleton into a **stroke graph**, encodes it with a
**local GatedGCN + bidirectional Mamba** over a spectral (Fiedler) serialization, and uses the resulting tokens to
condition a **diffusion U-Net**, while a separate category embedding fixes the target identity.

## Highlights

| | |
|---|---|
| 🧩 **Explicit stroke topology** | Strokes become graph nodes; geometric and traversal edges keep contacts and continuity that raster pixels lose. |
| 🔁 **Local–global encoding** | Residual GatedGCN for local attachment, bidirectional Mamba over a Fiedler order for character-wide context. |
| 🎯 **Category + graph conditioning** | The category says *which* character; the graph says *how* this instance is laid out. |
| 📈 **Results** | 80.1% OCR-Acc, 28.6 FID and 75.8% Topo-F1 on paired HUST-OBC, best among all compared methods on every metric. |

## Method

```mermaid
flowchart LR
    A[Oracle image] --> B[Thinning &amp; stroke tracing]
    B --> C[Stroke graph<br/>8-D node features]
    C --> D[Residual GatedGCN<br/>local contacts]
    C --> E[Fiedler serialization]
    E --> F[Bidirectional Mamba<br/>global context]
    D --> G[Adaptive fusion]
    F --> G
    G -->|structural tokens| H[Diffusion U-Net<br/>cross-attention]
    I[Category embedding] --> H
    H --> J[Modern glyph]
```

<details>
<summary><b>Full framework figure</b></summary>

<img src="assets/framework.png" width="100%" alt="OracleGraphMamba framework">

</details>

## Results

<div align="center">
<img src="assets/tradeoff.svg" width="48%" alt="Accuracy-quality trade-off">
</div>

| Method | OCR-Acc ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ | Topo-F1 ↑ |
|---|---|---|---|---|---|
| Pix2Pix | 61.8 | .589 | .276 | 55.1 | 58.9 |
| CycleGAN | 58.4 | .563 | .302 | 60.4 | 55.7 |
| ControlNet-style | 72.4 | .656 | .195 | 39.1 | 68.6 |
| OBSD | 75.3 | .673 | .178 | 35.4 | 71.2 |
| **OracleGraphMamba** | **80.1** | **.714** | **.151** | **28.6** | **75.8** |

<sub>Table 3 of the paper; three-seed means.</sub>

<details>
<summary><b>Results by structural difficulty</b></summary>

| Subset | OBSD | Ours | Gain |
|---|---|---|---|
| Simple | 83.1 | 85.9 | +2.8 |
| Left–right | 77.0 | 81.5 | +4.5 |
| Upper–lower | 75.8 | 80.6 | +4.8 |
| Enclosure | 70.2 | 76.1 | +5.9 |
| Damaged inputs | 64.1 | 71.4 | +7.3 |

</details>

## Interactive demo

Compare oracle inputs with our outputs, explore stroke graphs node by node, and step through the denoising process on the
[**project page**](https://onejie6.github.io/Oracle-Graphmamba/#explore).

## Gallery

<img src="assets/examples.png" width="100%" alt="Oracle input, stroke graph, output and target">

<sub>One test sample per structure type. Stroke colors follow the Fiedler order.</sub>

<details>
<summary><b>Watch the graph steer the layout</b></summary>

<img src="assets/graph_swap.gif" width="80%" alt="Swapping the stroke graph changes the layout">

<sub>An example: the category stays fixed while the stroke graph comes from another oracle instance of the same character; the generated layout follows the graph.</sub>

</details>

## Code

This repository releases the **core components** of OracleGraphMamba:

| Component | File |
|---|---|
| Stroke extraction and vectorization | `data/obc_point_counter_vector.py` |
| Stroke-graph construction (8-D node features, geometric and traversal edges, masked repair) | `data/graph_builder.py` |
| Fiedler serialization | `data/serialization.py` |
| Graph batching | `data/graph_batch.py` |
| Stroke-topology encoder (residual GatedGCN + bidirectional Mamba + adaptive fusion) | `models/structure_encoder.py` |
| Structural tokens (node embeddings + Fourier endpoint encoding) | `models/tokens.py` |
| Graph- and category-conditioned diffusion U-Net and training objective | `models/diffusion.py`, `models/modules.py` |
| Model hyperparameters | `configs/model.yaml` |

### Quick start

```bash
pip install -r requirements.txt          # mamba-ssm needs a CUDA GPU

# 1. An oracle bone image -> its stroke graph, drawn in Fiedler order
python examples/build_graph.py path/to/oracle.png --out graph.png

# 2. Encoder -> structural tokens -> diffusion U-Net -> training loss
python examples/forward_check.py path/to/oracle.png
```

<img src="assets/graph_demo.png" width="70%" alt="An oracle bone glyph and its stroke graph in Fiedler order">

The data pipeline, training scripts, sampler and pretrained weights are not part of this release.
Images can be obtained from [HUST-OBC](https://github.com/Pengjie-W/HUST-OBC).

## Citation

```bibtex
@inproceedings{xu2027oraclegraphmamba,
  title     = {OracleGraphMamba: GraphMamba-Based Stroke Topology Encoding for Skeleton-Guided Oracle Bone Script Modernization},
  author    = {Xu, Yijie and Weng, Shiyi and Fang, Jinxuan and Li, Chenghang and Chao, Fei and Chang, Xiang and Shang, Changjing and Shen, Qiang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

This work was supported by the National Key Research and Development Program of China (Grant No. 2026YFE0122800), the XMU Training Program of Innovation for Undergraduates (Project No. S202610384579), the Xiamen Municipal Natural Science Foundation Project (No. 3502Z202573010), and the Key Program of the National Natural Science Foundation of China Joint Fund (No. U23A20383).
We thank the authors of [HUST-OBC](https://github.com/Pengjie-W/HUST-OBC) for the dataset.

## Contact

Fei Chao (corresponding author): fchao@xmu.edu.cn
