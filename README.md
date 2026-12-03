# OracleGraphMamba

**GraphMamba-Based Stroke Topology Encoding for Skeleton-Guided Oracle Bone Script Modernization**

Yijie Xu, Shiyi Weng, Jinxuan Fang, Chenghang Li, Fei Chao, Xiang Chang, Changjing Shang, Qiang Shen

*AAAI Conference on Artificial Intelligence (AAAI-27), Main Technical Track*

---

## Overview

OracleGraphMamba converts an oracle bone glyph into a modern Chinese character image under a known target category. A deterministic front end turns the thinned oracle skeleton into a stroke graph; a residual GatedGCN and a topology-serialized bidirectional Mamba block encode it into structural tokens, which condition a diffusion U-Net through cross-attention while a separate category embedding specifies the target identity.

## Status

This repository accompanies the AAAI-27 paper and is being continuously updated. The code for data preparation, training, and evaluation will be released here.

## Citation

```bibtex
@inproceedings{xu2027oraclegraphmamba,
  title     = {OracleGraphMamba: GraphMamba-Based Stroke Topology Encoding for Skeleton-Guided Oracle Bone Script Modernization},
  author    = {Xu, Yijie and Weng, Shiyi and Fang, Jinxuan and Li, Chenghang and Chao, Fei and Chang, Xiang and Shang, Changjing and Shen, Qiang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Contact

Fei Chao (corresponding author): fchao@xmu.edu.cn
