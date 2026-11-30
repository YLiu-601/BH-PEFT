[![INFORMS Journal on Computing Logo](https://INFORMSJoC.github.io/logos/INFORMS_Journal_on_Computing_Header.jpg)](https://pubsonline.informs.org/journal/ijoc)

# A Bayesian Hybrid Parameter-Efficient Fine-Tuning Method for Large Language Models

This archive is distributed in association with the [INFORMS Journal on Computing](https://pubsonline.informs.org/journal/ijoc) under the [MIT License](LICENSE).

The software and data in this repository are a snapshot of the software and data that were used in the research reported on in the paper [A Bayesian Hybrid Parameter-Efficient Fine-Tuning Method for Large Language Models](https://doi.org/10.1287/ijoc.2025.1474) by Yi Liu, Yonghang Zhou, Yang Liu, Yidong Chai, Jiaheng Xie, Daniel Dajun Zeng.

## Cite  

To cite the contents of this repository, please cite both the paper and this repo, using their respective DOIs.

https://doi.org/10.1287/ijoc.2025.1474

https://doi.org/10.1287/ijoc.2025.1474.cd

Below is the BibTex for citing this snapshot of the repository.

```bibtex
@misc{LiuZhouLiuChaiXieZeng2026,
  author =        {Yi Liu, Yonghang Zhou, Yang Liu, Yidong Chai, Jiaheng Xie, Daniel Dajun Zeng},
  publisher =     {INFORMS Journal on Computing},
  title =         {A Bayesian Hybrid Parameter-Efficient Fine-Tuning Method for Large Language Models},
  year =          {2026},
  doi =           {10.1287/ijoc.2025.1474.cd},
  url =           {https://github.com/INFORMSJoC/2025.1474},
  note =          {Available for download at https://github.com/INFORMSJoC/2025.1474},
}  
```
## Description of this repository

This repository contains the code, data instructions, and result figures/tables for the paper.

### Repository layout

- `src/` — self-contained snapshot of the code used in the paper. It bundles the modified `adapters` and `torchbnn` libraries that implement the Bayesian hybrid PEFT layers, together with the BH-PEFT fine-tuning, uncertainty-estimation and Bayesian dynamic fine-tuning scripts. See [`src/README.md`](src/README.md) for the file map and run instructions.
- `data/` — download links and descriptions for the five public datasets (Drug Reviews, IMDB, AG's News, SST2, CSQA). See [`data/README.md`](data/README.md).
- `results/` — figures and tables of the manuscript and appendix.

### Reproducing the experiments

All scripts run with the environment in `src/requirements.txt` and are meant to be executed from inside `src/` (so that the bundled `adapters` and `torchbnn` packages are imported). Dataset and HuggingFace model locations are set through the `*_REGISTRY` constants at the top of each script; update them to the local copies of the datasets described in `data/README.md`.
