
**H3Former: Hypergraph-based Semantic-Aware Aggregation via Hyperbolic Hierarchical Contrastive Loss for Fine-Grained Visual Classification**

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Dataset Preparation

Set each dataset root in the matching config file:

```text
configs/cub.yaml
configs/dogs.yaml
configs/flowers.yaml
configs/nabirds.yaml
```

Expected dataset layouts:

```text
CUB_200_2011/
  images/
  images.txt
  image_class_labels.txt
  train_test_split.txt

Stanford_Dogs/
  Images/
  train_list.mat
  test_list.mat

Oxford_Flowers/
  train/<class_id>/*.jpg
  test/<class_id>/*.jpg

NA-Birds/
  images/
  images.txt
  image_class_labels.txt
  train_test_split.txt
```

## Checkpoints

Large checkpoint files are distributed outside Git history. Download the released
checkpoints separately and place them as follows:

Download `checkpoints.zip` from Baidu Netdisk:

```text
Link: https://pan.baidu.com/s/1fC24QAzuIDp0FYSSu9Z5fQ
Extraction code: FGVC
```

```text
checkpoints/cub/h3former_cub.pth
checkpoints/dogs/h3former_dogs.pth
checkpoints/flowers/h3former_flowers.pth
checkpoints/nabirds/h3former_nabirds.pth
```

## Evaluation

```bash
python h3former/engine/evaluate.py --config configs/cub.yaml --checkpoint checkpoints/cub/h3former_cub.pth
python h3former/engine/evaluate.py --config configs/dogs.yaml --checkpoint checkpoints/dogs/h3former_dogs.pth
python h3former/engine/evaluate.py --config configs/flowers.yaml --checkpoint checkpoints/flowers/h3former_flowers.pth
python h3former/engine/evaluate.py --config configs/nabirds.yaml --checkpoint checkpoints/nabirds/h3former_nabirds.pth
```

Or run the helper scripts:

```bash
bash scripts/eval_cub.sh
bash scripts/eval_dogs.sh
bash scripts/eval_flowers.sh
bash scripts/eval_nabirds.sh
```

Recorded best accuracies from the released runs:

| Dataset | Accuracy |
|---|---:|
| CUB-200-2011 | 92.7 |
| Stanford Dogs | 95.8 |
| Oxford Flowers | 99.7 |
| NA-Birds | 91.6 |

## Training

The model's label-aware forward path now applies the objective reported in the
paper from the first epoch:

```text
L_total = L_CE + 1.0 * (0.1 * L_hcon + 0.1 * L_econ + 0.1 * L_hpop)
```

`L_hcon` and `L_econ` use class labels for supervised contrastive learning,
and the hyperbolic terms use the curvature-scaled Lorentz model with `K = 0.1`.
See [docs/paper_code_consistency.md](docs/paper_code_consistency.md) for the
formula-to-code decisions.

The release still does not claim a complete reproduction recipe: optimizer,
learning-rate schedule, epoch count, and class-balanced batch sampler settings
are not specified in the accepted proof. A training entrypoint should supply
batches containing at least two examples of a class for those examples to
participate in the supervised contrastive terms.

## Citation

This paper has been accepted by IEEE Transactions on Image Processing (TIP).
Yongji Zhang and Siqi Li contributed equally; Yu Jiang is the corresponding author.

```bibtex
@article{zhang2026h3former,
  title = {H3Former: Hypergraph-based Semantic-Aware Aggregation via Hyperbolic Hierarchical Contrastive Loss for Fine-Grained Visual Classification},
  author = {Zhang, Yongji and Li, Siqi and Huang, Kuiyang and Gao, Yue and Jiang, Yu},
  journal = {IEEE Transactions on Image Processing},
  note = {Accepted},
  year = {2026}
}
```

## Acknowledgement

This release builds on Swin Transformer and common PyTorch fine-grained visual classification tooling.
