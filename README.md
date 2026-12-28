# PlantVillage Leaf Disease Classification

A comparative deep learning study of compact Convolutional Neural Networks (CNNs) and Multilayer Perceptrons (MLPs) for plant leaf disease classification.

## Research Overview

This project investigates the effects of training-data size, model capacity, and geometric data augmentation on plant disease classification using the PlantVillage dataset.

The study compares a compact CNN against a substantially larger MLP baseline and evaluates their performance across 38 crop-disease classes.

## Research Objectives

- Compare CNN and MLP classification performance.
- Investigate how training-data size affects model accuracy and macro-F1.
- Evaluate the impact of CNN architecture width.
- Examine the effect of geometric data augmentation.

## Dataset

- **Dataset:** PlantVillage
- **Source:** [Hugging Face – PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage)
- **Classes:** 38
- **Images used:** 54,305
- **Official training images:** 43,596
- **Official test images:** 10,709
- **Input resolution:** 128 × 128 RGB

The official test set was reserved for final evaluation.

## Models

### Compact CNN

- Three convolutional blocks.
- Channel widths: 32–64–128.
- Batch normalization and ReLU.
- Max pooling.
- Global average pooling.
- Dropout.
- 98,598 trainable parameters.

### MLP Baseline

- Flattened image input.
- Hidden layers: 1,024 and 512 neurons.
- ReLU activation and dropout.
- 50,876,966 trainable parameters.

## Main Results

| Model | Test Accuracy | Test Macro-F1 | Parameters |
|---|---:|---:|---:|
| Compact CNN | 95.70% | 94.18% | 98,598 |
| MLP | 78.93% | 71.81% | 50,876,966 |

The CNN achieved higher test accuracy while using approximately 516 times fewer parameters.

## Experiments

The study includes:

1. CNN versus MLP comparison.
2. Training-data fractions of 10%, 25%, 50%, and 100%.
3. CNN architecture-width comparison.
4. Geometric data augmentation comparison.

## Repository Structure

- `train.py` – Model training.
- `model.py` – Model architectures.
- `eval_test.py` – Test-set evaluation.
- `make_figures.py` – Figure generation.
- `figures/` – Experimental visualizations.
- `requirements.txt` – Python dependencies.
- `main.tex` – Research paper source.
- `PlantVillage_Leaf_Disease_Classification.pdf` – Research paper.
- JSON and CSV files – Experimental results.

## Installation

Clone the repository:

```bash
git clone https://github.com/abdullahinasirismail98-beep/plantvillage-leaf-disease-classification.git
cd plantvillage-leaf-disease-classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```


## Running Experiments

### Train the CNN

```bash
python train.py --model cnn --channels 32 64 128 --data-fraction 1.0 --epochs 10
```

### Train the MLP baseline

```bash
python train.py --model mlp --data-fraction 1.0 --epochs 5
```

### Train with a smaller dataset

```bash
python train.py --model cnn --data-fraction 0.1 --epochs 5
```

### Train with data augmentation

```bash
python train.py --model cnn --augment --epochs 5
```

### Evaluate on the official test set

```bash
python train.py --model cnn --eval-test
```

### Generate research figures

```bash
python make_figures.py
```

Training results are saved in the `results/` directory as JSON files. Model checkpoints are also saved during training.

**Note:** These are example commands using the script's supported arguments. Exact reproduction of the reported experiments also depends on the original dataset split, training configuration, and software environment.



### Independent Official Test Evaluation

First, train both models using the configurations that generate the expected checkpoint filenames:

```bash
python train.py --model cnn --channels 32 64 128 --data-fraction 1.0 --augment false --epochs 10
```

```bash
python train.py --model mlp --data-fraction 1.0 --epochs 5
```

Then run the independent evaluation script:

```bash
python eval_test.py
```

The script evaluates both saved checkpoints on the official PlantVillage test set and generates:

- `results/final_test_cnn.json`
- `results/final_test_mlp.json`


## Limitations

- Experiments use a single random seed.
- PlantVillage images were captured under controlled laboratory conditions.
- The models were not evaluated on field-collected photographs.
- Parameter count alone does not establish real-world mobile deployment efficiency.

## Future Work

- Multi-seed experimental replication.
- Longer training budgets.
- Deeper CNN architectures.
- Transfer-learning comparisons.
- Evaluation on real-world field images.

## Author

**Abdullahi Nasir Ismail**

Artificial Intelligence  
Xi'an Shiyou University, Xi'an, China

## Research Paper

The full research paper is available in this repository:

[Download the Research Paper](PlantVillage_Leaf_Disease_Classification.pdf)

---

*This repository accompanies an undergraduate research project on efficient deep learning for plant disease classification.*
