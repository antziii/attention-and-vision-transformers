# Attention and vision transformers
Angeliki Vasili · Harokopio University of Athens

How does scaling change attention weights? How much of a pretrained vision model needs to be retrained for pet breed classification? This project explores these questions in three independent Python scripts.

## [View the executed Colab notebook](attention_and_vision_transformers.ipynb)

![Synthetic cross-attention example](cross-attention.png)

The five Greek queries attend to three English keys. The synthetic weights illustrate the computation, not a learned translation.

The saved Colab run passed both NumPy vs. PyTorch attention checks. The encoder has 133,642 parameters and returned two sets of ten logits. ResNet-50 and ViT-B/16 each returned 37 logits for one synthetic image with randomly initialized weights.

To repeat the quick checks, upload the notebook to Google Colab and run all cells. For full training, select a GPU and enable RUN_FULL_TRAINING before running the final cell. The saved run did not train either classifier.

## Experiments

| Script | What to inspect |
|---|---|
| [attention.py](attention.py) | Compare scaled and unscaled attention maps. English self-attention produces a 3 × 3 map. Five Greek queries attending to three English keys produce a 5 × 3 map. The script compares the NumPy outputs with PyTorch. |
| [encoder.py](encoder.py) | Inspect parameter shapes and counts for a two-layer Transformer encoder with four heads and learned position embeddings. |
| [vision_transfer.py](vision_transfer.py) | Compare ResNet-50 and ViT-B/16 with linear probing and full fine-tuning on Oxford-IIIT Pet. Inspect the confusion matrices for breed-level errors. |

**Reported result.** In the original coursework run, ViT-B/16 with linear probing achieved the highest test accuracy of the four configurations (92.53%). A new training run may yield different results.

## Run

From the repository folder in a fresh Python environment, install compatible PyTorch and torchvision builds. Run any script independently.

```bash
python -m pip install -r requirements.txt
python attention.py
python encoder.py
python vision_transfer.py
```

The vision experiment downloads the dataset and model weights and trains four configurations. A GPU is recommended. Plots are saved in the working directory.

## Attention demo inputs

The original course matrices are not included. By default the demo generates synthetic embeddings and projection matrices with NumPy seed 42. The maps illustrate the calculation and have no learned linguistic meaning. They will differ from the original coursework figures.

To use the original inputs, place E.npy, vocab.json and the six W_{Q,K,V}_{self,cross}.npy files in part_1_matrices/ in the working directory. An incomplete folder will raise a file error. The encoder and vision experiments do not use these files.
