# Arabic Sign Language Recognition

Deep learning models that recognize continuous Arabic sign language: they read a signed sentence as a sequence of body, hand and lip pose keypoints and output the sequence of signs as Arabic text.

## Approach

- **Input:** pose keypoint sequences (hands, lips and body) extracted from sign-language videos
- **Output:** the sequence of signs (glosses) in each sentence
- **Training:** CTC (Connectionist Temporal Classification) loss, so the model learns the alignment between video frames and signs on its own
- **Decoding:** CTC decoding, including beam search
- **Evaluation:** word error rate (WER) on held-out sentences

## Models

| Notebook | Model | Size | Best validation WER |
|---|---|---|---|
| [`bilstm_attention_cslr.ipynb`](notebooks/bilstm_attention_cslr.ipynb) | BiLSTM + multi-head self-attention | 9.6M parameters | 29.6% |
| [`transformer_cslr.ipynb`](notebooks/transformer_cslr.ipynb) | Transformer encoder | | 36.0% |

The BiLSTM + attention model performed best. Training used keypoint normalization, data augmentation, learning-rate scheduling and early stopping.

## Dataset

The models were trained on the **Isharah** continuous sign-language dataset (pose data):

- 9,500 training sentences
- 949 validation sentences
- 675-sign vocabulary

The work builds on the public [Pose86K-CSLR-Isharah](https://github.com/gufranSabri/Pose86K-CSLR-Isharah) baseline. The dataset is not included in this repository; get it from the dataset's official source.

## Running the notebooks

The notebooks were run on Google Colab with a GPU. Put the dataset files in a `data/` folder:

```
data/
  pose_data_isharah1000_hands_lips_body_May12.pkl
  train.csv
  dev.csv
```

Python packages: `torch`, `numpy`, `pandas`, `matplotlib`, `tqdm`

## Tech

Python, PyTorch, BiLSTM, self-attention, Transformer, CTC loss, Google Colab (GPU)
