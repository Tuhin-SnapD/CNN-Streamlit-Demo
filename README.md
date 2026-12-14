# CNN From Scratch — live Streamlit demo

A Streamlit front end for [CNN From Scratch (Pure NumPy)](https://github.com/Tuhin-SnapD/CNN).

The network code in `cnn_core.py` is the model code from that repository
(`src/cnn_from_scratch`), copied verbatim: convolution via `im2col` and BLAS,
max pooling, ReLU, the combined softmax/cross-entropy gradient and Adam, all in
plain NumPy with no deep learning framework.

`trained_model.npz` holds the weights that code trained, with the same
architecture and settings as the repository: **97.17%** on the 600 held-out
digits bundled with them.

## What the demo does

- **Draw or upload a digit** and see the prediction with the full probability
  distribution over 0-9.
- **Browse the held-out digits** the network never trained on, with their true
  labels, the prediction, a confusion matrix and the training curves of the
  shipped weights.
- **Retrain from scratch** with a live per-epoch progress bar and accuracy
  chart, using the same architecture in your browser session.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
