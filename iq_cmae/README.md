# IQ-CMAE

See the [training and evaluation commands](../README.md) and the [TNNLS article](https://doi.org/10.1109/TNNLS.2026.3728415). The encoder and pretraining model are defined in [models/iqcmae_model.py](models/iqcmae_model.py).

## Model

A 224 × 224 input contains three constellation channels, two GAF channels and one spectrogram channel. Each view uses 16 × 16 patches. A common mask hides 75% of spatial positions during pretraining.

For S=9, one private transformer block processes each view. At each visible patch index, the encoder concatenates three 192-dimensional embeddings **along the feature axis** and projects 576 features to 192. Nine shared blocks then process the fused sequence. For S=12, the same projection precedes all transformer blocks. Both settings have 12 blocks in total.

Section III-B of the paper describes concatenation along the token dimension. This implementation preserves the patch count and explicitly adds the learned feature projection. Inference uses 196 patches and one class token. Mean pooling excludes the class token.

The training model reconstructs all three views from the fused representation. A masked student and an unmasked momentum teacher use clean and noisy images respectively. K=4 restricts contrastive updates to the final four **transformer blocks** by freezing earlier block parameters during the contrastive pass. Gradients still reach patch embeddings and the fusion projection. This differs from detaching the hidden state in Eq. (7). The teacher starts with copied network weights and separately initialized class and positional embeddings.

The positional embedding utilities are adapted from [MAE](https://github.com/facebookresearch/mae). See [MAE-LICENSE](models/MAE-LICENSE) for attribution and noncommercial terms.
