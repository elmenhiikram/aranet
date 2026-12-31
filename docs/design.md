# ARANet model contract

[Hafsi, Ignammas and Ghazdali](https://doi.org/10.1016/j.ins.2026.123741), sections 4.1–4.2 and figures 1–2, describe the three downsampling and three upsampling steps, skip paths, grouped residual processing, separable convolutions and bottleneck attention. The paper does not publish a complete layer specification. The choices below define a reproducible implementation for issue #1.

## Calling the model

Use Python 3.10 or later. From the repository root run `python -m pip install -r requirements.txt` and `python -m unittest discover -s tests -v`.

```python
import torch
from aranet import ARANet

config = {"image_channels": 3, "use_csa": True, "use_fsa": True}
model = ARANet(**config)
image = torch.rand(2, 3, 30, 30)
noise_map = torch.full_like(image[:, :1], 25 / 255)
prediction = model(image, noise_map)
assert prediction.shape == image.shape
```

| Tensor | Shape | Convention |
| --- | --- | --- |
| Noisy image | N × C × H × W | C is 1 for grayscale or 3 for RGB. Clean image scale is [0, 1]. Noise may take values outside this interval. |
| Noise map | N × 1 × H × W | Per-pixel standard deviation in image units. Divide 8-bit sigma by 255 once. For training, broadcast one sampled level per image. |
| Clean estimate | N × C × H × W | A signed correction is added to the input. The model does not clamp or rescale the estimate. |

Use floating-point inputs with matching dtype and device. All dimensions must be positive. Separate the grayscale and RGB checkpoints because their head and tail shapes differ. No spatial divisibility constraint applies.

## From pixels to features and back

The head receives C + 1 channels. Each encoder stage saves a skip before a stride-two 3 × 3 separable convolution. Each decoder stage upsamples with a 2 × 2 transposed convolution, adds the corresponding skip and refines the sum. The tail projects to C channels.

| Scale | Width | Blocks per pass | 30 × 30 input | 31 × 27 input |
| --- | ---: | ---: | --- | --- |
| Full | 128 | 2 | 30 × 30 | 31 × 27 |
| Half | 256 | 2 | 15 × 15 | 16 × 14 |
| Quarter | 512 | 2 | 8 × 8 | 8 × 7 |
| Bottleneck | 1024 | 8 | 4 × 4 | 4 × 4 |

The bottleneck runs once. Decoder blocks mirror the other scales with independent weights. The RGB default contains 33,233,747 trainable parameters. The grayscale default contains 33,233,215. Both round to the paper's 33.23 M. Parameter count alone cannot identify the authors' exact configuration.

## Reproduction decisions

| Choice | Rationale | Owner |
| --- | --- | --- |
| Widths (128, 256, 512, 1024), depths (2, 2, 2, 8) | Concentrate capacity at low resolution and approximate the reported parameter budget. Require equal tuple lengths of at least two, positive depths and positive widths divisible by the group count. | M1 |
| Two groups, expansion factor two, GELU | The first grouped pointwise projection reduces mixing cost. The second dense pointwise projection reconnects groups. Both follow depthwise 3 × 3 filters. A 1 × 1 shortcut aligns unequal channel counts. | M1 |
| Zero padding of one, ceiling halving, additive skips | Padding preserves size at stride one. At stride two the result is ceil(H/2) × ceil(W/2). Crop the extra bottom row or right column after doubling to retain top-left alignment. Addition avoids widening the decoder. | M1 |
| Predict an additive correction | Preserves a direct path for fine detail. The training target stays the clean image. | M1 |
| CSA then FSA, independently switchable | The paper locates both at the bottleneck. Serial order lets the spectral branch see recalibrated channels. Disabling a gate replaces it with an identity. | M1 |
| CSA kernel length 5 | Figure 2 uses global spatial averaging followed by ECA. A short 1D convolution mixes neighboring channels. The sigmoid-weighted features supply channel max and mean maps to a single 7 × 7 spatial sigmoid gate. | M1 |
| FSA reduction 16, spatial hidden width 1 | Two 1 × 1 projections with GELU and sigmoid form each gate. A channel bottleneck limits cost. The spatial gate sees the channel mean, as in figure 2. | M1 |
| Orthonormal FFT, real positive gains, explicit inverse | Matching transform scales allow a phase-preserving round trip. Figure 2 shows a direct product. Issue #1 requests an inverse FFT, so the frequency gate is applied in the spectrum before spatial refinement. | M1 |
| Normalized noise, unclipped model output | Keeps the noise scale consistent across training and restoration and leaves clipping to the evaluation protocol. | M1 proposes, M2–M4 verify at integration |

FSA pools the shifted 2D magnitude over spatial frequencies to obtain one gain per channel. A spatially constant gain commutes with the inverse FFT. Multiplying the original complex coefficients by this gain preserves phase and conjugate symmetry. The real inverse is multiplied by the spatial gate and added to the input. The shift affects the descriptor only. Half-precision FFT inputs are promoted to float32 to support odd sizes.

## Integration and verification

- **M2** should retain the full constructor configuration and `model.state_dict()` together. Suggested checkpoint keys are `model_config` and `model_state_dict`. Rebuild with `ARANet(**checkpoint["model_config"])` and load the weights strictly. Optimizer state and training schedules belong to issue #2. Keep the paper's 30 × 30 patches, batch size 64, L1 loss, Adam, initial learning rate 1e-4 and uniform sigma in [0, 75] on the 8-bit scale.
- **M3** should switch to evaluation mode, use the same input units and record any clipping before metrics. Compare attention variants using separately trained checkpoints.
- **M4** should pass effective sigma in the same units as its iterate. A normalized sigma needs no further division.
- The CPU tests use seed 17 for components and 23 for integration. Compact widths exercise 16 combinations of image type, shape and attention flags. The suite also checks forward and backward passes for both full models on 30 × 30 inputs. These passed with Python 3.13.17 and PyTorch 2.15.0+cpu on an Intel i7-1260P. These checks cover numerical behavior before training. Image quality requires a trained checkpoint.
