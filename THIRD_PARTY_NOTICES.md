# Third-party notices

TorchPP is released under the MIT License (`LICENSE`). Parts of it are adapted from the projects below
and remain under their original licenses.

## EasyTPP

- Source: https://github.com/ant-research/EasyTemporalPointProcess
- License: Apache License 2.0 (`LICENSES/Apache-2.0.txt`)
- Copyright 2022 The EasyTPP Authors. All rights reserved.
- EasyTPP NOTICE: "EasyTPP is a open source tool developed by Machine Intelligence Team.
  Copyright (c) 2020-2022, Ant Group Holding Limited. Licensed under the Apache License, Version 2.0."

Adapted and modified for TorchPP:

| TorchPP file | Adapted from (EasyTPP) |
|---|---|
| `torchpp/modules/nn/attnhp.py` | `torch_attnhp.py`, `torch_baselayer.py` |
| `torchpp/modules/nn/encoder.py` (`ContTimeLSTMCell`, `GRUEncoder`) | `torch_nhp.py`, `torch_intensity_free.py` |
| `torchpp/modules/nn/lognormal_mixture.py` | `torch_intensity_free.py` |
| `torchpp/modules/nn/heads.py` (`ScaledSoftplus`, `THPHead`, `SAHPHead`, `CTLSTMHead`) | `torch_baselayer.py`, `torch_thp.py`, `torch_sahp.py`, `torch_nhp.py` |
| `torchpp/modules/nn/s2p2.py`, `S2P2Process` in `torchpp/tpp/neural.py` | `torch_s2p2.py`, `ssm/models.py`, `ssm/initializers.py` (EasyTPP commit 19f6270) |
| `torchpp/modules/nn/anhn.py`, `ANHNProcess` in `torchpp/tpp/neural.py` | `torch_anhn.py`, `torch_baselayer.py` (EasyTPP commit 19f6270) |

EasyTPP's implementations of these models follow the original authors' code, with exceptions (the THP current-interval term, the NHP readout bias and the integral estimator; `docs/models.md` lists the differences): NHP (Mei & Eisner, 2017),
AttNHP (Yang et al., 2022), IntensityFree (Shchur et al., 2020), THP (Zuo et al., 2020) and SAHP
(Zhang et al., 2020). Its S2P2 follows Chang et al. (NeurIPS 2025), whose HiPPO initialisation follows S4 and S5. Its ANHN follows Xue et al. (IJCNN 2021).

## HoTPP

- Source: https://github.com/ivan-chai/hotpp-benchmark (commit a3431c76088924182464d5531d1be1bc6b524098)
- License: Apache License 2.0 (`LICENSES/Apache-2.0.txt`)
- The upstream `LICENSE` is the unfilled Apache-2.0 text and the repository has no `NOTICE` file, so there is no
  copyright line to reproduce. Authors: Ivan Karpukhin and the HoTPP contributors.

Adapted and modified for TorchPP (NumPy/SciPy re-implementation of the metric definitions and baselines):

| TorchPP file | Adapted from (HoTPP) |
|---|---|
| `torchpp/evaluation/protocols/horizon.py` | `hotpp/metrics/tmap.py`, `otd.py`, `horizon.py` |
| `torchpp/forecast_baselines.py` | `hotpp/modules/most_popular.py`, `history_density.py`, `recent_history.py` |
| `torchpp/forecasters.py` (`NextK`, `DeTPP`) | `hotpp/modules/next_k.py`, `hotpp/losses/next_k.py`, `hotpp/losses/detection.py`, `experiments/methods/detection.yaml` (loss structure, matching cost, presence calibration); method after Karpukhin and Savchenko, DeTPP (arXiv:2408.13131) |
| `torchpp/forecasters.py` (`Hypro`) | `hotpp/modules/hypro.py`, `hotpp/losses/hypro/bce.py`, `experiments/methods/hypro_rmtpp.yaml` (energy objective, candidate and prefix handling, selection); method after Xue et al., HYPRO (NeurIPS 2022, arXiv:2210.01753) |
| `torchpp/forecasters.py` (`Diffusion`) | `hotpp/losses/diffusion.py`, `hotpp/losses/next_k.py`, `hotpp/nn/denoiser/gru_denoiser.py`, `experiments/methods/diffusion_gru.yaml` (noise schedule, reverse step, loss terms, GRU denoiser); method after Zhou et al., non-autoregressive diffusion TPP (Expert Systems with Applications, 2025) |

## nanoGPT and Delphi

The transformer encoder in `torchpp/modules/nn/transformer.py` is adapted from Delphi, which builds on
nanoGPT.

- nanoGPT: https://github.com/karpathy/nanoGPT. Copyright (c) 2022 Andrej Karpathy. MIT License.
- Delphi: https://github.com/gerstung-lab/Delphi. Copyright (c) 2024 Gerstung Lab. MIT License
  (code only).

MIT License text (applies to every MIT-licensed project in this file):

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Add-Thin, EventFlow and editpp

The generative models `add_thin`, `eventflow` and `edit_tpp` follow the authors' public code and are
adapted and modified for TorchPP. All three projects are under the MIT License (text above).

| TorchPP file | Adapted from | Copyright |
|---|---|---|
| `torchpp/tpp/add_thin.py`, split protocol in `scripts/data_prep/prepare_unmarked_benchmarks.py`, metrics in `torchpp/evaluation/protocols/unmarked.py` | Add-Thin, https://github.com/davecasp/add-thin | Copyright (c) 2023 davecasp |
| `torchpp/tpp/eventflow.py`, metrics in `torchpp/evaluation/protocols/unmarked.py` | EventFlow, https://github.com/GavinKerrigan/eventflow | Copyright (c) 2026 Gavin Kerrigan |
| `torchpp/tpp/edit_tpp.py`, split protocol in `scripts/data_prep/prepare_unmarked_benchmarks.py`, metrics in `torchpp/evaluation/protocols/unmarked.py` | editpp, https://github.com/martenlienen/editpp | Copyright (c) 2026 David Lüdke & Marten Lienen & Technical University of Munich |
| metrics in `torchpp/evaluation/protocols/unmarked.py` (via Add-Thin) | TriTPP, https://github.com/shchur/triangular-tpp | Copyright (c) 2020 Oleksandr Shchur, Nicholas Gao, Marin Bilos |

## Reference code compared against, not copied

These repositories were read to check TorchPP's models against the authors' implementations. No code was taken
from them; where behaviour differs, `docs/models.md` says so.

- Point Set Diffusion: https://github.com/davecasp/point-set-diffusion (commit 16144a08). The repository has no
  licence file, so nothing was adapted.
- Mamba Hawkes Process: https://github.com/yuyangshen-02/Mamba-Hawkes-Process (commit 1e7adac). The repository
  declares no recognised licence, so nothing was adapted.

## Unmarked benchmark datasets

TorchPP does not distribute these datasets. `scripts/data_prep/prepare_unmarked_benchmarks.py` downloads them
only when you run it, from https://github.com/shchur/triangular-tpp (the synthetic datasets of Omi et al., 2019
and the real-world datasets of Shchur et al., 2020), and verifies pinned checksums. The terms of each dataset are
those of its original publisher; see `docs/data.md`.

