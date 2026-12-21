# Datasets

`torchpp.datasets` is the catalogue of every named dataset of TorchPP and loads them in one call.
It covers the seven EasyTPP benchmarks, the thirteen unmarked benchmarks and the synthetic
presets. [Data](./data.md) describes the formats and loaders behind it.

```python
from torchpp import datasets

datasets.list_datasets("unmarked")            # DatasetInfo entries; family=None lists all
datasets.info("taxi")                         # source, citation, terms, download command, config
seqs = datasets.load("taxi", "train")         # list[MVEventData] in native time units
seqs = datasets.load("taxi", "test", limit=50)
splits = datasets.load_splits("unmarked_pubg")                    # {"train", "val", "test"}
seqs = datasets.load("unmarked_pubg", split_protocol="editpp")
datasets.card("unmarked_pubg", "test")        # dataset_card of that split
seqs = datasets.load("synthetic_mv_hawkes", "val")               # simulated on the fly
```

Names: benchmark sets use their short name (`taxi`), unmarked sets the prefix `unmarked_`
(`unmarked_taxi`, which differs from the EasyTPP `taxi`) and synthetic presets `synthetic_`. `root`
defaults to `$TORCHPPDATA` (`~/data/torchpp`). `load` goes through the dataset registry, so it
returns what `train.py` sees for `entry.config`, the same `dataset_type` and `dataset:` block as the
presets in `configs/data/`.

## Getting the data

TorchPP does not ship third-party data and nothing is downloaded unless you ask for it. If the files
are missing, `load` raises `DatasetNotFoundError` (a `FileNotFoundError`) whose message holds the
exact command, for example

```bash
python scripts/data_prep/download_benchmark_datasets.py --datasets taxi
python scripts/data_prep/prepare_unmarked_benchmarks.py --names pubg
```

`load(name, download=True)` runs the same code (it needs network access and the source checkout, since
the scripts live in `scripts/data_prep/`). The unmarked download checks the pinned MD5 checksums of
the source files, the Taobao download compares the paper's checksums. Synthetic presets need no files.

## Catalogue

The tables are generated from the catalogue by `python scripts/data_prep/datasets_table.py --write`.
The statistics of the EasyTPP sets are those of the train split in the
[card table](./data.md#dataset-cards). The terms column is a pointer, not legal advice: the data
belongs to the original publishers, so check their terms before redistributing it or publishing
results. The original references of the EasyTPP sets are those stated in the EasyTPP paper (Xue et al.,
2024); for Earthquake and Volcano the paper names none, and the unmarked real-world sets are cited
as distributed with Add-Thin (Lüdke et al., 2023), without an original source.

<!-- datasets-table:begin -->

### EasyTPP benchmarks

| name | D | sequences (all splits) | events (train) | len mean (train) | mean gap (train) | source | terms | obtain |
|---|---|---|---|---|---|---|---|---|
| `taxi` | 10 | 2,000 | 51,854 | 37.04 | 0.2246 | EasyTPP release on Hugging Face (huggingface.co/easytpp/taxi); original: Whong 2014 (NYC taxi trip data) | Third-party data under the terms of the original publisher; check them before redistributing. | `download_benchmark` |
| `stackoverflow` | 22 | 2,203 | 90,497 | 64.59 | 0.8891 | EasyTPP release on Hugging Face (huggingface.co/easytpp/stackoverflow); original: Leskovec and Krevl 2014 (SNAP) | Third-party data under the terms of the original publisher; check them before redistributing. | `download_benchmark` |
| `retweet` | 3 | 12,055 | 369,731 | 41.08 | 13.33 | EasyTPP release on Hugging Face (huggingface.co/easytpp/retweet); original: Zhou et al. 2013 (ICML) | Third-party data under the terms of the original publisher; check them before redistributing. | `download_benchmark` |
| `amazon` | 16 | 9,227 | 288,377 | 44.68 | 0.5218 | EasyTPP release on Hugging Face (huggingface.co/easytpp/amazon); original: Ni 2018 (Amazon review data) | Third-party data under the terms of the original publisher; check them before redistributing. | `download_benchmark` |
| `earthquake` | 7 | 4,300 | 49,363 | 16.45 | 1.298 | EasyTPP release on Hugging Face (huggingface.co/easytpp/earthquake); original: processed version distributed by EasyTPP; original source not verified | Third-party data under the terms of the original publisher; check them before redistributing. | `download_benchmark` |
| `volcano` | 1 | 631 | 5,904 | 14.76 | 817.2 | EasyTPP release on Hugging Face (huggingface.co/easytpp/volcano); original: processed version distributed by EasyTPP; original source not verified | Third-party data under the terms of the original publisher; check them before redistributing. | `download_benchmark` |
| `taobao` | 17 | 2,000 | 75,205 | 57.85 | 0.8081 | EasyTPP release on Hugging Face (huggingface.co/easytpp/taobao); original: Xue et al. 2022 (HYPRO) | Third-party data under the terms of the original publisher; check them before redistributing. | `download_benchmark` |

### Unmarked benchmarks

| name | D | sequences | source | citation | terms | obtain |
|---|---|---|---|---|---|---|
| `unmarked_hawkes1` | 1 | 1,000 | github.com/shchur/triangular-tpp (data/hawkes1.pkl), as used by Add-Thin, EdiTPP and EventFlow | Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023) | Simulated data (process definitions of Omi et al. 2019); no separate terms stated by TorchPP. | `download_unmarked` |
| `unmarked_hawkes2` | 1 | 1,000 | github.com/shchur/triangular-tpp (data/hawkes2.pkl), as used by Add-Thin, EdiTPP and EventFlow | Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023) | Simulated data (process definitions of Omi et al. 2019); no separate terms stated by TorchPP. | `download_unmarked` |
| `unmarked_nonstationary_poisson` | 1 | 1,000 | github.com/shchur/triangular-tpp (data/nonstationary_poisson.pkl), as used by Add-Thin, EdiTPP and EventFlow | Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023) | Simulated data (process definitions of Omi et al. 2019); no separate terms stated by TorchPP. | `download_unmarked` |
| `unmarked_nonstationary_renewal` | 1 | 1,000 | github.com/shchur/triangular-tpp (data/nonstationary_renewal.pkl), as used by Add-Thin, EdiTPP and EventFlow | Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023) | Simulated data (process definitions of Omi et al. 2019); no separate terms stated by TorchPP. | `download_unmarked` |
| `unmarked_self_correcting` | 1 | 1,000 | github.com/shchur/triangular-tpp (data/self_correcting.pkl), as used by Add-Thin, EdiTPP and EventFlow | Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023) | Simulated data (process definitions of Omi et al. 2019); no separate terms stated by TorchPP. | `download_unmarked` |
| `unmarked_stationary_renewal` | 1 | 1,000 | github.com/shchur/triangular-tpp (data/stationary_renewal.pkl), as used by Add-Thin, EdiTPP and EventFlow | Omi et al. 2019 (process definitions), as distributed with Add-Thin (Lüdke et al. 2023) | Simulated data (process definitions of Omi et al. 2019); no separate terms stated by TorchPP. | `download_unmarked` |
| `unmarked_pubg` | 1 | 3,001 | github.com/shchur/triangular-tpp (data/pubg.pkl), as used by Add-Thin, EdiTPP and EventFlow | as distributed with Add-Thin (Lüdke et al. 2023); original source not verified | Third-party data under the terms of the original publisher; check them before redistributing. | `download_unmarked` |
| `unmarked_reddit_askscience_comments` | 1 | 1,356 | github.com/shchur/triangular-tpp (data/reddit_askscience_comments.pkl), as used by Add-Thin, EdiTPP and EventFlow | as distributed with Add-Thin (Lüdke et al. 2023); original source not verified | Third-party data under the terms of the original publisher; check them before redistributing. | `download_unmarked` |
| `unmarked_reddit_politics_submissions` | 1 | 1,094 | github.com/shchur/triangular-tpp (data/reddit_politics_submissions.pkl), as used by Add-Thin, EdiTPP and EventFlow | as distributed with Add-Thin (Lüdke et al. 2023); original source not verified | Third-party data under the terms of the original publisher; check them before redistributing. | `download_unmarked` |
| `unmarked_taxi` | 1 | 182 | github.com/shchur/triangular-tpp (data/taxi.pkl), as used by Add-Thin, EdiTPP and EventFlow | as distributed with Add-Thin (Lüdke et al. 2023); original source not verified | Third-party data under the terms of the original publisher; check them before redistributing. | `download_unmarked` |
| `unmarked_twitter` | 1 | 2,019 | github.com/shchur/triangular-tpp (data/twitter.pkl), as used by Add-Thin, EdiTPP and EventFlow | as distributed with Add-Thin (Lüdke et al. 2023); original source not verified | Third-party data under the terms of the original publisher; check them before redistributing. | `download_unmarked` |
| `unmarked_yelp_airport` | 1 | 319 | github.com/shchur/triangular-tpp (data/yelp_airport.pkl), as used by Add-Thin, EdiTPP and EventFlow | as distributed with Add-Thin (Lüdke et al. 2023); original source not verified | Third-party data under the terms of the original publisher; check them before redistributing. | `download_unmarked` |
| `unmarked_yelp_mississauga` | 1 | 319 | github.com/shchur/triangular-tpp (data/yelp_mississauga.pkl), as used by Add-Thin, EdiTPP and EventFlow | as distributed with Add-Thin (Lüdke et al. 2023); original source not verified | Third-party data under the terms of the original publisher; check them before redistributing. | `download_unmarked` |

### Synthetic presets

| name | D | description | terms | config |
|---|---|---|---|---|
| `synthetic_hawkes1` | 1 | Omi-style hawkes1 process; independent simulations with known true log-likelihood | Generated data; MIT (as TorchPP). | `process: hawkes1` |
| `synthetic_hawkes2` | 1 | Omi-style hawkes2 process; independent simulations with known true log-likelihood | Generated data; MIT (as TorchPP). | `process: hawkes2` |
| `synthetic_self_correcting` | 1 | Omi-style self_correcting process; independent simulations with known true log-likelihood | Generated data; MIT (as TorchPP). | `process: self_correcting` |
| `synthetic_nonstationary_poisson` | 1 | Omi-style nonstationary_poisson process; independent simulations with known true log-likelihood | Generated data; MIT (as TorchPP). | `process: nonstationary_poisson` |
| `synthetic_stationary_renewal` | 1 | Omi-style stationary_renewal process; independent simulations with known true log-likelihood | Generated data; MIT (as TorchPP). | `process: stationary_renewal` |
| `synthetic_nonstationary_renewal` | 1 | Omi-style nonstationary_renewal process; independent simulations with known true log-likelihood | Generated data; MIT (as TorchPP). | `process: nonstationary_renewal` |
| `synthetic_mv_hawkes` | 3 | 3-type Hawkes process with known branching matrix; independent simulations with known true log-likelihood | Generated data; MIT (as TorchPP). | `process: mv_hawkes` |

<!-- datasets-table:end -->
