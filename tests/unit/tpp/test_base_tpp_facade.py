"""``torchpp.tpp.base_tpp`` stays the import path of the families after their split into private modules."""

from __future__ import annotations

import subprocess
import sys

import pytest

import torchpp.tpp.base_tpp as base_tpp
from torchpp.tpp import _intensity_ci, _intensity_grid, _intensity_sampling

pytestmark = pytest.mark.unit

_ENTRIES = [
    "torchpp.tpp.base_tpp",
    "torchpp.tpp._intensity_family",
    "torchpp.tpp._density_family",
    "torchpp.tpp._generative_family",
    "torchpp.tpp._intensity_sampling",
    "torchpp.tpp._contract",
]


@pytest.mark.parametrize("module", _ENTRIES)
def test_each_module_imports_cold(module):
    code = (
        f"import {module}\n"
        "from torchpp.tpp.base_tpp import IntensityBasedTPP, DensityBasedTPP, GenerativeTPP, CIConfig, "
        "SamplingConfig, Sample, AutoregressiveTPP, TemporalPointProcess, _CONTRACT_METHODS\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-800:]


def test_config_objects_stay_defined_in_base_tpp():
    # Checkpoints store these classes by module path.
    assert base_tpp.CIConfig.__module__ == "torchpp.tpp.base_tpp"
    assert base_tpp.SamplingConfig.__module__ == "torchpp.tpp.base_tpp"
    assert set(base_tpp.__all__) >= {"IntensityBasedTPP", "DensityBasedTPP", "GenerativeTPP", "CIConfig"}


def test_intensity_family_is_composed_of_private_mixins():
    mro = base_tpp.IntensityBasedTPP.__mro__
    mixins = (
        _intensity_ci._CumulativeIntensityMixin,
        _intensity_grid._IntensityGridMixin,
        _intensity_sampling._IntensitySamplingMixin,
    )
    for mixin in mixins:
        assert mixin in mro
        public = [n for n, v in vars(mixin).items() if not n.startswith("_") and callable(v) or isinstance(v, property)]
        assert sorted(public) == sorted(n for n in public if n in {"ci_config", "use_ci"}), public
    assert base_tpp.IntensityBasedTPP._closed_form_ci is _intensity_ci._CumulativeIntensityMixin._closed_form_ci


def test_contract_guard_still_names_the_sampling_hooks():
    with pytest.raises(TypeError, match=r"overrides the public method 'sample'.*_sample_inversion"):

        class Bad(base_tpp.IntensityBasedTPP):
            def sample(self, ts=None, num_steps=1, rng=None, sampling_config=None):
                raise NotImplementedError

            def _intensities_at_queries(self, query_times, ts):
                raise NotImplementedError
