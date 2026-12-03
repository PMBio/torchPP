"""torchpp.training.model_cards: one card per registered model, consistent with known facts, page current."""

import importlib.util
from pathlib import Path

import pytest

from torchpp.training.model_cards import COLUMNS, model_card, model_cards, model_cards_markdown
from torchpp.training.registry import MODEL_REGISTRY

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def cards():
    return {c["model_type"]: c for c in model_cards()}


def test_every_registry_entry_has_a_card(cards):
    assert list(cards) == list(MODEL_REGISTRY)
    for name, card in cards.items():
        assert card["class_name"] == MODEL_REGISTRY[name].cls.__name__
        assert card["description"] == MODEL_REGISTRY[name].description
        assert card["experimental"] == MODEL_REGISTRY[name].experimental
        assert card["num_parameters"] > 0
        assert card["config"] is not None and (ROOT / card["config"]).is_file(), name
        assert all(key in card for key, _ in COLUMNS)


def test_alias_resolves_to_its_card():
    assert model_card("hawkes") == model_card("const_exp_hawkes")


def test_closed_form_and_numerical_cumulative_intensity(cards):
    assert cards["const_exp_hawkes"]["cumulative_intensity"] == "closed form"
    assert cards["poisson"]["cumulative_intensity"] == "closed form"
    assert cards["thp"]["cumulative_intensity"] == "numerical"
    assert cards["inhibitive_const_exp_hawkes"]["cumulative_intensity"] == "numerical"


def test_density_model(cards):
    c = cards["intensity_free"]
    assert c["family"] == "density"
    assert c["cumulative_intensity"] == "n.a."
    assert not c["per_type_intensities"]
    assert c["likelihood"] == "exact"


def test_generative_models(cards):
    for name in ("add_thin", "eventflow", "edit_tpp"):
        c = cards[name]
        assert c["family"] == "generative"
        assert c["sampling"] == "generative"
        assert c["likelihood"] == "none"
        assert c["cumulative_intensity"] == "n.a."
        assert not c["per_type_intensities"]
        assert not c["terminating"]


def test_covariate_models(cards):
    covariate = {n for n, c in cards.items() if c["covariates"]}
    assert covariate == {n for n in cards if n.startswith("cov_")}
    assert all(cards[n]["family"] == "covariate" for n in covariate)


def test_intensity_models_support_terminating_and_origin(cards):
    for name in ("poisson", "const_exp_hawkes", "nhp", "intensity_free"):
        assert cards[name]["terminating"] and cards[name]["origin"]
        assert cards[name]["sampling"] in ("inversion", "thinning")


def test_parameter_count_of_const_exp_hawkes(cards):
    # D baselines + D*D excitation + D*D decay
    assert cards["const_exp_hawkes"]["num_parameters"] == 3 + 9 + 9


def test_parameter_count_excludes_frozen_parameters():
    from torchpp.training.model_cards import _build

    model = _build("edit_tpp", 1)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    assert frozen > 0
    assert model_card("edit_tpp")["num_parameters"] == sum(p.numel() for p in model.parameters()) - frozen


def test_docs_page_is_current():
    spec = importlib.util.spec_from_file_location("model_cards_script", ROOT / "scripts" / "model_cards.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.PAGE.read_text() == model_cards_markdown()


def test_marked_generative_model_is_counted_at_the_card_d(cards):
    ufm, thin = cards["ufm_tpp"], cards["add_thin"]
    assert ufm["num_parameters_D"] == 3 and thin["num_parameters_D"] == 1
    assert ufm["num_parameters"] == 44164


def test_mlp_kernel_hawkes_cards_are_neural_like_the_registry(cards):
    for name in ("inhibitive_spline_mlp_hawkes", "inhibitive_spline_mlpspline_hawkes"):
        assert cards[name]["family"] == MODEL_REGISTRY[name].family == "neural"


def test_non_generative_model_is_built_at_the_card_dimension():
    import torchpp
    from torchpp.training.registry import VALID_MODEL_TYPES, register_model

    @register_model("tmp_card_d1_only")
    class OneTypeOnly(torchpp.PoissonProcess):
        def __init__(self, D, **kw):
            if D != 1:
                raise ValueError("one event type only")
            super().__init__(D, **kw)

    try:
        with pytest.raises(ValueError, match="one event type only"):
            model_card("tmp_card_d1_only")
    finally:
        MODEL_REGISTRY.pop("tmp_card_d1_only")
        VALID_MODEL_TYPES.remove("tmp_card_d1_only")
