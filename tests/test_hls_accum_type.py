"""The accumulator of an hls4ml hex convolution must hold weight * input sums, not weight sums."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("hls4ml")
from hls4ml.model.types import FixedPrecisionType, IntegerPrecisionType

from keras_hexagdly.hls4ml_handler import _accum_type_str


def node(
    weight_precision, input_precision=None, bias_precision=None, *, model=None, layer=None, bias=1.0
):
    """What _accum_type_str reads: the weight, bias and input variable types, and the config.

    ``model`` / ``layer`` are the ``Model`` section and the layer's own ``LayerName`` entry of the
    hls4ml config; None means no hls4ml model at all (a stand-alone call)."""
    weights = SimpleNamespace(type=SimpleNamespace(precision=weight_precision, name="weight_t"))
    bias = SimpleNamespace(
        type=SimpleNamespace(precision=bias_precision or weight_precision), data=np.full(3, bias)
    )
    variable = SimpleNamespace(type=SimpleNamespace(precision=input_precision))
    config = None
    if model is not None or layer is not None:
        sections = {"HLSConfig": {"Model": model or {}, "LayerName": {"hex": layer or {}}}}
        config = SimpleNamespace(
            get_config_value=lambda key, default=None: sections.get(key, default)
        )
    return SimpleNamespace(
        get_weights=lambda name: bias if name == "mac_bias" else weights,
        get_input_variable=(lambda: variable) if input_precision is not None else (lambda: 1 / 0),
        model=None if config is None else SimpleNamespace(config=config),
        name="hex",
    )


def test_input_integer_bits_are_added_to_the_sum_growth():
    # 112 terms -> 7 bits for the sum; the input <18,7> brings 7 more integer bits, the bias a carry
    accum = _accum_type_str(node(FixedPrecisionType(16, 3), FixedPrecisionType(18, 7)), 112)
    assert accum == "ap_fixed<31, 18>"


def test_a_larger_input_gives_a_wider_accumulator():
    narrow = node(FixedPrecisionType(16, 3), FixedPrecisionType(10, 2))
    wide = node(FixedPrecisionType(16, 3), FixedPrecisionType(20, 11))
    assert _accum_type_str(wide, 56) == "ap_fixed<34, 21>"
    assert _accum_type_str(narrow, 56) == "ap_fixed<25, 12>"


def test_integer_and_unsigned_input_types():
    integer_input = node(FixedPrecisionType(16, 3), IntegerPrecisionType(8, signed=False))
    assert _accum_type_str(integer_input, 7) == "ap_fixed<28, 15>"
    # unsigned weights on signed data: the sums can be negative, the accumulator is signed
    unsigned_weights = node(FixedPrecisionType(16, 3, signed=False), FixedPrecisionType(8, 4))
    assert _accum_type_str(unsigned_weights, 8) == "ap_fixed<24, 11>"


def test_the_accumulator_is_unsigned_only_when_every_operand_is():
    weights = FixedPrecisionType(16, 3, signed=False)
    data = FixedPrecisionType(8, 4, signed=False)
    all_unsigned = node(weights, data, FixedPrecisionType(16, 3, signed=False))
    assert _accum_type_str(all_unsigned, 8) == "ap_ufixed<24, 11>"
    no_bias = node(weights, data, FixedPrecisionType(16, 3), bias=0.0)  # a zero bias has no sign
    assert _accum_type_str(no_bias, 8) == "ap_ufixed<23, 10>"
    # a signed bias: signed, with a sign bit on top of the unsigned range of the products
    signed_bias = node(weights, data, FixedPrecisionType(16, 3))
    assert _accum_type_str(signed_bias, 8) == "ap_fixed<25, 12>"
    # an input type that cannot be read is taken as signed
    assert _accum_type_str(node(weights), 8) == "ap_fixed<21, 8>"


def test_unreadable_input_type_falls_back_to_the_weight_growth():
    assert _accum_type_str(node(FixedPrecisionType(16, 3)), 112) == "ap_fixed<24, 11>"


def test_non_fixed_weight_type_keeps_the_old_fallback():
    assert _accum_type_str(node(object(), FixedPrecisionType(18, 7)), 112) == "weight_t"


def test_finer_input_fraction_is_kept():
    # weights <8,3> have 5 fractional bits, the input <18,2> has 16: the data must not be cut to 5
    finer = node(FixedPrecisionType(8, 3), FixedPrecisionType(18, 2))
    assert _accum_type_str(finer, 7) == "ap_fixed<25, 9>"
    # a coarser input does not shrink the weights' fractional bits
    coarser = node(FixedPrecisionType(16, 3), FixedPrecisionType(6, 4))
    assert _accum_type_str(coarser, 7) == "ap_fixed<24, 11>"


def test_wide_bias_widens_the_integer_part():
    # products need 3 + 2 + 3 = 8 integer bits, the bias 12 (it starts the sum), the carry one more
    wide_bias = node(
        FixedPrecisionType(16, 3), FixedPrecisionType(4, 2), FixedPrecisionType(24, 12)
    )
    assert _accum_type_str(wide_bias, 7) == "ap_fixed<26, 13>"


# ---- ExactAccumulator / AccumPrecision ----
WEIGHTS, INPUT = FixedPrecisionType(16, 3), FixedPrecisionType(10, 2)  # 13 and 8 fractional bits


def test_by_default_the_accumulator_keeps_the_fractional_bits_of_the_finer_operand():
    assert _accum_type_str(node(WEIGHTS, INPUT), 56) == "ap_fixed<25, 12>"  # 13 fractional
    assert _accum_type_str(node(WEIGHTS, INPUT, model={}, layer={}), 56) == "ap_fixed<25, 12>"


def test_exact_accumulator_keeps_every_bit_of_the_product():
    exact = _accum_type_str(node(WEIGHTS, INPUT, model={"ExactAccumulator": True}), 56)
    assert exact == "ap_fixed<33, 12>"  # 13 + 8 = 21 fractional bits; 11 integer bits + 1 carry


def test_exact_accumulator_can_be_set_on_one_layer_and_that_wins_over_the_model():
    on_layer = node(WEIGHTS, INPUT, layer={"ExactAccumulator": True})
    assert _accum_type_str(on_layer, 56) == "ap_fixed<33, 12>"
    off_layer = node(
        WEIGHTS, INPUT, model={"ExactAccumulator": True}, layer={"ExactAccumulator": False}
    )
    assert _accum_type_str(off_layer, 56) == "ap_fixed<25, 12>"


def test_accum_precision_wins_over_exact_accumulator():
    both = node(
        WEIGHTS,
        INPUT,
        model={"ExactAccumulator": True},
        layer={"AccumPrecision": "ap_fixed<40,12>"},
    )
    assert _accum_type_str(both, 56) == "ap_fixed<40,12>"


def test_exact_accumulator_without_a_readable_input_type_only_adds_the_carry_bit():
    unknown_input = node(WEIGHTS, model={"ExactAccumulator": True})
    # products: 3 + 0 + 6 = 9 integer bits, 13 fractional; the carry of the bias addition makes 10
    assert _accum_type_str(unknown_input, 56) == "ap_fixed<23, 10>"


def test_exact_accumulator_keeps_the_fractional_bits_of_a_finer_bias():
    fine_bias = FixedPrecisionType(30, 4)  # 26 fractional bits, finer than the 21 of the product
    exact = node(WEIGHTS, INPUT, fine_bias, model={"ExactAccumulator": True})
    assert _accum_type_str(exact, 56) == "ap_fixed<38, 12>"  # 26 fractional, max(11, 4) + 1 integer
    default = node(WEIGHTS, INPUT, fine_bias)
    assert _accum_type_str(default, 56) == "ap_fixed<25, 12>"  # unchanged: the bias is truncated


def test_the_carry_of_a_bias_is_in_the_default_accumulator_too():
    """1.96875 * 7.96875 + 1.96875 = 17.66 came out as -14.34: the products fill the type, and the
    bias wrapped it around. hls4ml's own convolutions have this bit."""
    weights, data = FixedPrecisionType(8, 2), FixedPrecisionType(8, 3, signed=False)
    assert _accum_type_str(node(weights, data), 1) == "ap_fixed<12, 6>"
    assert _accum_type_str(node(weights, data, bias=0.0), 1) == "ap_fixed<11, 5>"  # nothing to add


def test_a_bias_of_zeros_does_not_widen_the_exact_accumulator():
    # use_bias=False still gives hls4ml a zero bias array, typed with the (wide) default precision
    wide_default = FixedPrecisionType(32, 12)
    model = {"ExactAccumulator": True}
    no_bias = node(
        FixedPrecisionType(7, 2), FixedPrecisionType(6, 3), wide_default, model=model, bias=0.0
    )
    with_bias = node(FixedPrecisionType(7, 2), FixedPrecisionType(6, 3), wide_default, model=model)
    assert _accum_type_str(no_bias, 7) == "ap_fixed<17, 9>"
    assert _accum_type_str(with_bias, 7) == "ap_fixed<33, 13>"


@pytest.mark.parametrize("text", ["False", "false", "0", "no", "off"])
def test_a_text_config_value_of_false_does_not_switch_the_exact_accumulator_on(text):
    for where in ({"model": {"ExactAccumulator": text}}, {"layer": {"ExactAccumulator": text}}):
        n = node(FixedPrecisionType(7, 2), FixedPrecisionType(6, 3), **where)
        default = node(FixedPrecisionType(7, 2), FixedPrecisionType(6, 3))
        assert _accum_type_str(n, 7) == _accum_type_str(default, 7)


def test_a_text_config_value_of_true_switches_it_on():
    n = node(FixedPrecisionType(7, 2), FixedPrecisionType(6, 3), model={"ExactAccumulator": "True"})
    exact = node(
        FixedPrecisionType(7, 2), FixedPrecisionType(6, 3), model={"ExactAccumulator": True}
    )
    assert _accum_type_str(n, 7) == _accum_type_str(exact, 7)


def test_an_old_hls4ml_is_refused_with_a_message(monkeypatch):
    import hls4ml
    import pytest

    from keras_hexagdly import hls4ml_handler

    monkeypatch.setattr(hls4ml, "__version__", "1.2.0")
    with pytest.raises(ImportError, match=r"needs hls4ml >= 1\.3\.0 \(found 1\.2\.0\)"):
        hls4ml_handler._require_hls4ml_version()
    for supported in ("1.3.0", "1.3.2.dev3", "1.4.0", "1.4.1"):
        monkeypatch.setattr(hls4ml, "__version__", supported)
        hls4ml_handler._require_hls4ml_version()
    for later in ("1.5.0", "2.0.1.dev3"):
        monkeypatch.setattr(hls4ml, "__version__", later)
        with pytest.raises(ImportError, match=r"does not support hls4ml 1\.5 and later"):
            hls4ml_handler._require_hls4ml_version()


def test_an_unsigned_bias_gets_a_sign_bit_in_a_signed_accumulator():
    """A bias of 12 typed ap_ufixed<8,4> in an ap_fixed<12,4> accumulator came out as -4."""
    weights, data = FixedPrecisionType(8, 1), FixedPrecisionType(8, 0, signed=False)
    unsigned_bias = node(weights, data, FixedPrecisionType(8, 4, signed=False))
    assert _accum_type_str(unsigned_bias, 1) == "ap_fixed<14, 6>"
    signed_bias = node(weights, data, FixedPrecisionType(8, 4))
    assert _accum_type_str(signed_bias, 1) == "ap_fixed<13, 5>"


def test_the_hex_options_fall_back_from_the_layer_to_the_model_section():
    """With granularity="name" every layer has a LayerName entry: Model-level keys were ignored."""
    from keras_hexagdly.hls4ml_handler import _layer_option

    def configured(layer, model, layer_type=None):
        by_type = {"HHexConvLineBuffer": layer_type}
        sections = {
            "HLSConfig": {"Model": model, "LayerType": by_type, "LayerName": {"hex": layer}}
        }
        config = SimpleNamespace(
            get_config_value=lambda key, default=None: sections.get(key, default)
        )
        return SimpleNamespace(
            model=SimpleNamespace(config=config), name="hex", class_name="HHexConvLineBuffer"
        )

    assert (
        _layer_option(configured({"Trace": False}, {"Dataflow": True}), "Dataflow", False) is True
    )
    by_type = configured({"Trace": False}, {}, {"Dataflow": True})
    assert _layer_option(by_type, "Dataflow", False) is True
    own = configured({"Dataflow": False}, {"Dataflow": True})
    assert _layer_option(own, "Dataflow", False) is False  # the layer's own entry wins
    assert _layer_option(configured({}, {}), "AccumPrecision") is None
