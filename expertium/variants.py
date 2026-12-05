"""Opt-in model variants from Expertium's 5,000-user era (docs/EXPERTIUM_CATCH_UP.md).

The default model stays the vendored iter36 class (`expertium.model.srs_model.SrsRWKV` with
`expertium.architecture.DEFAULT_ANKI_RWKV_CONFIG`); nothing here is imported on the default path.
A variant is selected by ONE key, the R01 track option `"architecture"`:

    "architecture": "w80"                       # the iter-53 champion: d=80, GRU N=3, interleave, ...
    "architecture": "w80-sequential"            # same without the round-robin layer schedule
    "architecture": "w64"                       # s64h, his shipped d=64 trunk (w80 recipe, 4 heads, mults 2)
    "architecture": "iter36"                    # the default model through the variant class (KD-capable)
    "architecture": "fork"                      # the fork's 2.76M RWKV (rwkv.architecture), stream-major (SM72)
    "architecture": "w64-c1-d2p1u1"             # Tiny (w64-c1) with the trailing deck/preset/user layers dropped (SM130:
                                                # the context-stream depth cut of SM15 applied to Tiny)
    "architecture": {"base": "iter36", "zero_features": [22]}   # any preset plus field overrides

Each field below mirrors one upstream environment switch, named in its comment. Upstream sources are pinned
in expertium/upstream.json ("catch_up").
"""
from dataclasses import dataclass, field, fields, replace
import re

from expertium.architecture import AnkiRWKVConfig, DEFAULT_ANKI_RWKV_CONFIG
from expertium.model.rwkv_model import RWKV7Config


@dataclass
class VariantConfig:
    name: str
    base: AnkiRWKVConfig
    gru_head: int = 0                 # RWKV_GRU_HEAD=N: N predicted (w, S, d) power curves replace the 64/128-basis mixture
    no_ahead_residual: bool = False   # RWKV_NO_AHEAD_RESIDUAL=1 (forced on by gru_head)
    zero_features: tuple = ()         # RWKV_ZERO_FEATURES="22": input dims zeroed in training AND evaluation
    interleave: bool = False          # RWKV_INTERLEAVE=1: round-robin layer schedule (front-loaded, iter 41)
    strip_l0_vlora: bool = False      # RWKV_STRIP_L0_VLORA=1: layer 0's dead value-residual LoRA becomes a 1x1 dummy
    strip_cmix: tuple = ()            # RWKV_STRIP_CMIX="<stream>:<layer>,...": channel mixers removed
    # SM72: run the sequential (stream-major) layer order through the canonical gather/scatter path, so
    # scripts/state_carry_train.py can carry state for a sequential model (stream-major == sequential exactly,
    # scripts/check_expertium_catch_up.py). False = today's behaviour.
    stream_major: bool = False
    # Tiny architecture additions (SM77, expertium/model/sm77.py), zero-initialised so a warm start is function
    # preserving; False / () = today's model, bit for bit (no new parameter, module or branch is created).
    # key_extras: every time mixer gets separate removal / insertion key vectors (as in the RWKV-7 paper) and learnable
    # r / k biases (as in Mamba-3), 4 x d_model values per layer.
    key_extras: bool = False
    # init_state: streams whose layers learn the initial WKV state and token-shift offsets of a never-seen entity
    # (zero today), e.g. ("card_id", "note_id"); H x K x K + 2 x d_model values per layer.
    init_state: tuple = ()
    # Trained smaller state (SM137, artifacts/small-model/sm137/design.md): the card and note streams' time mixers keep
    # only the first state_value_lanes value lanes (WKV state rows) and the first state_key_lanes key lanes (columns) of
    # every head (RWKV7TimeMixer.set_state_lanes: k and v lanes outside are zeroed, so the stored state is exactly a
    # V x K block per head). 0 = off = today's model, bit for bit (no parameter, module or branch is added).
    state_value_lanes: int = 0
    state_key_lanes: int = 0
    extra: dict = field(default_factory=dict)

    def stream_names(self):
        return [name for name, _ in self.base.modules]


# ---- width 80: scratchpad/track2_a18/architecture_d80_lora4_cnd.py at a9fcf466, run with RWKV_DROPOUT_SCALE=0.5 ----
_HEAD_DIM, _N_HEADS, _DROPOUT_SCALE = 16, 5, 0.5
_DROPOUT, _DROPOUT_LONG, _DROPOUT_LAYER = 0.02 * _DROPOUT_SCALE, 0.05 * _DROPOUT_SCALE, 0.01 * _DROPOUT_SCALE


def _w80_stream(n_layers, dropout, heads=_N_HEADS):
    return RWKV7Config(d_model=_HEAD_DIM * heads, n_heads=heads, n_layers=n_layers, layer_offset=0,
                       total_layers=n_layers, channel_mixer_factor=1.0, decay_lora=4, a_lora=4, v0_mix_amt_lora=2,
                       gate_lora=4, dropout=dropout, dropout_layer=_DROPOUT_LAYER)


def w80_config(heads=_N_HEADS, mult=4):
    # Each stream keeps the champion's depth, mixer and dropout by NAME. The order is this repository's batch chain:
    # rwkv.prepare_batch.prepare gathers streams in rwkv.architecture's tuple order (card, deck, note, preset, user)
    # for every model, so module i always processes that stream. Upstream iter 41 moved note before deck by
    # changing prepare(); iter 43 measured the order change as free (docs/EXPERTIUM_CATCH_UP.md).
    modules = [("card_id", _w80_stream(2, _DROPOUT, heads)), ("deck_id", _w80_stream(4, _DROPOUT_LONG, heads)),
               ("note_id", _w80_stream(1, _DROPOUT, heads)), ("preset_id", _w80_stream(3, _DROPOUT_LONG, heads)),
               ("user_id", _w80_stream(3, _DROPOUT_LONG, heads))]
    return AnkiRWKVConfig(d_model=_HEAD_DIM * heads, modules=modules, dropout=_DROPOUT, num_curves=128, num_points=128,
                          head_fc_mult=mult, features_fc_mult=mult)


def w64_config():
    # s64h, his shipped d=64 trunk (adopted 2026-09-22/23): the w80 recipe at 4 heads x 16 with the head and
    # input-encoder multipliers halved (4 -> 2). His architecture file (scratchpad/shrink/architecture_s64h.py) is not
    # published; this reconstruction reproduces his parameter counts exactly at his 103-input layout: 332,922 for s64h
    # and, with multipliers 4/4, 372,986 for his `s64` arm (docs/EXPERTIUM_CATCH_UP.md).
    return w80_config(heads=4, mult=2)


# SM77 presets: both additions (the stage-1 arm), and each one alone (for a split after a positive stage 1)
SM77_PRESETS = {"w64-sm77": {"key_extras": True, "init_state": ("card_id", "note_id")},
                "w64-sm77-keys": {"key_extras": True},
                "w64-sm77-init": {"init_state": ("card_id", "note_id")}}


# Smaller model (SM73) stage 2, candidate B (artifacts/small-model/sm73/DESIGN.md): the small model with its card stream cut
# from 2 layers to 1. The removed layer is the card stream's last one (its channel mixer was already stripped), one
# residual branch: the other 12 layer steps keep their round-robin order and their weights, so the SM72s weights minus
# rwkv_modules.0.blocks.1.* load as they are (scripts/sm73s2_check.py: forward == w64 with that layer step skipped).
SM73_PRESETS = {"w64-c1": {"card_layers": 1}}


# Six-layer Tiny (SM130, artifacts/small-model/sm130/design.md): the context-stream pruning (SM15)'s depth cut
# (docs/SMALL_MODEL_PRUNING.md on branch prune: w64-d{D}p{P}u{U}) applied to Tiny (w64-c1). `w64-c{C}-d{D}p{P}u{U}` keeps
# the LEADING C card, D deck, P preset and U user layers (note stays 1): interleave_schedule runs layer r of every stream in
# round r, so the survivors are an exact subsequence of w64's execution order and the cut is "drop whole residual
# branches". Width, heads, mults, LoRAs, GRU head, interleave and zero_features are w64's; strip_cmix keeps only the
# entries of surviving layers. w64-c1-d2p1u1 = 6 layer steps (card 1, deck 2, note 1, preset 1, user 1).
TINY_CUT = re.compile(r"^w64-c([12])-d([1-4])p([1-3])u([1-3])$")
TINY_CUT_PARAMETERS = {"w64-c1-d2p1u1": 185_057, "w64-c2-d2p1u1": 204_782}   # CPU counts (SM15's d2p1u1 = 204,782)


# Trained smaller state (SM137): `<preset>-v{V}k{K}` = <preset> with the card and note WKV state cut to the first V value
# lanes (rows) and the first K key lanes (columns) of every head, e.g. w64-c1-d2p1u1-v8k16.
STATE_LANES = re.compile(r"^(.+)-v([0-9]+)k([0-9]+)$")
STATE_LANE_STREAMS = ("card_id", "note_id")


# Wider card and note adapters (SM202, Logic's r16cn, artifacts/small-model/sm202/design.md): `<preset>-r{R}cn` = <preset>
# with the a / d / g adapter rank (a_lora, decay_lora, gate_lora) of the card and note streams set to R (stock 4), e.g.
# w64-c1-d2p1u1-r16cn. Standard modules and keys at the larger rank (the merged layout of expertium/model/sm202_lora.py);
# names without the suffix never reach this branch, so every other preset is unchanged.
LORA_CN = re.compile(r"^(.+)-r([0-9]+)cn$")
LORA_CN_STREAMS = ("card_id", "note_id")


def tiny_cut(name, cards, decks, presets, users):
    parent = preset("w64")
    depths = {"card_id": cards, "deck_id": decks, "note_id": 1, "preset_id": presets, "user_id": users}
    modules = [(stream, replace(config, n_layers=depths[stream], total_layers=depths[stream]))
               for stream, config in parent.base.modules]
    strip = tuple(e for e in parent.strip_cmix if int(e.partition(":")[2]) < depths[e.partition(":")[0]])
    return replace(parent, name=name, base=replace(parent.base, modules=modules), strip_cmix=strip)


# rwkv.prepare_batch.prepare builds gathers in this order (rwkv.architecture.DEFAULT_ANKI_RWKV_CONFIG's tuples).
BATCH_STREAMS = ["card_id", "deck_id", "note_id", "preset_id", "user_id"]
# iter 53 runner (scratchpad/iter53_muonlora/run_iter53.cmd): RWKV_STRIP_CMIX value, verbatim.
W80_STRIP_CMIX = ("user_id:0", "user_id:1", "user_id:2", "preset_id:0", "preset_id:1", "preset_id:2",
                  "deck_id:1", "deck_id:2", "card_id:1")
# 558,212 upstream minus pava_theta's 3 floats (PAVA is not ported; see docs/EXPERTIUM_CATCH_UP.md).
W80_PARAMETERS = 558_209
W64_PARAMETERS = 331_511  # 332,922 upstream at 103 inputs, minus 11 x 128 input weights and PAVA's 3
ITER36_PARAMETERS = 192_800


def fork_config():
    # SM72: the fork's 2,762,884-parameter RWKV (rwkv.architecture.DEFAULT_ANKI_RWKV_CONFIG, the shipped
    # RWKV_trained_on_5000_10000.pth) in this package's config types; heads 128/128 and multipliers 4 = that class.
    from dataclasses import asdict
    from rwkv import architecture as fork
    keep = {f.name for f in fields(RWKV7Config)}
    modules = [(name, RWKV7Config(**{k: v for k, v in asdict(c).items() if k in keep}))
               for name, c in fork.DEFAULT_ANKI_RWKV_CONFIG.modules]
    return AnkiRWKVConfig(d_model=fork.DEFAULT_ANKI_RWKV_CONFIG.d_model, modules=modules,
                          dropout=fork.DEFAULT_ANKI_RWKV_CONFIG.dropout, num_curves=128, num_points=128,
                          head_fc_mult=4, features_fc_mult=4)


def preset(name):
    if name == "iter36":
        return VariantConfig(name="iter36", base=DEFAULT_ANKI_RWKV_CONFIG)
    if name == "fork":
        return VariantConfig(name="fork", base=fork_config(), stream_major=True)
    if name in ("w80", "w80-sequential"):
        return VariantConfig(name=name, base=w80_config(), gru_head=3, no_ahead_residual=True, zero_features=(22,),
                             interleave=name == "w80", strip_l0_vlora=True, strip_cmix=W80_STRIP_CMIX)
    if name in ("w64", "w64-sequential"):
        return VariantConfig(name=name, base=w64_config(), gru_head=3, no_ahead_residual=True, zero_features=(22,),
                             interleave=name == "w64", strip_l0_vlora=True, strip_cmix=W80_STRIP_CMIX)
    cut = TINY_CUT.match(name) if isinstance(name, str) else None
    if cut:   # SM130: Tiny with the context streams cut
        return tiny_cut(name, *(int(g) for g in cut.groups()))
    if name in SM73_PRESETS:
        # SM73: w64 with fewer card layers; "card_id:1" leaves the channel-mixer strip list with the layer it named
        w64 = preset("w64")
        depth = SM73_PRESETS[name]["card_layers"]
        modules = [(stream, replace(c, n_layers=depth, total_layers=depth) if stream == "card_id" else c)
                   for stream, c in w64.base.modules]
        strip = tuple(e for e in w64.strip_cmix if not (e.startswith("card_id:") and int(e.partition(":")[2]) >= depth))
        return replace(w64, name=name, base=replace(w64.base, modules=modules), strip_cmix=strip)
    lora_cn = LORA_CN.match(name) if isinstance(name, str) else None
    if lora_cn:   # SM202: <preset>-r{R}cn, card and note a / d / g adapters at rank R
        parent, rank = preset(lora_cn.group(1)), int(lora_cn.group(2))
        modules = [(stream, replace(c, a_lora=rank, decay_lora=rank, gate_lora=rank) if stream in LORA_CN_STREAMS else c)
                   for stream, c in parent.base.modules]
        return replace(parent, name=name, base=replace(parent.base, modules=modules))
    lanes = STATE_LANES.match(name) if isinstance(name, str) else None
    if lanes:   # SM137: <preset>-v{V}k{K}, the card and note state cut to V value x K key lanes per head
        return replace(preset(lanes.group(1)), name=name, state_value_lanes=int(lanes.group(2)),
                       state_key_lanes=int(lanes.group(3)))
    if name in SM77_PRESETS:
        # SM77: the small model (w64) plus the tiny additions; a preset name, so the scorer's TAG=KIND:ARCH:PATH takes it
        return replace(preset("w64"), name=name, **SM77_PRESETS[name])
    raise ValueError(f"Unknown Expertium architecture preset {name!r}; expected iter36, w64, w64-sequential, w80, "
                     f"w80-sequential, w64-c{1,2}-d{1-4}p{1-3}u{1-3} or one of {sorted(SM77_PRESETS) + sorted(SM73_PRESETS)}")


def variant(spec):
    """Resolve the `"architecture"` option: a preset name or {"base": <preset>, <field>: <value>, ...}."""
    if isinstance(spec, VariantConfig):
        return spec
    if isinstance(spec, str):
        config = preset(spec)
    elif isinstance(spec, dict):
        overrides = dict(spec)
        config = preset(overrides.pop("base", "iter36"))
        allowed = {f.name for f in fields(VariantConfig)} - {"name", "base", "extra"}
        unknown = set(overrides) - allowed
        if unknown:
            raise ValueError(f"Unknown architecture fields {sorted(unknown)}; allowed: {sorted(allowed)}")
        for key in ("zero_features", "strip_cmix", "init_state"):
            if key in overrides:
                overrides[key] = tuple(overrides[key])
        config = replace(config, name=config.name + "+" + ",".join(f"{k}={v}" for k, v in sorted(overrides.items())),
                         **overrides)
    else:
        raise TypeError("architecture must be a preset name or a dict")
    if config.gru_head:
        config = replace(config, no_ahead_residual=True)
    names = config.stream_names()
    if names != BATCH_STREAMS:
        raise ValueError(f"Streams must follow the batch chain order {BATCH_STREAMS}, got {names}")
    for entry in config.strip_cmix:
        stream, _, layer = entry.partition(":")
        depth = dict(config.base.modules)[stream].n_layers if stream in names else -1
        if not layer.isdigit() or not 0 <= int(layer) < depth:
            raise ValueError(f"strip_cmix entry {entry!r} names no layer of {names}")
    for stream in config.init_state:
        if stream not in names:
            raise ValueError(f"init_state stream {stream!r} is not one of {names}")
    for index in config.zero_features:
        if not 0 <= int(index) < 92:
            raise ValueError(f"zero_features index {index} outside the 92 input dims")
    return config


def is_default(spec):
    return spec is None


def build(spec, rnn=False):
    """Construct the parallel (or recurrent) model for an architecture spec."""
    config = variant(spec)
    if rnn:
        from expertium.model.variant_rnn import VariantSrsRWKVRnn
        return VariantSrsRWKVRnn(config)
    from expertium.model.variant_model import VariantSrsRWKV
    return VariantSrsRWKV(config)
