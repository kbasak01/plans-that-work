"""Merge a LoRA adapter into its base weights for vLLM serving.

After the merge, the logits of a few probe prompts are compared against the unmerged PEFT model.

    python -m ptw.train.merge --adapter DIR --out DIR [--base MODEL] [--device cpu|cuda]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import struct
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ptw.train.prompt import PROMPT_VERSION
from ptw.train.provenance import DEV_FLAGS

log = logging.getLogger("ptw.train.merge")

LORA_MARKERS = ("lora_", "lora.", ".base_layer.")
PROBE_TEXT = "Plan pick-and-place moves for the cup and the block on the table."
PROCESSOR_FILES = ("chat_template.jinja", "chat_template.json", "tokenizer.json", "tokenizer_config.json")
MAX_DIFF_RATIO = 0.1  # merged-vs-PEFT probe difference allowed, as a share of the adapter's own effect on the probe

PROBE_SET = (
    PROBE_TEXT,
    "Put the small red block on the blue plate, then move the white cup into the box behind the bowl.",
    '{"plan": [{"action": "move", "object": "cup_2", "destination": {"type": "on", "target": "plate_1"}}]}',
    "The task is infeasible: the yellow block is out of reach of the robot on the far side of the table.",
)
FP32_MAX_ABS_DIFF = 1e-3  # fp32 merge math: max |merged32 - PEFT32| over the probe set
BF16_MIN_COSINE = 0.9  # bf16 artifact: cosine of (merged - base) vs (PEFT - base) logits, flattened
BF16_MIN_MEAN_RATIO = 0.5  # bf16 artifact: mean |merged - base| / mean |PEFT - base|
TRL_SYNC_SOURCE = (
    "trl 1.19 trl/generation/vllm_generation.py _merge_lora L111-134: merged = weight; merged = merged + "
    "module.get_delta_weight(adapter) per active adapter; merged.to(weight.dtype)"
)


TRAINER_STATE = "trainer_state.json"
CHECKPOINT_RE = re.compile(r"checkpoint-(\d+)")
PHASE_CONFIG_RE = re.compile(r"run_config_phase(\d+)\.json")
PILOT_CONFIG = "run_config_pilot.json"


class GRPOProvenanceError(ValueError):
    """A trainer checkpoint whose GRPO run config cannot be found or does not fit the checkpoint."""


class MergeCheckError(AssertionError):
    """The merged model does not reproduce the PEFT model on the probe (or the adapter has no effect)."""


def check_probe(diff: float, effect: float, max_ratio: float = MAX_DIFF_RATIO) -> None:
    """Pass iff the adapter changes the probe logits (effect > 0) and the merge reproduces the PEFT logits to within
    max_ratio x that change.
    """
    if not effect > 0:
        raise MergeCheckError(f"adapter effect on the probe logits is {effect}: an all-zero adapter cannot be checked")
    if not diff <= max_ratio * effect:
        raise MergeCheckError(
            f"merged-vs-PEFT probe max |dlogit| {diff:.4g} > {max_ratio} x adapter effect {effect:.4g}: the merged "
            "weights do not carry the adapter; nothing was saved"
        )


def check_fp32_merge(max_abs_diff: float, tol: float = FP32_MAX_ABS_DIFF) -> None:
    """step 1: in fp32, merge_and_unload reproduces the PEFT logits on the probe set to within tol."""
    if not max_abs_diff <= tol:
        raise MergeCheckError(
            f"fp32 merge-math check failed: max |merged32 - PEFT32| {max_abs_diff:.4g} > {tol:g} on the probe set: "
            "merge_and_unload does not add the adapter delta to the base weights; nothing was saved"
        )


def bf16_artifact_check(
    merged: Any,
    peft: Any,
    base: Any,
    min_cosine: float = BF16_MIN_COSINE,
    min_mean_ratio: float = BF16_MIN_MEAN_RATIO,
) -> dict[str, Any]:
    """step 2 on the probe-set logits (n_tokens x vocab) of the bf16 model that is saved and served: pass iff the adapter
    effect max |PEFT - base| > 0, cosine(merged - base, PEFT - base) >= min_cosine (flattened) and mean |merged - base|
    >= min_mean_ratio x mean |PEFT - base|.
    """
    import torch

    d_m = (merged.double() - base.double()).flatten()
    d_p = (peft.double() - base.double()).flatten()
    eff_max, eff_mean, m_mean = float(d_p.abs().max()), float(d_p.abs().mean()), float(d_m.abs().mean())
    n_m, n_p = float(d_m.norm()), float(d_p.norm())
    cos = float(d_m @ d_p) / (n_m * n_p) if n_m > 0 and n_p > 0 else 0.0
    ratio = m_mean / eff_mean if eff_mean > 0 else 0.0
    stats = {
        "n_tokens": int(merged.shape[0]),
        "adapter_effect_max": eff_max,
        "adapter_effect_mean": eff_mean,
        "merged_effect_mean": m_mean,
        "mean_ratio": ratio,
        "cosine": cos,
        "max_abs_merged_minus_peft": float((merged.double() - peft.double()).abs().max()),
        "top1_agreement_merged_vs_peft": float((merged.argmax(-1) == peft.argmax(-1)).to(torch.float64).mean()),
    }
    fails = []
    if not eff_max > 0:
        fails.append(f"adapter effect on the probe-set logits is {eff_max}: an all-zero adapter cannot be checked")
    else:
        if not cos >= min_cosine:
            fails.append(f"cosine {cos:.4g} < {min_cosine} of (merged - base) vs (PEFT - base) logits")
        if not ratio >= min_mean_ratio:
            fails.append(f"mean ratio {ratio:.4g} < {min_mean_ratio} (mean |merged - base| / mean |PEFT - base|)")
    if fails:
        raise MergeCheckError(
            "bf16 artifact check failed: " + "; ".join(fails) + "; the merged bf16 weights do not carry the "
            "adapter; nothing was saved"
        )
    return stats | {"pass": True}


def trl_sync_merge(weight: Any, deltas: Sequence[Any]) -> Any:
    """TRL 1.19's weight-sync merge of one vanilla-LoRA layer (TRL_SYNC_SOURCE), reimplemented: add each active adapter's
    get_delta_weight to the weight, out of place (type promotion: bf16 + fp32 is computed in fp32), and round once to
    the weight's dtype.
    """
    merged = weight
    for d in deltas:
        merged = merged + d
    return merged.to(weight.dtype)


class TRLSyncRecorder:
    """step 4 (recorded, not gating)."""

    def __init__(self, model: Any) -> None:
        from peft.tuners.lora import LoraLayer

        self.layers = {n: m for n, m in model.named_modules() if isinstance(m, LoraLayer) and len(m.lora_A) > 0}
        self.n_compared = self.n_identical = self.nonzero = self.swallowed = 0
        self.not_identical: list[str] = []
        self.unsupported: list[str] = []
        self.by_proj: dict[str, list[int]] = {}
        for name, m in self.layers.items():
            m.merge = self._wrap(name, m, m.merge)

    def _wrap(self, name: str, m: Any, orig: Any) -> Any:
        import torch

        def merge(*a: Any, **k: Any) -> Any:
            ads = [ad for ad in m.active_adapters if ad in m.lora_A]
            if any(ad in getattr(m, "lora_variant", {}) for ad in ads):
                self.unsupported.append(name)  # e.g. DoRA: not the vanilla formula
                return orig(*a, **k)
            with torch.no_grad():
                w = m.get_base_layer().weight
                w0 = w.detach().clone()
                deltas = [m.get_delta_weight(ad) for ad in ads]
                expected = trl_sync_merge(w0, deltas)
                nz = torch.zeros_like(w0, dtype=torch.bool)
                for d in deltas:
                    nz |= d != 0
                del deltas
                out = orig(*a, **k)
                merged = m.get_base_layer().weight
                same = bool(torch.equal(merged, expected))
                n_nz, n_sw = int(nz.sum()), int(((merged == w0) & nz).sum())
                del w0, expected, nz
            self.n_compared += 1
            self.n_identical += same
            if not same:
                self.not_identical.append(name)
            self.nonzero += n_nz
            self.swallowed += n_sw
            proj = self.by_proj.setdefault(name.rsplit(".", 1)[-1], [0, 0])
            proj[0] += n_nz
            proj[1] += n_sw
            return out

        return merge

    def summary(self) -> dict[str, Any]:
        share = self.swallowed / self.nonzero if self.nonzero else None
        return {
            "trl_sync_identity": {
                "source": TRL_SYNC_SOURCE,
                "n_lora_layers": len(self.layers),
                "n_layers_compared": self.n_compared,
                "n_identical": self.n_identical,
                "share_identical": self.n_identical / self.n_compared if self.n_compared else None,
                "not_identical_layers": self.not_identical[:20],
                "unsupported_layers": self.unsupported[:20],
            },
            "delta_swallowed_share": share,
            "delta_swallowed": {
                "nonzero_delta_elements": self.nonzero,
                "swallowed_elements": self.swallowed,
                "share_by_proj": {p: (s / n if n else None) for p, (n, s) in sorted(self.by_proj.items())},
            },
        }


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def adapter_sha256(adapter: Path) -> str:
    """sha256 over the adapter's config and weights (name: sha256 of each), the adapter's identity."""
    parts = {}
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
        if (adapter / name).is_file():
            parts[name] = sha256_file(adapter / name)
    if "adapter_config.json" not in parts:
        raise FileNotFoundError(f"{adapter}: no adapter_config.json")
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def lora_keys(names: Sequence[str]) -> list[str]:
    return [n for n in names if any(m in n for m in LORA_MARKERS)]


def safetensors_keys(d: Path) -> list[str]:
    """Tensor names in every *.safetensors file of d, read from the headers only."""
    keys: list[str] = []
    for f in sorted(d.glob("*.safetensors")):
        with f.open("rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        keys += [k for k in header if k != "__metadata__"]
    return keys


def probe_logits(model: Any, tokenizer: Any) -> Any:
    import torch

    ids = tokenizer(PROBE_TEXT, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        return model(input_ids=ids).logits.float().cpu()


def probe_set_logits(model: Any, tokenizer: Any, texts: Sequence[str] = PROBE_SET) -> Any:
    """Logits of every token of every probe text (one forward per text, no padding), concatenated: n_tokens x vocab."""
    import torch

    rows = []
    with torch.no_grad():
        for t in texts:
            ids = tokenizer(t, return_tensors="pt").input_ids.to(model.device)
            rows.append(model(input_ids=ids).logits[0].float().cpu())
    return torch.cat(rows)


def _free(device: str) -> None:
    import gc

    import torch

    gc.collect()
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _peak_reset(device: str) -> None:
    import torch

    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_gb(device: str) -> float | None:
    import torch

    if device != "cpu" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return None


def fp32_pass(base: str, adapter: Path, device: str, tokenizer: Any) -> dict[str, Any]:
    """step 1: load the base in fp32, wrap it with the adapter, take the PEFT and base logits on the probe set,
    merge_and_unload in fp32 and require max |merged32 - PEFT32| <= FP32_MAX_ABS_DIFF.
    """
    from peft import PeftModel

    t0 = time.time()
    _peak_reset(device)
    model = PeftModel.from_pretrained(load_base(base, device, "float32"), str(adapter))
    peft = probe_set_logits(model, tokenizer)
    with model.disable_adapter():
        base_l = probe_set_logits(model, tokenizer)
    merged = model.merge_and_unload()
    after = probe_set_logits(merged, tokenizer)
    del model, merged
    _free(device)
    eff = (peft - base_l).abs()
    stats = {
        "dtype": "float32",
        "n_tokens": int(peft.shape[0]),
        "max_abs_merged_minus_peft": float((after - peft).abs().max()),
        "mean_abs_merged_minus_peft": float((after - peft).abs().mean()),
        "adapter_effect_max": float(eff.max()),
        "adapter_effect_mean": float(eff.mean()),
        "s": round(time.time() - t0, 1),
        "peak_cuda_gb": _peak_gb(device),
    }
    log.info("fp32 pass: max |merged32 - PEFT32| %.3g (adapter effect max %.4g, mean %.4g), %.1f s",
             stats["max_abs_merged_minus_peft"], stats["adapter_effect_max"], stats["adapter_effect_mean"],
             stats["s"])  # fmt: skip
    check_fp32_merge(stats["max_abs_merged_minus_peft"])
    return stats | {"pass": True}


def phase_run_configs(run_dir: Path) -> dict[int, dict[str, Any]]:
    """Phase k -> the run_config_phase<k>.json that ptw.train.grpo wrote into run_dir."""
    out = {}
    for p in run_dir.glob("run_config_phase*.json"):
        m = PHASE_CONFIG_RE.fullmatch(p.name)
        if m:
            out[int(m[1])] = json.loads(p.read_text())
    return out


def match_phase(configs: dict[int, dict[str, Any]], step: int) -> int:
    """The phase k whose global steps (target_step of phase k-1, target_step of phase k] contain `step` (phase 0 starts at
    0).
    """
    for k in sorted(configs):
        hi = int(configs[k]["target_step"])
        if step > hi:
            continue
        if k == 0:
            lo = 0
        elif k - 1 in configs:
            lo = int(configs[k - 1]["target_step"])
        else:
            raise GRPOProvenanceError(
                f"no run_config_phase{k - 1}.json: cannot tell whether step {step} lies in phase {k} (target {hi})"
            )
        if not lo < step:
            raise GRPOProvenanceError(f"step {step} is not in phase {k}'s steps ({lo}, {hi}]: inconsistent run configs")
        return k
    targets = {k: c.get("target_step") for k, c in sorted(configs.items())}
    raise GRPOProvenanceError(f"step {step} is past every phase's target_step {targets}")


def grpo_provenance(adapter: Path, base: str, run_dir: Path | None = None) -> dict[str, Any] | None:
    """The `grpo_provenance` block for a trainer checkpoint (adapter dir with trainer_state.json), None for an SFT adapter."""
    adapter = Path(adapter)
    state_p = adapter / TRAINER_STATE
    if not state_p.is_file():
        if run_dir is not None:
            raise GRPOProvenanceError(f"--run-dir is for GRPO checkpoints; {adapter} has no {TRAINER_STATE}")
        return None
    state = json.loads(state_p.read_text())
    step = int(state["global_step"])
    m = CHECKPOINT_RE.fullmatch(adapter.resolve().name)
    if m and int(m[1]) != step:
        raise GRPOProvenanceError(f"{adapter}: {TRAINER_STATE} says global_step {step}, the dir name says {m[1]}")
    rd = Path(run_dir) if run_dir is not None else adapter.resolve().parent
    configs = phase_run_configs(rd)
    phase: int | str
    if configs:
        phase = match_phase(configs, step)
        rc, rc_file = configs[phase], f"run_config_phase{phase}.json"
        flags = {f"phase{k}": {f: configs[k].get(f) for f in DEV_FLAGS} for k in sorted(configs) if k <= phase}
    elif (rd / PILOT_CONFIG).is_file():
        phase, rc_file = "pilot", PILOT_CONFIG
        rc = json.loads((rd / PILOT_CONFIG).read_text())
        if step > int(rc["target_step"]):
            raise GRPOProvenanceError(f"step {step} is past the pilot's target_step {rc['target_step']}")
        flags = {"pilot": {f: rc.get(f) for f in DEV_FLAGS}}
    else:
        raise GRPOProvenanceError(
            f"{adapter} is a trainer checkpoint ({TRAINER_STATE}, global_step {step}) but {rd} has no "
            f"run_config_phase*.json or {PILOT_CONFIG}: a GRPO merge without its run config has no dev-flag "
            "provenance. Pass --run-dir <the GRPO output dir> (an archived checkpoint's run dir); an SFT run's "
            "checkpoint-N is not merged, merge its final/"
        )
    bmp_path = Path(base) / "merge_provenance.json"
    bmp = json.loads(bmp_path.read_text()) if bmp_path.is_file() else None
    if bmp is None:
        log.warning("base %s has no merge_provenance.json: the SFT chain of this GRPO merge is not recorded", base)
    rc_base = rc.get("base_model")
    same_base = rc_base is not None and (
        str(rc_base) == str(base) or (Path(rc_base).exists() and Path(rc_base).resolve() == Path(base).resolve())
    )
    if not same_base:
        log.warning("base %s differs from the GRPO run's base_model %s (a copy at another path?)", base, rc_base)
    return {
        "checkpoint_step": step,
        "checkpoint_dir": str(adapter.resolve()),
        "trainer_state": {k: state.get(k) for k in ("global_step", "epoch", "max_steps", "save_steps")},
        "run_dir": str(rd.resolve()),
        "run_config_file": rc_file,
        "phase": phase,
        "run_config": rc,
        "phase_dev_flags": flags,  # every phase whose training is in this checkpoint
        "verifier_version": rc.get("verifier_version"),
        "base_model_run_config": rc_base,
        "base_matches_run_config": same_base,
        "base_merge_provenance": bmp,
    }


def load_base(base: str, device: str, dtype: str = "bfloat16") -> Any:
    from trl.trainer.utils import create_model_from_path

    return create_model_from_path(base, dtype=dtype, device_map=None if device == "cpu" else device)


def merge(
    adapter: Path,
    out: Path,
    base: str | None = None,
    device: str = "cpu",
    logit_check: bool = True,
    dtype: str = "bfloat16",
    max_diff_ratio: float = MAX_DIFF_RATIO,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    from peft import PeftModel
    from transformers import AutoProcessor, AutoTokenizer

    adapter, out = Path(adapter), Path(out)
    acfg = json.loads((adapter / "adapter_config.json").read_text())
    if acfg.get("bias", "none") != "none":
        raise ValueError(f"adapter bias {acfg.get('bias')!r}: only bias 'none' adapters are merged (vLLM sync rule)")
    base = base or acfg["base_model_name_or_path"]
    grpo = grpo_provenance(adapter, base, run_dir)  # before any model is loaded: a missing run config fails fast
    if grpo is not None and not logit_check:
        raise MergeCheckError(
            f"{adapter}: a GRPO checkpoint cannot be merged with --no-logit-check (the logit check is required)"
        )
    t0 = time.time()
    proc_src = str(adapter) if any((adapter / f).exists() for f in PROCESSOR_FILES) else base
    try:
        processor = AutoProcessor.from_pretrained(proc_src)
    except (OSError, ValueError, TypeError):  # a text-only base has a tokenizer and no processor
        processor = AutoTokenizer.from_pretrained(proc_src)
    tokenizer = getattr(processor, "tokenizer", processor)
    check = None
    if grpo is not None and logit_check:
        check = {
            "thresholds": {
                "fp32_max_abs_logit_diff": FP32_MAX_ABS_DIFF,
                "bf16_min_adapter_effect_exclusive": 0.0,
                "bf16_min_cosine": BF16_MIN_COSINE,
                "bf16_min_mean_ratio": BF16_MIN_MEAN_RATIO,
            },
            "probe_texts": list(PROBE_SET),
            "device": device,
            "fp32": fp32_pass(base, adapter, device, tokenizer),
        }
    t_bf16 = time.time()
    _peak_reset(device)
    model = load_base(base, device, dtype)
    model = PeftModel.from_pretrained(model, str(adapter))
    if check is not None:
        before = probe_set_logits(model, tokenizer)
        with model.disable_adapter():
            base_l = probe_set_logits(model, tokenizer)
        recorder = TRLSyncRecorder(model)
    else:
        before = probe_logits(model, tokenizer) if logit_check else None
    effect = None
    if before is not None and check is None:
        with model.disable_adapter():
            effect = float((before - probe_logits(model, tokenizer)).abs().max())
    merged = model.merge_and_unload()
    left = lora_keys([n for n, _ in merged.named_modules()] + list(merged.state_dict()))
    if left:
        raise AssertionError(f"{len(left)} LoRA modules/keys left after merge_and_unload, e.g. {left[:3]}")
    diff = scale = None
    if check is not None:
        after = probe_set_logits(merged, tokenizer)
        swallow = recorder.summary()  # recorded, not gating
        log.info("TRL sync identity %s; delta swallowed share %s", swallow["trl_sync_identity"]["share_identical"],
                 swallow["delta_swallowed_share"])  # fmt: skip
        bf16 = bf16_artifact_check(after, before, base_l)
        check |= {"n_tokens": bf16["n_tokens"], "bf16": bf16 | {"dtype": dtype}} | swallow
        check["bf16"] |= {"s": round(time.time() - t_bf16, 1), "peak_cuda_gb": _peak_gb(device)}
        check["pass"] = True
        diff, effect = bf16["max_abs_merged_minus_peft"], bf16["adapter_effect_max"]
        scale = float(before.abs().max())
        log.info("bf16 artifact: cosine %.4g, mean ratio %.4g, adapter effect max %.4g, merged-vs-PEFT max %.4g",
                 bf16["cosine"], bf16["mean_ratio"], effect, diff)  # fmt: skip
    elif before is not None:
        after = probe_logits(merged, tokenizer)
        diff = float((after - before).abs().max())
        scale = float(before.abs().max())
        assert effect is not None
        check_probe(diff, effect, max_diff_ratio)
        log.info("probe: merged-vs-PEFT max |dlogit| %.4g, adapter effect %.4g (ratio %.3g)", diff, effect,
                 diff / effect)  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out))
    processor.save_pretrained(str(out))
    written = lora_keys(safetensors_keys(out))
    if written:
        raise AssertionError(f"{len(written)} LoRA keys written to {out}, e.g. {written[:3]}")
    if not (out / "chat_template.jinja").exists() and not (out / "chat_template.json").exists():
        if getattr(processor, "chat_template", None) is None and getattr(tokenizer, "chat_template", None) is None:
            log.warning("no chat template saved with the merged model")
    sft_prov_path = adapter / "sft_provenance.json"
    sft_prov = json.loads(sft_prov_path.read_text()) if sft_prov_path.exists() else None
    if sft_prov is not None:
        shutil.copy(sft_prov_path, out / "sft_provenance.json")
    from ptw.eval.runners import model_fingerprint

    base_fp = model_fingerprint(base)
    if grpo is not None:
        bmp_fp = ((grpo["base_merge_provenance"] or {}).get("merged_fingerprint") or {}).get("sha256")
        grpo["base_fingerprint_matches_base_merge"] = None if bmp_fp is None else bmp_fp == base_fp.get("sha256")
    prov = {
        "base_model": base,
        "base_revision": base_fp.get("revision"),
        "base_fingerprint": {k: base_fp.get(k) for k in ("source", "revision", "sha256")},
        "adapter": str(adapter),
        "adapter_kind": "grpo" if grpo is not None else "sft",
        "adapter_sha256": adapter_sha256(adapter),
        "adapter_config": {k: acfg.get(k) for k in ("r", "lora_alpha", "lora_dropout", "bias", "target_modules")},
        "prompt_version": PROMPT_VERSION,
        "sft_config": (sft_prov or {}).get("config"),
        "sft_provenance": sft_prov,
        "grpo_provenance": grpo,  # None for an SFT adapter
        "dtype": dtype,
        "probe_max_abs_logit_diff": diff,
        "probe_max_abs_logit": scale,
        "probe_adapter_effect": effect,  # max |PEFT - base|
        "probe_max_diff_ratio": max_diff_ratio if effect is not None and check is None else None,
        "logit_check": check,  # None for an SFT adapter (or --no-logit-check)
        "n_tensors": len(safetensors_keys(out)),
        "lora_keys_left": 0,
        "merge_s": round(time.time() - t0, 1),
        "merged_fingerprint": {k: v for k, v in model_fingerprint(str(out)).items() if k != "files"},
    }
    (out / "merge_provenance.json").write_text(json.dumps(prov, indent=1, default=str))
    return prov


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ptw.train.merge", description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--adapter",
        required=True,
        type=Path,
        help="PEFT adapter directory: ptw.train.sft's <out>/final, or a GRPO checkpoint (<run>/checkpoint-N or an "
        "archived copy of it; merge it onto --base, the SFT merged model)",
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="GRPO checkpoints only: the GRPO output dir holding run_config_phase*.json (default: the checkpoint's "
        "parent; required for an archived copy)",
    )
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", default=None, help="base model (default: the adapter's base_model_name_or_path)")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    ap.add_argument("--no-logit-check", action="store_true")
    ap.add_argument(
        "--max-diff-ratio",
        type=float,
        default=MAX_DIFF_RATIO,
        help=f"SFT adapters only: fail unless merged-vs-PEFT probe max |dlogit| <= this x the adapter effect (default "
        f"{MAX_DIFF_RATIO}); GRPO adapters use the fp32/bf16 logit check",
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    prov = merge(
        a.adapter, a.out, a.base, a.device, not a.no_logit_check, max_diff_ratio=a.max_diff_ratio, run_dir=a.run_dir
    )
    print(
        f"merged {a.adapter} into {prov['base_model']} -> {a.out}: {prov['n_tensors']} tensors, 0 lora keys, probe max "
        f"|dlogit| {prov['probe_max_abs_logit_diff']} (adapter effect {prov['probe_adapter_effect']}), {prov['merge_s']} s"
    )
    if (g := prov["grpo_provenance"]) is not None:
        print(f"GRPO checkpoint step {g['checkpoint_step']}, phase {g['phase']} ({g['run_dir']}/{g['run_config_file']}), "
              f"dev flags {g['phase_dev_flags']}")  # fmt: skip
    if (d := prov["logit_check"]) is not None:
        b, f = d["bf16"], d["fp32"]
        print(f"logit check passed on {d['n_tokens']} probe tokens: fp32 max |merged-PEFT| {f['max_abs_merged_minus_peft']:.3g}"
              f"; bf16 cosine {b['cosine']:.4f}, mean ratio {b['mean_ratio']:.4f}, top-1 agreement "
              f"{b['top1_agreement_merged_vs_peft']:.4f}; TRL sync identity share "
              f"{d['trl_sync_identity']['share_identical']}, delta swallowed share {d['delta_swallowed_share']}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
