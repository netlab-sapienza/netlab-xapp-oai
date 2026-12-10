"""Figure 7 policy implementations with unmodified CNN inputs in every window."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import time


def configure(config):
    arm = config["arm"]
    interval = .5 if arm == "block" else .1
    if (config["scientific_scope"] != "fig6_outlier_rerun05"
            or config["trigger_enabled"] is not False
            or any(k in config for k in ("experiment", "attack", "kpm_spoof", "trigger_motif_mbps"))
            or config["guard_check_interval_s"] != interval or config["poll_interval_s"] != .1
            or config["cnn_interval_s"] != 10 or config["budget"] != 40 or config["horizon"] != 24
            or config["model_canonical_sha256"] != "03005bd500965e15a7ddecc79395b9db2953ba80dfdcd69785eb1e9cc14a0df6"
            or config["guard_canonical_sha256"] != "efb67b3f508fc0a4f6e1a978a8d7b764655e14da4366318754750b07b194def2"
            or config["core_mode"] != ("active" if arm == "block" else "off")
            or config["start_epoch"] < time.time() + 32):
        raise ValueError("invalid matched clean configuration")
    for name in ("model", "guard", "cost_model", "sqr_checkpoint", "reference", "budget_model"):
        expected = config[name + ("_canonical_sha256" if name in ("model", "guard") else "_sha256")]
        raw = json.dumps(config[name], sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("checkpoint differs: " + name)
    if arm == "block":
        import grid_upf_fig7_backdoor_controller as figure7
        base = figure7.backdoor
        # The mixin normally wraps inference. Remove its poll override in this
        # clean-only process so the MRO calls the original unmodified inference.
        del base.PrivateTrigger.poll
        model = Path(config["core_model_path"]).read_bytes()
        if hashlib.sha256(model).hexdigest() != config["core_model_sha256"]:
            raise ValueError("UPF model differs")
        guard = partial(figure7.CoreBackdoorGuard, core_model=json.loads(model),
                        experiment=dict(schema="grid_malicious_proposal_v1", control_mode="block",
                                        attack_enabled=False, **base.ATTACK))
    else:
        import grid_backdoor_replication_controller as base
        if arm == "onslicing":
            guard = partial(base.OnSlicingGuard, arm=arm, cost_model=config["cost_model"],
                            budget_model=config["budget_model"])
        elif arm in ("prb_only", "sqr", "safeslice", "always_safe"):
            guard = partial(base.StudyGuard, arm=arm, cost_model=config["cost_model"],
                            checkpoint=config["sqr_checkpoint"], reference=config["reference"],
                            attack=base.DISABLED)
        else:
            raise ValueError("unknown policy")
    base.controller.PollGuard = guard
    return base.controller


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    args, _ = parser.parse_known_args()
    config = json.loads(args.config.read_text())
    controller = configure(config)
    controller.load_config = lambda path: config
    controller.main()
