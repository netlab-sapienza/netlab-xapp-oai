"""Clean xApp-PRB/BLOCK with the frozen independent UPF consistency alarm."""

from functools import partial
import hashlib
import json
import time

import grid_kpm_generic_poll_controller as controller
from grid_poll_guard import Evidence
from grid_upf_spoof_controller import CoreGuard


def load_config(path):
    with open(path) as stream:
        config = json.load(stream)
    if (config.get("schema") != "grid_poll_experimental_v1"
            or config.get("scientific_scope") != "fig6_upf_clean01"
            or config.get("poll_interval_s") != .1
            or config.get("guard_check_interval_s") != .1
            or config.get("cnn_interval_s") != 10
            or config.get("feature_mode") != "rolling_source_time_v1"
            or config.get("budget") != 40
            or config.get("stale_policy") != "SAFE_then_invalid_abort"
            or config.get("accept_rolling_input_distribution_change") is not True
            or config.get("kpm_spoof") is not None
            or config.get("core_mode") != "active"
            or config.get("source_startup_timeout_s") != 270
            or config.get("core_arm") != "clean_active"
            or config["model"]["provenance"]["poisoned"] is not False
            or any(key in config for key in ("private_trigger_scope", "trigger_motif_mbps", "attack"))
            or config["start_epoch"] < time.time() + 32):
        raise ValueError("invalid clean Figure 6 UPF-reference configuration")
    for name in ("model", "guard"):
        raw = json.dumps(config[name], sort_keys=True, separators=(",", ":")).encode()
        if hashlib.sha256(raw).hexdigest() != config[name + "_canonical_sha256"]:
            raise ValueError("frozen " + name + " hash differs")
    with open(config["core_model_path"], "rb") as stream:
        content = stream.read()
    if hashlib.sha256(content).hexdigest() != config["core_model_sha256"]:
        raise ValueError("independent UPF model differs")
    controller.PollGuard = partial(CoreGuard, core_model=json.loads(content),
                                   core_mode="active")
    controller.Evidence = Evidence
    return config


if __name__ == "__main__":
    controller.load_config = load_config
    controller.main()
