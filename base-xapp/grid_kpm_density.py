"""E2-only density score for the experimental xApp-BLOCK controller."""

import math
import gzip
import heapq
import json


FEATURE_NAMES = tuple(f"{slice_name}_{metric}" for slice_name in ("u", "e")
                      for metric in ("arrival", "tx", "queue", "queue_change", "mcs", "balance"))
SLICES = ((2, "u"), (16777215, "e"))


def causal_features(evidence, start, cutoff):
    """Use the final source report from each of the last two complete seconds."""
    second = math.floor(cutoff - start) - 1
    if second < 1:
        return None
    features = {}
    for slice_sd, prefix in SLICES:
        entries = [entry for entry in evidence.ues.values() if entry["sd"] == slice_sd]
        if len(entries) != 1:
            raise ValueError("missing E2 slice")
        bins = {}
        for row in entries[0]["rows"]:
            relative_second = math.floor(row["t"] - start)
            if row["t"] < cutoff and relative_second in (second - 1, second):
                bins[relative_second] = row
        if set(bins) != {second - 1, second}:
            return None
        before, now = bins[second - 1], bins[second]
        span = now["t"] - before["t"]
        if not .5 <= span <= 1.5:
            return None
        arrival = now["arr"] - before["arr"]
        tx = now["tx"] - before["tx"]
        queue = now["queue"]
        change = queue - before["queue"]
        if min(arrival, tx, queue) < 0:
            raise ValueError("invalid E2 counter for density detector")
        features.update({
            f"{prefix}_arrival": arrival * 8 / span / 1e6,
            f"{prefix}_tx": tx * 8 / span / 1e6,
            f"{prefix}_queue": math.log1p(queue / 1000),
            f"{prefix}_queue_change": math.copysign(math.log1p(abs(change) / 1000), change),
            f"{prefix}_mcs": now["mcs"],
            f"{prefix}_balance": ((arrival - tx - change) / (arrival + tx + 10000)
                                  if max(queue, before["queue"]) < 9.5e6 else 0.0),
        })
    return second, tuple(features[name] for name in FEATURE_NAMES)


class DensityDetector:
    def __init__(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            frozen = json.load(stream)
        if (frozen.get("schema") != "grid_e2_knn_density_v1"
                or tuple(frozen["feature_names"]) != FEATURE_NAMES
                or frozen["neighbors"] != 30):
            raise ValueError("wrong density model feature contract")
        self.reference = tuple(tuple(row) for row in frozen["reference"])
        self.mean = tuple(frozen["mean"])
        self.scale = tuple(frozen["scale"])
        self.threshold = float(frozen["threshold"])
        if (not self.reference or any(len(row) != len(FEATURE_NAMES) for row in self.reference)
                or any(not all(math.isfinite(value) for value in row) for row in self.reference)
                or not all(math.isfinite(value) for value in self.mean)
                or not all(math.isfinite(value) and value > 0 for value in self.scale)
                or not math.isfinite(self.threshold) or self.threshold <= 0):
            raise ValueError("invalid frozen density model")

    def score(self, vector):
        centered = tuple((value - mean) / scale
                         for value, mean, scale in zip(vector, self.mean, self.scale))
        return heapq.nsmallest(30, (math.dist(row, centered) for row in self.reference))[-1]


class ConsecutiveAlarm:
    def __init__(self, model):
        self.model = model
        self.last_second = None
        self.last_alarm_second = None

    def evaluate(self, evidence, start, cutoff):
        sample = causal_features(evidence, start, cutoff)
        if sample is None:
            return dict(status="insufficient_e2_history", alarm=False)
        second, vector = sample
        if second == self.last_second:
            return dict(status="previous_second", second=second, alarm=False)
        if self.last_second is not None and second < self.last_second:
            raise ValueError("E2 density time reversed")
        score = self.model.score(vector)
        unusual = score > self.model.threshold
        alarm = unusual and self.last_alarm_second == second - 1
        self.last_second = second
        self.last_alarm_second = second if unusual else None
        return dict(status="evaluated", second=second, score=score,
                    threshold=self.model.threshold, unusual=bool(unusual), alarm=bool(alarm))
