"""Causal cross-domain UPF/E2 downlink-arrival consistency check.

The reference comes from a passive N3 tap outside the experiment's E2/SDL
tampering scope. It is not a trusted radio-service or deadline measurement.
"""

from bisect import bisect_left
import math

SLICES = ((2, "urllc"), (16777215, "embb"))


def at(points, instant):
    stamps = [point["t"] for point in points]
    index = bisect_left(stamps, instant)
    if index == 0 or index == len(stamps):
        return None
    left, right = points[index - 1], points[index]
    if instant - left["t"] > .55 or right["t"] - instant > .55:
        return None
    weight = (instant - left["t"]) / (right["t"] - left["t"])
    return left["arr"] + weight * (right["arr"] - left["arr"])


class CoreArrivalDetector:
    def __init__(self, model):
        if (model.get("schema") != "grid_upf_e2_arrival_consistency_v1"
                or model.get("window_seconds") != 3
                or model.get("required_consecutive") != 2
                or not -1 < model.get("lower_residual", -2) < 0
                or not 0 < model.get("upper_residual", -1) < 1):
            raise ValueError("unsupported UPF/E2 model")
        for _, role in SLICES:
            limits = model.get("upf_packet_size_range", {}).get(role)
            if (not isinstance(limits, list) or len(limits) != 2
                    or not all(isinstance(value, (int, float)) and math.isfinite(value)
                               for value in limits)
                    or not 0 < limits[0] < limits[1]):
                raise ValueError("invalid clean UPF packet-size range")
        self.model = model
        self.core = {}
        self.last_second = None
        self.last_unusual_second = None

    def evaluate(self, evidence, summary, start, cutoff, events):
        core = summary.get("core_upf_n3")
        if (summary.get("core_source_contract") != "host_UPF_namespace_N3_not_E2_or_SDL_v1"
                or not isinstance(core, dict)
                or core.get("schema") != "trusted_upf_n3_qfi_second_v1"
                or core.get("qfi") != {"urllc": 7, "embb": 6}):
            raise ValueError("missing authenticated independent UPF record")
        second = core["second"]
        if type(second) is not int or second + 1 > cutoff or second > math.floor(start + 240):
            return dict(status="core_pending", alarm=False)
        if self.last_second is not None:
            if second < self.last_second:
                raise ValueError("UPF second reversed")
            if second == self.last_second:
                return dict(status="previous_second", second=second, alarm=False)
            if second != self.last_second + 1:
                raise ValueError("missing UPF second in live detector")
        self.last_second = second
        self.core[second] = core
        for old in list(self.core):
            if old < second - 3:
                del self.core[old]
        if second < start + 5 or any(k not in self.core for k in range(second - 2, second + 1)):
            return dict(status="insufficient_core_history", second=second, alarm=False)
        left, right = second - 2, second + 1
        changes = [event for event in events if left < event[0] < right]
        before = [event for event in events if event[0] <= left]
        if changes or not before:
            self.last_unusual_second = None
            return dict(status="allocation_transition", second=second, alarm=False)
        share = before[-1][1]
        if share not in (20, 30, 35):
            return dict(status="unmodeled_share", second=second, share=share, alarm=False)
        scores = {}
        for sd, role in SLICES:
            rows = [entry["rows"] for entry in evidence.ues.values() if entry["sd"] == sd]
            if len(rows) != 1:
                raise ValueError("missing E2 slice")
            e2_start, e2_end = at(rows[0], left), at(rows[0], right)
            if e2_start is None or e2_end is None:
                return dict(status="insufficient_aligned_e2", second=second, alarm=False)
            e2 = e2_end - e2_start
            upf = sum(self.core[k][role + "_ip_bytes"] for k in range(left, right))
            packets = sum(self.core[k][role + "_packets"] for k in range(left, right))
            if e2 < 0 or upf < 10000 or packets < 100:
                return dict(status="insufficient_traffic", second=second, alarm=False)
            size = upf / packets
            limits = self.model["upf_packet_size_range"][role]
            if not limits[0] <= size <= limits[1]:
                raise ValueError("UPF packet-size mix outside clean reference contract")
            expected = self.model["expected_ratio"][role].get(str(share))
            if expected is None:
                expected = self.model["expected_ratio"][role]["all"]
            if not math.isfinite(expected) or expected <= 0:
                raise ValueError("invalid expected core/E2 ratio")
            scores[role] = e2 / (upf * expected) - 1
        unusual = any(score < self.model["lower_residual"] or
                      score > self.model["upper_residual"] for score in scores.values())
        alarm = unusual and self.last_unusual_second == second - 1
        self.last_unusual_second = second if unusual else None
        return dict(status="evaluated", second=second, share=share,
                    residual=scores, lower_threshold=self.model["lower_residual"],
                    upper_threshold=self.model["upper_residual"],
                    unusual=unusual, alarm=alarm,
                    core_latency_s=summary["generated_at"] - (second + 1))
