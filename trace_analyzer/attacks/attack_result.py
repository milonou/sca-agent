from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class AttackResult:
    severity_level: str
    leakage_detected: bool
    metrics: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        leakage_dict: Dict[str, Any] = {
            "severity_level": self.severity_level,
            "leakage_detected": self.leakage_detected,
            "metrics": [
                metric if isinstance(metric, dict) and "type" in metric and "value" in metric
                else {"type": str(idx), "value": metric}
                for idx, metric in enumerate(self.metrics)
            ],
        }

        leakage_dict.update(self.extra)
        return leakage_dict