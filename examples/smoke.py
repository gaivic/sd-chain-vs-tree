import json
from slo_spark import FeedbackController, allocate

confidence = {"coding": [0.9] * 7, "math": [0.5] * 7}
controller = FeedbackController(eta=1.0)
controller.observe("math", 0.0, 0.05)
priority = controller.observe("math", 0.2, 0.05)
print(json.dumps({"kind": "synthetic_cpu_smoke_not_benchmark", "budget": 7,
                  "dspark": allocate(confidence, 7),
                  "slo_spark": allocate(confidence, 7, {"math": priority})}, indent=2))
