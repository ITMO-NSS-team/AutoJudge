# Who&When EvaluationSpec

Taxonomy text is loaded from `TAXONOMY.MD`.

```json
{
  "benchmark_id": "who_and_when",
  "targets": [
    {
      "id": "origin_event",
      "question": "Which message first contains the decisive mistake that caused the failed attempt?",
      "source": "events",
      "cardinality": "one",
      "allow_none": false
    }
  ],
  "metrics": [
    {
      "id": "agent_accuracy",
      "target": "origin_event",
      "kind": "exact",
      "projection": "actor",
      "label": "agent"
    },
    {
      "id": "step_accuracy",
      "target": "origin_event",
      "kind": "exact",
      "projection": "index",
      "label": "step"
    }
  ]
}
```
