# Who&When Chat Verdict JSON Schema

```json
{
  "type": "object",
  "required": ["mistake_step", "mistake_agent", "rationale"],
  "properties": {
    "mistake_step": {
      "type": "integer",
      "minimum": 1,
      "description": "1-based event index matching events[].index (1..N), NOT 0-based source_step."
    },
    "mistake_agent": {
      "type": "string",
      "description": "Exact actor name from events[mistake_step - 1].actor."
    },
    "rationale": {
      "type": "string",
      "description": "Concise 1-3 sentence explanation of why this event is the originating mistake."
    }
  }
}
```
