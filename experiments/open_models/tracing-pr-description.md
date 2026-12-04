The standalone open-model runner saved local artifacts but never exported them to Langfuse. This change requires configured Langfuse credentials, exports each trace's retained model attempts and retrieval events, flushes, and reads the trace back from the server before writing a verified receipt. Telemetry failures stop the runner.

Existing artifacts can be backfilled with an explicit retrospective marker; they are not described as live tracing. Explicit provider endpoint/model/key selection supports the authorized Z.ai Coding Plan and OpenCode Go resumes, recording the endpoint without credentials. A strict pool cardinality constraint addresses malformed Qwen pool counts.

Validation: four offline DB/transport tests passed; a real archived evaluation was exported to the existing `ws icml` project, with five generations and a tool event confirmed by read-back. A Z.ai API smoke succeeded. OpenCode Go authenticated model listing succeeded, but inference is blocked by the account's region policy and awaits the user's Global setting.

This PR targets the experiment branch because the standalone runner is not present on main. New verification applies to this runner; it does not claim the old optional Langfuse integration in the core was exercised by historical experiments.
