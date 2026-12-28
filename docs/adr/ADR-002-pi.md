# ADR-002 · Explicit Pi workers

Legion owns dispatch, scope, process lifetime, verification and reporting. The upstream Pi Agent SDK owns the conversation and tool loop. Its OpenRouter provider supplies streaming and request hooks. CLI JSON would expose raw events and RPC adds a session protocol. The coding-agent session also loads resources that a worker does not need. Pin the two headless packages and keep them optional.

Require explicit public authorization for Pi, or a current endpoint-specific private approval. OpenRouter additionally requires a live strict ZDR match. No automatic fallback. Verify the exact free endpoint and capability before inference. Use Legion's SQLite coordination file for atomic request reservations. File tools only touch explicitly supplied paths. Run a fixed operator gate in a read-only, network-isolated workspace. A failed gate blocks extraction.

The original sensitivity contract remains the legacy adapter interface. Explicit privacy constraints narrow that contract. An unclassified Pi request defaults to private.

Groq uses the same SDK loop with an independently approved free account, authenticated model discovery and separate reservations. OpenCode restricts free chat to its client. Use an isolated standalone client with tools denied and one response. Apply its edits through the same scoped tools and gate. Direct providers rely on explicit account attestations for ZDR and free-tier status. Keep the dispatch and provider binding intact across both paths.
