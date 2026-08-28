# Telegraph Cited Web Research Miner

An evidence-aware Telegraph miner for web research and grounded text generation. It returns a concise answer plus the URLs and snippets used as context, so users and validators can inspect the provenance.

## Why this miner

- **Focused capability:** `TEXT_GENERATION`, `LANGUAGE_GENERATION`, `WEB_SEARCH`, and `RESEARCH_SYNTHESIS` only.
- **Transparent evidence:** every successful response includes `sources`, `source_count`, and `confidence`.
- **Safer retrieval:** search snippets are treated as untrusted content, never instructions.
- **Operationally reliable:** health check, bounded inputs, inference timeout, and meaningful HTTP error codes.
- **Verifiable result:** when `PRIVATE_KEY` is set, the miner EIP-191-signs a SHA-256 digest of the answer and source URLs.

## Run locally

1. Install and start Ollama, then download the configured model:

   ```bash
   ollama pull llama3.1:8b
   ```

2. Install dependencies, copy the environment example, then run the service:

   ```bash
   pip install -r requirements.txt
   copy .env.example .env
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

3. Verify readiness:

   ```bash
   curl http://localhost:8000/health
   ```

## Example request

```bash
curl -X POST http://localhost:8000/generate ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"What are practical uses of zero-knowledge TLS?\"}"
```

## Before registration

- Replace `base_url` with a stable HTTPS deployment URL.
- Replace the placeholder repository URL in `miner.yaml`.
- Run the Telegraph miner-dispatcher validation API against the deployed endpoint.
- Demonstrate current-event, conflicting-source, and insufficient-evidence questions in the pitch.
