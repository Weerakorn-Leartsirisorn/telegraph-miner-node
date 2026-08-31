# Telegraph Cited Web Research Miner

A local FastAPI miner for Telegraph. It provides grounded answers for four intents:

- `TEXT_GENERATION`
- `LANGUAGE_GENERATION`
- `WEB_SEARCH`
- `RESEARCH_SYNTHESIS`

The registered public endpoint is `POST /generate`. It runs an Ollama model locally, retrieves live sources only when appropriate, and returns the answer together with provenance metadata.

## What it does

- Answers ordinary writing and explanation requests without unnecessary web context.
- Searches for time-sensitive queries such as prices, news, weather, or current events.
- Detects comparison and synthesis requests (including “synthesize findings across sources”) and retrieves evidence from independent domains before answering.
- Returns source URLs, snippets, source count, and a confidence value.
- Optionally signs the answer-and-source digest with EIP-191 when `PRIVATE_KEY` is configured.

`POST /fact-check` is also available for local use, but it is not part of the current Telegraph registration.

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/) running locally
- An Ollama model. The application default is `qwen3:14b`.
- ngrok only when exposing the local service to Telegraph from a development machine

## Set up and run (PowerShell)

1. Install Python dependencies and prepare local configuration:

   ```powershell
   cd C:\Users\ADMIN\Desktop\telegraph-miner-node
   python -m pip install -r requirements.txt
   Copy-Item .env.example .env
   ```

2. Install Ollama, then download the model configured in `.env` (or use the application default):

   ```powershell
   ollama pull qwen3:14b
   ```

3. Start the miner:

   ```powershell
   python -m uvicorn main:app --host 0.0.0.0 --port 8000
   ```

4. In a second terminal, verify the local service:

   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/health
   ```

## Test the API

The `/generate` endpoint accepts any one of `prompt`, `query`, or `input`.

```powershell
$body = @{ prompt = "Explain what overfitting looks like when a text generation model memorizes training data." } | ConvertTo-Json
Invoke-RestMethod -Method POST `
  -Uri http://127.0.0.1:8000/generate `
  -ContentType "application/json" `
  -Body $body
```

The result contains fields such as:

```text
status, ai_response, sources, source_count, research_synthesis,
confidence, miner_address, signature
```

## Expose it with ngrok

Keep the FastAPI service running, then in a second terminal start a tunnel:

```powershell
& ".\tools\ngrok\ngrok.exe" http 8000
```

If ngrok is installed on your PATH instead, use:

```powershell
ngrok http 8000
```

Use the HTTPS forwarding URL shown by ngrok as `base_url` in `miner.yaml`. Test the public endpoint with a non-browser user agent (this avoids the free ngrok browser-warning page):

```powershell
$headers = @{ "User-Agent" = "TelegraphMinerTest/1.0" }
$body = @{ prompt = "Explain fine-tuning in one concise paragraph." } | ConvertTo-Json
Invoke-RestMethod -Method POST `
  -Uri "https://YOUR-NGROK-URL.ngrok-free.dev/generate" `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body
```



