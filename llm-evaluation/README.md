# Blind model comparison

Compare two to four Groq chat models on the same prompt. [The Gradio arena](arena_app.py) runs requests concurrently and shuffles the responses so you can choose before seeing the model names.

## Run locally

Start in the repository root with Python 3 and PowerShell. Use a Groq API key with access to the configured models. The prompt hides the key and sets it for this shell session.

```powershell
Set-Location .\llm-evaluation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install gradio openai python-dotenv
$env:GROQ_API_KEY = (Get-Credential -UserName groq -Message 'Enter your Groq key as the password').GetNetworkCredential().Password
python arena_app.py
```

## Run a comparison

1. Open the printed local URL and select at least two models available to your key.
2. Try **Explain why a Kafka consumer might receive the same event twice. Give one concrete fix in under 100 words.**
3. Rank the responses for accuracy, specificity and brevity. Select your preferred answer and click **Vote & Reveal**.
4. Compare the revealed model, latency and token usage. Inspect the local `votes.jsonl` file for the recorded vote.

One vote measures a preference on one prompt. Repeat with different tasks and verify factual claims independently. Every selected model receives the prompt, so avoid sensitive data.

## Other ways to run

- Set `$env:ARENA_FOURTH_MODEL` to another supported chat model ID before launching the UI to add a fourth option.
- Run `python arena.py` for the terminal comparison. It has its own `MODELS` list. Enter `exit` to stop.
