# Chat memory and retrieval experiments

Explore how much conversation history a chat model needs to recall a fact. The Gradio app combines session history, saved facts, summaries and a side-by-side comparison of memory strategies.

## Run locally

Start in the repository root with Python 3 and PowerShell. Use a Groq API key with access to the configured model. The prompt hides the key and sets it for this shell session.

```powershell
Set-Location .\memory-chat
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install gradio pandas python-dotenv langchain-core langchain-groq langchain-text-splitters
$env:GROQ_API_KEY = (Get-Credential -UserName groq -Message 'Enter your Groq key as the password').GetNetworkCredential().Password
python chat_ui.py
```

Open [the chat interface](http://127.0.0.1:7860). The chat module looks for `.env` one directory above the repository root. The PowerShell variable works independently of that location.

## Check session isolation

1. Start a chat, note the session ID and enter **My sample project is called Atlas.**
2. Ask **What is my sample project called?** Inspect the history and saved facts separately.
3. Start another session and repeat the question without mentioning Atlas.
4. Return to the first session. Confirm that its messages are still there.

[Chat history](sqlite_memory.py) and [saved facts](memory_vault.py) use local SQLite storage in `memory.db`. Treat that file as private. Model calls send selected context to Groq. Use fictional data.

## Compare memory strategies

[Memory Battle](memory_battle.py) compares full history, a rolling window, summary only, a memory vault and a summary combined with the vault. Compare recall alongside input tokens and latency. A strategy that needs a summary may have no result until one exists.

For a repeatable experiment, edit a local copy of [benchmark_cases.json](benchmark_cases.json) in place. Set each `session_id` to a populated local session and supply a question and expected answer grounded in that session. The example IDs refer to an existing database and may be absent on a fresh checkout.

Run `python benchmark_runner.py` to make live requests and write a timestamped CSV. [The runner](benchmark_runner.py) looks for the normalized expected text inside the answer. A match can still occur in an incorrect sentence, so inspect individual answers before drawing conclusions.
