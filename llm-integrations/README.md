# Multi-turn chat with Groq

Run a terminal chat through Groq’s OpenAI-compatible endpoint. [groq_client.py](groq_client.py) keeps the conversation in a Python list and sends the accumulated messages with each request.

## Run locally

Start in the repository root with Python 3 and PowerShell. Use a Groq API key with access to the configured model. The prompt hides the key and sets it for this shell session.

```powershell
Set-Location .\llm-integrations
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install openai python-dotenv
$env:GROQ_API_KEY = (Get-Credential -UserName groq -Message 'Enter your Groq key as the password').GetNetworkCredential().Password
python groq_client.py
```

## Check conversation memory

1. Enter `My sample project is called Atlas.`
2. Ask `What is my sample project called?` The reply should mention Atlas.
3. Type `clear` and repeat the question. Only the system prompt survives the reset.
4. Type `exit` or `quit` to close the chat.

The client keeps no local transcript after exit. Longer conversations send more text to Groq, so use sample data and clear the chat between unrelated tasks. If a request raises an SDK error, the client removes the failed user turn before accepting another question.

The default model is `openai/gpt-oss-120b`. If Groq reports that it is unavailable, check the `MODEL` constant against the chat models enabled for your key.
