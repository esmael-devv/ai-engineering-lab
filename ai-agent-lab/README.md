# Research and calculation agent

Inspect how a model selects tools, uses search results and performs arithmetic. The Gradio dashboard shows the answer alongside tool calls, success counts and source URLs.

## Run locally

Start in the repository root with Python 3 and PowerShell. Use a Groq API key with access to the configured model. The prompt hides the key and sets it for this shell session.

```powershell
Set-Location .\ai-agent-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install gradio pandas langchain-core langchain-community langchain-groq ddgs python-dotenv
$env:GROQ_API_KEY = (Get-Credential -UserName groq -Message 'Enter your Groq key as the password').GetNetworkCredential().Password
python agent_ui.py
```

Open [the dashboard](http://127.0.0.1:7861). The agent scripts explicitly look for `.env` one directory above the repository root. Setting the key in PowerShell avoids that path dependency.

## Inspect a tool call

- Ask **What is 15% of 240?** Check for an answer of 36 and inspect whether the agent used `calculate_percentage`.
- Ask **Find the 2020 Census population of Columbus, Ohio, then calculate 10% of it.** Compare the search result with the number passed to the calculator. For a population of 905,748 the result should be 90,574.8.

[The agent](research_calculator_agent.py) binds search and arithmetic tools to `openai/gpt-oss-20b` and limits execution to five tool rounds. [Web search](research_tools.py) returns up to five DuckDuckGo results. A URL in the trace tells you where to check a claim. Read the source before relying on the answer.

## Verify the dashboard

Run `python test_agent_ui.py` in the activated environment. The script mocks agent execution and checks citation cleanup, trace rendering, metrics and source extraction. Live questions send data to Groq and may send search terms to DuckDuckGo.
