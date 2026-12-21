# LangChain concept explainer

[app.py](app.py) asks Groq for a three-sentence explanation of a topic for beginners. The example runs once and prints the answer in the terminal.

## Run locally

Start in the repository root with Python 3 and PowerShell. Use a Groq API key with access to the configured model. The prompt hides the key and sets it for this shell session.

```powershell
Set-Location .\langchain-summarizer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install langchain-core langchain-groq python-dotenv
$env:GROQ_API_KEY = (Get-Credential -UserName groq -Message 'Enter your Groq key as the password').GetNetworkCredential().Password
python app.py
```

## Follow the chain

The expression `prompt | model | parser` passes each step’s output to the next step.

1. `ChatPromptTemplate` fills the `{topic}` placeholder with **LangChain**.
2. `ChatGroq` sends the prompt to `openai/gpt-oss-20b` at temperature `0.3`.
3. `StrOutputParser` extracts plain text from the response.

## Try another topic

Replace the existing invocation in [app.py](app.py) with the following line and run `python app.py` again.

```python
response = chain.invoke({"topic": "vector embeddings"})
```

Check whether the explanation is understandable without prior knowledge. The prompt requests three sentences, but the parser does not enforce the sentence count.
