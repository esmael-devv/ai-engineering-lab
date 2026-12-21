# Webpage summarizer

Enter a public URL to generate a Markdown overview, key points and takeaways. The app fetches the page locally and sends its extracted text to Groq.

## Run locally

Start in the repository root with Python 3 and PowerShell. Use a Groq API key with access to the configured model. The prompt hides the key and sets it for this shell session.

```powershell
Set-Location .\web-intelligence
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install requests beautifulsoup4 openai python-dotenv gradio
$env:GROQ_API_KEY = (Get-Credential -UserName groq -Message 'Enter your Groq key as the password').GetNetworkCredential().Password
python app.py
```

Open the local Gradio URL printed in the terminal. Try `https://example.com` and compare the summary with the source page.

## Troubleshoot by stage

| Command | What to check |
| --- | --- |
| `python scraper.py` | Enter the same URL. Inspect the title and extracted text without calling Groq. |
| `python summarizer.py` | Generate the summary in the terminal using `openai/gpt-oss-120b`. |
| `python app.py` | Run both stages through the browser interface. |

[The scraper](scraper.py) defaults to HTTPS, uses a 15-second request timeout and accepts HTML. It strips scripts, navigation and other page elements before keeping the first 12,000 characters of text. JavaScript-rendered content and material beyond that cutoff may be missing from the summary.

Use public pages you have permission to process. Keep the app local because it fetches user-supplied URLs from your machine. Avoid private network addresses and URLs containing credentials.
