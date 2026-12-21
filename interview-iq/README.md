# InterviewIQ

Practice technical and behavioral interviews with adaptive questions, feedback on each answer, a session scorecard and an AI coach. Start with the question bank or upload a résumé PDF for questions about your experience.

## Run locally

Start in the repository root with Python 3 and PowerShell. Use a Groq API key with access to the configured model. The prompt hides the key and sets it for this shell session.

```powershell
Set-Location .\interview-iq
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
$env:GROQ_API_KEY = (Get-Credential -UserName groq -Message 'Enter your Groq key as the password').GetNetworkCredential().Password
$env:LLM_MODEL = 'openai/gpt-oss-120b'
python app.py
```

## Practice a round

1. Answer the first question or upload a text-based PDF and choose **Start resume interview**. Use a redacted sample résumé.
2. Type an answer or record up to 90 seconds of audio. **Transcribe with Whisper** sends the clip to Groq. Review the text and choose **Add transcript to answer** before submitting.
3. After submitting, check the question shown under **Previous answer feedback**. The active interview panel may already show the next question.
4. Ask the coach **How can I improve?** and generate a performance report to review the session.

Questions and answers go to Groq. Use fictional examples and avoid confidential employer or candidate information.

## Interpret the scores

Keyword coverage measures overlap with expected terms. AI quality evaluates correctness, relevance, depth, application and clarity. A list of keywords can score highly on coverage while explaining very little. An unavailable AI review is different from a score of zero. For behavioral answers, STAR checks for situation, task, action and result.

## Configuration and checks

[Settings](core/config.py) read environment variables first, then `interview-iq/.env`. For persistent local settings, copy [.env.example](.env.example) to `.env` and replace **both** placeholder values for `GROQ_API_KEY` and `LLM_MODEL`. Keep the key out of Git. Use a chat model available to your account.

Run the following from the project directory with the virtual environment active.

```powershell
python -m pytest -q
python -m ruff check .
```

For a live scoring check, run `python calibration_check.py`. It compares a keyword list, an incorrect answer and a substantive paraphrase. Model scores can vary between runs.
