# ResearchAI (Streamlit)

AI-powered research assistant for students and general research.

## Features
- Student and Research modes
- Multiple AI models with configurable parameters
- Support for latest language models
- Optional URL fetch to include context
- Controls: temperature, top-p, top-k, max tokens
- Session history with expanders
- Upload research papers (PDF/TXT) to ground responses

## Setup

1. Create a virtual environment (recommended)
```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Provide your API key
- Using .env file (recommended for local dev):
  - Edit the created `.env` and set `API_KEY=YOUR_KEY`
- Or export environment variable:
```bash
export API_KEY=YOUR_KEY
```
- Or enter it in the app sidebar at runtime.

## Run
```bash
streamlit run streamlit_app.py
```

## Using research papers
- Use the sidebar "Upload research papers (PDF/TXT)" to attach one or more documents.
- The app will extract text (basic PDF text extraction) and include it in the prompt context.
- Very large files are truncated for performance.

## Notes
- Keep your API key secret. Do not commit or share it.
- URL text fetch is basic; verify important claims from primary sources.
- Use the "Custom model name" field with the exact model ID from your API access.
