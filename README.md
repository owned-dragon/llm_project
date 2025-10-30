# ResearchAI (Streamlit)

AI-powered research assistant for students and general research.

## Features

### Core Features
- **Student and Research modes** - Tailored responses for different audiences
- **Multiple AI models** with configurable parameters (temperature, top-p, top-k, max tokens)
- **Support for latest language models** (Gemini 2.5 Flash & Pro)
- **Optional URL fetch** to include web context
- **Session history** with expandable conversation tracking
- **Upload research papers** (PDF/TXT) to ground responses with inline citations

### NotebookLM-Inspired Features 🆕
- **🎙️ Audio Overview Generator** - Create podcast-style conversational summaries of your documents
  - Multiple styles: conversational, educational, debate
  - Generates speaker dialogue with timestamps
  - Downloadable scripts
- **📖 Study Guide Generator** - Comprehensive study materials including:
  - Executive summaries
  - Key concepts and definitions
  - Study questions (recall to analysis)
  - Practice problems
  - Glossary of terms
- **📅 Timeline Extraction** - Automatically extract and visualize chronological events from documents
- **📋 Briefing Document Generator** - Executive-style summaries with:
  - TL;DR sections
  - Key findings and insights
  - Implications and recommendations
  - Customizable for different audiences (executive, technical, general)

### Additional Features
- **Quiz Generation** - AI-generated quizzes from uploaded content
- **Interactive Dashboards** - Multi-tile analytics and visualizations
- **Source Citations** - Inline citations with clickable references to source documents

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

## Using the App

### Sections
The app has four main sections accessible via the sidebar:

1. **Chat** - Interactive Q&A with your documents
   - Ask questions and get AI-powered answers
   - Inline citations to source documents
   - Conversation history tracking
   
2. **NotebookLM** - Advanced document analysis tools
   - Generate audio overview scripts (podcast-style)
   - Create comprehensive study guides
   - Extract timelines from documents
   - Generate executive briefing documents
   
3. **Quiz** - Generate and take quizzes based on your documents
   
4. **Dashboards** - Visual analytics and insights

### Working with Documents
- Use the sidebar "Upload research papers (PDF/TXT)" to attach one or more documents
- The app will extract text (basic PDF text extraction) and include it in the prompt context
- Very large files are truncated for performance
- Citations are automatically generated with clickable references

## Documentation

- **[Quick Start Guide](QUICK_START_NOTEBOOKLM.md)** - Get started with NotebookLM features in 3 steps
- **[NotebookLM Features Guide](NOTEBOOKLM_FEATURES.md)** - Comprehensive documentation of all NotebookLM features
- **[Changelog](CHANGELOG_NOTEBOOKLM.md)** - Details of what was added in version 2.0

## Notes
- Keep your API key secret. Do not commit or share it.
- URL text fetch is basic; verify important claims from primary sources.
- Use the "Custom model name" field with the exact model ID from your API access.
