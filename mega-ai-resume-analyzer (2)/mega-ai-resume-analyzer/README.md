# MEGA AI Resume Analyzer

ATS score, ML role prediction, semantic job matching, skills gap, AI feedback, resume ranking, comparison, history and more.
Blue and white UI with dark mode. Backend: FastAPI + scikit-learn. Frontend: one HTML file served by FastAPI.

## Run locally
```bash
pip install -r requirements.txt
uvicorn main:app --reload        # open http://localhost:8000
```

## Optional upgrades (each one falls back gracefully if missing)
| Feature | How to enable |
|---|---|
| Semantic matching | `pip install sentence-transformers` |
| Entity extraction (NER) | `pip install spacy && python -m spacy download en_core_web_sm` |
| OCR for scanned PDFs | `pip install pytesseract pdf2image` + install Tesseract and Poppler |
| AI written feedback | set `ANTHROPIC_API_KEY` (optional `CLAUDE_MODEL`) |
| Real role model | put the Kaggle resume dataset at `data/resume_dataset.csv` (columns `Category`, `Resume`); accuracy and F1 show at `/api/model-info` |

## Deploy
Render / Railway: create a Web Service from this repo, choose **Docker**, add `ANTHROPIC_API_KEY` as an environment variable.
Set `MEGA_DB` to a path on a persistent disk so user history survives restarts.

## API
`POST /api/analyze` · `POST /api/rank` · `POST /api/compare` · `POST /api/export-docx` · `POST /api/register` · `POST /api/login` · `GET /api/history` · `GET /api/model-info`
