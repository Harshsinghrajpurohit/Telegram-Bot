# Telegram Customer Service RAG Bot

This project is a customer-service chatbot that answers questions from product policy documents using Google Gemini, LangChain, FAISS, FastAPI, and Telegram.

## Features

- Loads policy documents from `docs/`
- Splits documents into searchable chunks
- Creates Google Gemini embeddings
- Stores vectors locally with FAISS
- Exposes a FastAPI chat endpoint
- Runs a Telegram bot that uses the same RAG service
- Answers Telegram and API questions from the documents in `docs/`

## Project Structure

- `app/main.py` contains the FastAPI app, schemas, settings, document loading, vector store, and RAG chain.
- `app/telegram_bot.py` contains only the Telegram message handling code.
- `docs/` contains product policy documents used by the RAG system.
- `notebooks/rag_demo.ipynb` contains the step-by-step demo notebook.
- `slides/` contains SVG architecture slides plus Markdown speaker notes.
- `scripts/build_index.py` rebuilds the FAISS vector index manually.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Update `.env`:

```env
GOOGLE_API_KEY=your_google_api_key_here
TELEGRAM_BOT_TOKEN=your_telegram_bot_token_here
```

## Commands To Run Without A Virtual Environment

Use this project Python command if `python` is not available on PATH:

```powershell
$PYTHON = "C:\Program Files\Microsoft SDKs\Azure\CLI2\python.exe"
```

Install dependencies directly into the user Python site packages:

```powershell
cd "D:\Users data\Documents\Project_3_Telegram_Customer_Service_Agent"
& $PYTHON -m pip install --user -r requirements.txt
```

Run the FastAPI server in terminal 1:

```powershell
cd "D:\Users data\Documents\Project_3_Telegram_Customer_Service_Agent"
$PYTHON = "C:\Program Files\Microsoft SDKs\Azure\CLI2\python.exe"
& $PYTHON -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Run the Telegram bot in terminal 2:

```powershell
cd "D:\Users data\Documents\Project_3_Telegram_Customer_Service_Agent"
$PYTHON = "C:\Program Files\Microsoft SDKs\Azure\CLI2\python.exe"
& $PYTHON -m app.telegram_bot
```

Test the API health endpoint in terminal 3:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

Test the chat endpoint:

```powershell
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/chat `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"question":"How long does a refund take?","include_sources":true}'
```

Stop a running API or bot process by pressing `Ctrl+C` in its terminal.

## Run The API

```bash
uvicorn app.main:app --reload
```

Open:

- `GET http://127.0.0.1:8000/health`
- `POST http://127.0.0.1:8000/chat`

Example request:

```json
{
  "question": "How long does a refund take?"
}
```

## Build Or Rebuild The Vector Index

The app can build the FAISS index automatically on startup if it does not exist.

To rebuild it manually:

```bash
python -m scripts.build_index
```

## Run The Telegram Bot

Run this in a separate terminal:

```bash
python -m app.telegram_bot
```

Send a message to your bot in Telegram. The bot will answer using the documents in `docs/`.
