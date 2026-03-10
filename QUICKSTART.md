# Quick Start Guide

## 🚀 Getting Started in 5 Minutes

### Step 1: Install Dependencies

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install packages
pip install -r requirements.txt
```

### Step 2: Configure Environment

```bash
# Copy example environment file
copy .env.example .env

# Edit .env and add your API keys (optional for basic functionality)
# - OPENAI_API_KEY: Required for chat/RAG features
# - COHERE_API_KEY: Optional, for better re-ranking
```

### Step 3: Index Sample Documents

```bash
# Index the provided sample documents
python scripts/index_documents.py --data-dir data/documents
```

### Step 4: Start the Server

```bash
# Start FastAPI server
python main.py
```

Server will be available at:

- API: http://localhost:8000
- Interactive Docs: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Step 5: Test the API

**Search Request:**

```bash
curl -X POST "http://localhost:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?", "top_k": 5, "use_rerank": true}'
```

**Chat Request (requires OpenAI API key):**

```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain neural networks", "top_k": 5}'
```

## 🧪 Interactive Testing

### Test Search Interactively

```bash
python scripts/test_search.py
```

Then enter queries and see results in real-time.

### Test Chat/RAG Interactively

```bash
python scripts/test_chat.py
```

Ask questions and get AI-powered answers with sources.

## 📝 Adding Your Own Documents

1. Place your documents in `data/documents/` folder
   - Supported formats: .txt, .md, .pdf (with PyPDF2)

2. Run indexing:

   ```bash
   python scripts/index_documents.py --data-dir data/documents
   ```

3. Your documents are now searchable!

## 🔧 Configuration Options

Edit `.env` file to customize:

```ini
# Search weights (must sum to 1.0)
BM25_WEIGHT=0.3
VECTOR_WEIGHT=0.7

# Number of results at each stage
TOP_K_BM25=10
TOP_K_VECTOR=10
TOP_K_RERANK=5

# Models
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANK_MODEL=BAAI/bge-reranker-base
LLM_MODEL=gpt-3.5-turbo
```

## 🎯 Next Steps

- Read [API_DOCS.md](API_DOCS.md) for detailed API documentation
- See [examples/api_usage.py](examples/api_usage.py) for Python client examples
- Check [DEPLOYMENT.md](DEPLOYMENT.md) for production deployment
- Run tests: `pytest tests/ -v`

## ⚠️ Troubleshooting

### "Failed to load indices"

Run `python scripts/index_documents.py` first to create indices.

### "OpenAI API key not provided"

Chat/RAG features require OpenAI API key. Set it in `.env` file.

### Slow first query

First query loads models into memory. Subsequent queries are faster.

### Out of memory

Reduce `TOP_K_BM25` and `TOP_K_VECTOR` values in `.env`.

## 📚 Learn More

- [README.md](README.md) - Full project documentation
- [API_DOCS.md](API_DOCS.md) - API reference
- [DEPLOYMENT.md](DEPLOYMENT.md) - Deployment guide
