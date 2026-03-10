# API Documentation

## Base URL

```
http://localhost:8000
```

## Authentication

Currently no authentication required. Add authentication middleware for production.

---

## Endpoints

### 1. Health Check

**GET** `/health`

Check if the API is running and get service information.

**Response:**

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "vector_db": "local",
  "models": {
    "embedding": "sentence-transformers/all-MiniLM-L6-v2",
    "rerank": "BAAI/bge-reranker-base",
    "llm": "gpt-3.5-turbo"
  }
}
```

---

### 2. Search Documents

**POST** `/api/v1/search`

Search for documents using hybrid search (BM25 + Vector + Re-ranking).

**Request Body:**

```json
{
  "query": "What is machine learning?",
  "top_k": 5,
  "use_rerank": true,
  "filters": {
    "category": "ai"
  }
}
```

**Parameters:**

- `query` (string, required): Search query
- `top_k` (integer, optional): Number of results to return (default: 5, max: 50)
- `use_rerank` (boolean, optional): Whether to use re-ranking (default: true)
- `filters` (object, optional): Metadata filters to apply

**Response:**

```json
{
  "query": "What is machine learning?",
  "results": [
    {
      "content": "Machine learning is a subset of AI...",
      "score": 0.89,
      "metadata": {
        "source": "ml_basics.md",
        "category": "ai"
      },
      "doc_id": "doc123"
    }
  ],
  "total_results": 5,
  "bm25_count": 10,
  "vector_count": 10,
  "reranked": true,
  "processing_time_ms": 245.3
}
```

**Example (curl):**

```bash
curl -X POST "http://localhost:8000/api/v1/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is machine learning?",
    "top_k": 5,
    "use_rerank": true
  }'
```

**Example (Python):**

```python
import requests

response = requests.post(
    "http://localhost:8000/api/v1/search",
    json={
        "query": "What is machine learning?",
        "top_k": 5,
        "use_rerank": True
    }
)
print(response.json())
```

---

### 3. Chat with RAG

**POST** `/api/v1/chat`

Get AI-generated answers based on retrieved context.

**Request Body:**

```json
{
  "query": "Explain neural networks",
  "conversation_id": "optional-uuid",
  "top_k": 5,
  "stream": false,
  "system_prompt": "Optional custom system prompt"
}
```

**Parameters:**

- `query` (string, required): User question
- `conversation_id` (string, optional): ID to maintain conversation context
- `top_k` (integer, optional): Number of context documents (default: 5)
- `stream` (boolean, optional): Stream response (not implemented yet)
- `system_prompt` (string, optional): Custom system prompt for LLM

**Response:**

```json
{
  "query": "Explain neural networks",
  "answer": "Neural networks are computing systems inspired by biological neural networks...",
  "sources": [
    {
      "content": "Neural networks consist of layers...",
      "score": 0.92,
      "metadata": { "source": "neural_networks.md" },
      "doc_id": "doc456"
    }
  ],
  "conversation_id": "abc-123-xyz",
  "timestamp": "2026-03-10T10:30:00Z",
  "model": "gpt-3.5-turbo"
}
```

**Example:**

```bash
curl -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Explain neural networks",
    "top_k": 5
  }'
```

---

### 4. Get Conversation History

**GET** `/api/v1/conversation/{conversation_id}`

Retrieve history of a conversation.

**Response:**

```json
{
  "conversation_id": "abc-123-xyz",
  "history": [
    {
      "query": "What is ML?",
      "answer": "Machine learning is...",
      "timestamp": "2026-03-10T10:25:00Z"
    }
  ]
}
```

---

### 5. Clear Conversation

**DELETE** `/api/v1/conversation/{conversation_id}`

Clear conversation history.

**Response:**

```json
{
  "message": "Conversation abc-123-xyz cleared successfully"
}
```

---

### 6. Index Documents

**POST** `/api/v1/index`

Add documents to the search index.

**Request Body:**

```json
{
  "documents": [
    {
      "content": "Document text here...",
      "metadata": {
        "source": "example.txt",
        "category": "reference"
      },
      "doc_id": "optional-custom-id"
    }
  ],
  "batch_size": 100
}
```

**Parameters:**

- `documents` (array, required): List of documents to index
  - `content` (string, required): Document text
  - `metadata` (object, optional): Document metadata
  - `doc_id` (string, optional): Custom document ID
- `batch_size` (integer, optional): Batch size for indexing (default: 100)

**Response:**

```json
{
  "success": true,
  "documents_indexed": 10,
  "message": "Successfully indexed 10 documents",
  "errors": []
}
```

**Example:**

```python
import requests

documents = [
    {
        "content": "Python is a programming language...",
        "metadata": {"source": "python.txt", "topic": "programming"}
    },
    {
        "content": "Machine learning enables computers to learn...",
        "metadata": {"source": "ml.txt", "topic": "ai"}
    }
]

response = requests.post(
    "http://localhost:8000/api/v1/index",
    json={"documents": documents}
)
print(response.json())
```

---

### 7. Get Statistics

**GET** `/api/v1/stats`

Get search engine statistics.

**Response:**

```json
{
  "bm25": {
    "num_documents": 1000,
    "avg_doc_length": 245.3,
    "index_type": "BM25"
  },
  "vector": {
    "num_documents": 1000,
    "embedding_dim": 384,
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "index_type": "numpy",
    "use_faiss": false
  },
  "weights": {
    "bm25_weight": 0.3,
    "vector_weight": 0.7
  }
}
```

---

## Error Responses

All endpoints return consistent error format:

```json
{
  "detail": "Error message describing what went wrong"
}
```

**Common HTTP Status Codes:**

- `200`: Success
- `400`: Bad request (invalid parameters)
- `404`: Not found
- `500`: Internal server error

---

## Rate Limiting

Currently no rate limiting. Implement rate limiting for production use.

---

## Interactive Documentation

Visit these URLs when server is running:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

Both provide interactive API testing and automatically updated documentation.

---

## SDK Examples

### Python Client

```python
import requests

class HybridRAGClient:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url
        self.api_url = f"{base_url}/api/v1"

    def search(self, query, top_k=5, use_rerank=True):
        response = requests.post(
            f"{self.api_url}/search",
            json={"query": query, "top_k": top_k, "use_rerank": use_rerank}
        )
        return response.json()

    def chat(self, query, conversation_id=None, top_k=5):
        response = requests.post(
            f"{self.api_url}/chat",
            json={
                "query": query,
                "conversation_id": conversation_id,
                "top_k": top_k
            }
        )
        return response.json()

    def index_documents(self, documents):
        response = requests.post(
            f"{self.api_url}/index",
            json={"documents": documents}
        )
        return response.json()

# Usage
client = HybridRAGClient()

# Search
results = client.search("What is machine learning?")
print(results)

# Chat
answer = client.chat("Explain neural networks")
print(answer['answer'])
```

---

## Best Practices

1. **Use Re-ranking**: Keep `use_rerank=true` for better precision
2. **Appropriate top_k**: Use 5-10 for most cases
3. **Metadata Filters**: Use filters to narrow results
4. **Conversation IDs**: Maintain conversation context for follow-up questions
5. **Batch Indexing**: Index documents in batches for better performance
6. **Error Handling**: Always handle potential errors
7. **Caching**: Consider caching frequent queries
8. **Monitoring**: Track query performance and adjust parameters
