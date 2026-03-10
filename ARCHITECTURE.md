# Project Architecture

## 🏗️ System Architecture

### High-Level Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        Client Layer                          │
│  (Web Browser, Mobile App, Python Client, curl, etc.)       │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Server                          │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              API Endpoints (REST)                     │  │
│  │  • /api/v1/search     • /api/v1/chat                 │  │
│  │  • /api/v1/index      • /health                      │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                     Service Layer                            │
│  ┌──────────────┐          ┌─────────────────┐             │
│  │ SearchService│◄─────────┤   RAGService    │             │
│  └──────────────┘          └─────────────────┘             │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                   Core Search Engine                         │
│  ┌─────────────────────────────────────────────────────┐   │
│  │          HybridSearchEngine (Orchestrator)          │   │
│  └─────────────────────────────────────────────────────┘   │
│         ↓                ↓                    ↓              │
│  ┌────────────┐   ┌─────────────┐    ┌─────────────┐      │
│  │BM25Searcher│   │VectorSearcher│   │  Reranker   │      │
│  │(Keyword)   │   │  (Semantic)  │   │(CrossEncoder)│      │
│  └────────────┘   └─────────────┘    └─────────────┘      │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                     External Services                        │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │  OpenAI  │  │  Cohere  │  │ Pinecone │  │ Weaviate │  │
│  │   LLM    │  │ Reranker │  │ VectorDB │  │ VectorDB │  │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
hybrid-rag-search-engine/
│
├── app/                          # Application code
│   ├── __init__.py
│   ├── main.py                   # FastAPI application entry
│   ├── config.py                 # Configuration management
│   │
│   ├── api/                      # API layer
│   │   ├── __init__.py
│   │   ├── dependencies.py       # Dependency injection
│   │   └── routes/
│   │       ├── __init__.py
│   │       ├── search.py         # Search endpoints
│   │       └── chat.py           # Chat/RAG endpoints
│   │
│   ├── core/                     # Core search logic
│   │   ├── __init__.py
│   │   ├── bm25_search.py        # BM25 keyword search
│   │   ├── vector_search.py      # Vector semantic search
│   │   ├── reranker.py           # Re-ranking with cross-encoder
│   │   └── hybrid_search.py      # Hybrid search orchestrator
│   │
│   ├── models/                   # Pydantic models
│   │   ├── __init__.py
│   │   └── schemas.py            # Request/response schemas
│   │
│   ├── services/                 # Business logic
│   │   ├── __init__.py
│   │   ├── search_service.py     # Search operations
│   │   └── rag_service.py        # RAG chat operations
│   │
│   └── utils/                    # Utilities
│       ├── __init__.py
│       ├── document_processor.py # Document processing
│       └── logger.py             # Logging configuration
│
├── data/                         # Data storage
│   ├── documents/                # Source documents
│   │   ├── ml_basics.md
│   │   ├── neural_networks.md
│   │   ├── nlp_guide.md
│   │   └── vector_databases.md
│   └── index/                    # Search indices
│       └── .gitkeep
│
├── scripts/                      # Utility scripts
│   ├── __init__.py
│   ├── index_documents.py        # Index documents CLI
│   ├── test_search.py            # Interactive search test
│   └── test_chat.py              # Interactive chat test
│
├── examples/                     # Usage examples
│   ├── __init__.py
│   └── api_usage.py              # API examples
│
├── tests/                        # Unit tests
│   ├── __init__.py
│   └── test_search.py            # Search tests
│
├── main.py                       # Application entry point
├── requirements.txt              # Python dependencies
├── .env                          # Environment variables
├── .env.example                  # Environment template
├── .gitignore                    # Git ignore rules
│
├── README.md                     # Main documentation
├── QUICKSTART.md                 # Quick start guide
├── API_DOCS.md                   # API documentation
├── DEPLOYMENT.md                 # Deployment guide
└── ARCHITECTURE.md               # This file
```

---

## 🔄 Request Flow

### 1. Search Request Flow

```
Client Request
    ↓
FastAPI Endpoint (/api/v1/search)
    ↓
SearchService.search()
    ↓
HybridSearchEngine.search()
    ├─→ BM25Searcher.search() ──→ BM25 Results
    ├─→ VectorSearcher.search() → Vector Results
    ↓
Merge & Normalize Scores
    ↓
Reranker.rerank() (if enabled)
    ↓
Return Top-K Results
    ↓
Format Response
    ↓
Return to Client
```

### 2. Chat/RAG Request Flow

```
Client Request
    ↓
FastAPI Endpoint (/api/v1/chat)
    ↓
RAGService.generate_answer()
    ↓
HybridSearchEngine.search() → Retrieve Context
    ↓
Format Context Documents
    ↓
LLM (OpenAI) Generation
    ├─→ System Prompt
    ├─→ Retrieved Context
    └─→ User Query
    ↓
Generate Answer
    ↓
Return Answer + Sources
    ↓
Return to Client
```

### 3. Indexing Flow

```
Documents (files/API)
    ↓
DocumentProcessor
    ├─→ Load from files
    ├─→ Split into chunks
    └─→ Add metadata
    ↓
HybridSearchEngine.index_documents()
    ├─→ BM25Searcher.index_documents()
    │   ├─→ Tokenize documents
    │   └─→ Build BM25 index
    │
    └─→ VectorSearcher.index_documents()
        ├─→ Generate embeddings
        └─→ Build vector index (FAISS/Pinecone)
    ↓
Save Indices to Disk
```

---

## 🧩 Component Details

### Core Components

#### 1. BM25Searcher

**Purpose**: Keyword-based search using BM25 algorithm

**Key Features**:

- Tokenization and indexing
- TF-IDF scoring with BM25
- Fast keyword matching
- Support for metadata filters

**Algorithm**:

```
BM25(q, d) = Σ IDF(qi) × (f(qi,d) × (k1+1)) / (f(qi,d) + k1 × (1-b+b×|d|/avgdl))
```

#### 2. VectorSearcher

**Purpose**: Semantic search using vector embeddings

**Key Features**:

- Sentence Transformers for embeddings
- FAISS for efficient similarity search
- Cosine similarity scoring
- Normalized embeddings

**Models**:

- Default: `sentence-transformers/all-MiniLM-L6-v2`
- Dimension: 384
- Speed: Fast inference (~50ms per query)

#### 3. Reranker

**Purpose**: Re-rank results for maximum relevance

**Key Features**:

- Cross-encoder models
- Pairwise query-document scoring
- Optional Cohere API integration
- Significant precision improvement

**Models**:

- Default: `BAAI/bge-reranker-base`
- Alternative: Cohere Re-rank API

#### 4. HybridSearchEngine

**Purpose**: Orchestrate hybrid search pipeline

**Key Features**:

- Combines BM25 and vector search
- Score normalization and fusion
- Configurable weights
- Deduplication logic

**Score Fusion**:

```
final_score = w1 × normalize(bm25_score) + w2 × normalize(vector_score)
```

---

## 🔧 Configuration System

### Environment Variables

Managed via Pydantic Settings:

- Type validation
- Default values
- Environment file support

### Configurable Parameters

**Search Weights**:

- `BM25_WEIGHT`: Keyword search importance (default: 0.3)
- `VECTOR_WEIGHT`: Semantic search importance (default: 0.7)

**Retrieval Counts**:

- `TOP_K_BM25`: BM25 results to retrieve (default: 10)
- `TOP_K_VECTOR`: Vector results to retrieve (default: 10)
- `TOP_K_RERANK`: Final results after re-ranking (default: 5)

**Models**:

- `EMBEDDING_MODEL`: Sentence transformer model
- `RERANK_MODEL`: Cross-encoder model
- `LLM_MODEL`: Language model for generation

---

## 🎯 Design Patterns

### 1. Dependency Injection

- Services injected via FastAPI's `Depends()`
- Singleton pattern for search engine
- Easy testing and mocking

### 2. Service Layer Pattern

- Business logic separated from API
- Reusable services
- Clean architecture

### 3. Factory Pattern

- Document processor creates document objects
- Search engine creates indices

### 4. Strategy Pattern

- Pluggable vector databases
- Interchangeable re-ranking strategies

---

## 🚀 Performance Considerations

### Optimization Strategies

**1. Indexing**:

- Batch document processing
- Async embedding generation
- Incremental index updates

**2. Querying**:

- Index caching in memory
- Parallel BM25 and vector search
- Query result caching

**3. Re-ranking**:

- Optional re-ranking (can disable for speed)
- Batch re-ranking
- Top-k filtering before re-ranking

### Scalability

**Vertical Scaling**:

- More RAM for index caching
- More CPU for parallel processing
- GPU for faster embeddings

**Horizontal Scaling**:

- Load balancer distribution
- Replicated read-only indices
- Shared vector database

---

## 🔒 Security Considerations

### Current Implementation

- No authentication (development mode)
- CORS enabled for all origins
- No rate limiting

### Production Recommendations

1. **Authentication**: JWT tokens, API keys
2. **Authorization**: Role-based access control
3. **Rate Limiting**: Per-user/IP limits
4. **Input Validation**: Strict Pydantic validation
5. **HTTPS**: SSL/TLS encryption
6. **Secrets Management**: Use secret managers
7. **Monitoring**: Track suspicious activity

---

## 📊 Monitoring & Observability

### Metrics to Track

- Query latency (p50, p95, p99)
- Index size and memory usage
- API endpoint throughput
- Error rates
- Cache hit rates
- Model inference time

### Logging Strategy

- Structured logging with Loguru
- Log levels: DEBUG, INFO, WARNING, ERROR
- Separate log files for errors
- Log rotation and compression

---

## 🧪 Testing Strategy

### Unit Tests

- Core search components
- Document processing
- Score calculation

### Integration Tests

- Full search pipeline
- API endpoints
- Index persistence

### Performance Tests

- Query latency benchmarks
- Index build time
- Concurrent request handling

---

## 🔮 Future Enhancements

### Potential Improvements

1. **Advanced RAG**:
   - Multi-hop reasoning
   - Query decomposition
   - Iterative retrieval

2. **Search Features**:
   - Semantic caching
   - Query expansion
   - Faceted search

3. **Scalability**:
   - Distributed indexing
   - Streaming embeddings
   - CDN for static content

4. **UI/UX**:
   - Web interface
   - Search analytics dashboard
   - Admin panel

5. **ML Improvements**:
   - Fine-tuned embeddings
   - Custom re-ranking models
   - Active learning

---

## 📚 Technology Stack

### Backend

- **Framework**: FastAPI 0.109+
- **Python**: 3.8+
- **ASGI Server**: Uvicorn

### Search & ML

- **BM25**: rank-bm25
- **Embeddings**: Sentence Transformers
- **Vector Search**: FAISS / Pinecone / Weaviate
- **Re-ranking**: Cross-Encoder / Cohere
- **LLM**: OpenAI GPT / LangChain

### Data & Storage

- **Documents**: Local filesystem / S3
- **Indices**: Pickle / FAISS / Cloud Vector DB
- **Config**: Pydantic Settings / .env

### DevOps

- **Containerization**: Docker
- **Orchestration**: Docker Compose / Kubernetes
- **CI/CD**: GitHub Actions / GitLab CI
- **Monitoring**: Prometheus / Grafana

---

## 🎓 Learning Resources

### Understanding the Architecture

1. **BM25 Algorithm**: [Wikipedia](https://en.wikipedia.org/wiki/Okapi_BM25)
2. **Vector Embeddings**: [Sentence Transformers Docs](https://www.sbert.net/)
3. **RAG Paper**: [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)
4. **FastAPI**: [Official Docs](https://fastapi.tiangolo.com/)
5. **FAISS**: [Facebook AI](https://github.com/facebookresearch/faiss)

### Related Concepts

- Information Retrieval
- Natural Language Processing
- Vector Databases
- Large Language Models
- Semantic Search
- Re-ranking Algorithms

---

## 💡 Best Practices

### Development

1. Use virtual environments
2. Follow PEP 8 style guide
3. Write docstrings
4. Add type hints
5. Write tests first (TDD)

### Production

1. Use environment variables
2. Implement proper logging
3. Add health checks
4. Monitor performance
5. Handle errors gracefully
6. Use connection pooling
7. Implement caching
8. Secure API endpoints

---

## 🤝 Contributing

When contributing to the architecture:

1. **Maintain Separation**: Keep layers separated
2. **Add Tests**: Test new components
3. **Document**: Update this file for changes
4. **Follow Patterns**: Use existing design patterns
5. **Consider Scale**: Think about production use

---

## 📞 Support

For architecture questions:

- Review component documentation
- Check API documentation
- See example implementations
- Open GitHub discussions
