# Deployment Guide

## 🚀 Production Deployment

This guide covers deploying the Hybrid RAG Search Engine to production.

## Prerequisites

- Python 3.8+
- Virtual environment
- API keys (OpenAI, Cohere, Pinecone/Weaviate)
- Production server or cloud platform

---

## Deployment Options

### Option 1: Docker Deployment (Recommended)

#### 1. Create Dockerfile

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create directories
RUN mkdir -p data/documents data/index logs

# Expose port
EXPOSE 8000

# Run application
CMD ["python", "main.py"]
```

#### 2. Create docker-compose.yml

```yaml
version: "3.8"

services:
  hybrid-rag:
    build: .
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - COHERE_API_KEY=${COHERE_API_KEY}
      - PINECONE_API_KEY=${PINECONE_API_KEY}
      - PINECONE_ENVIRONMENT=${PINECONE_ENVIRONMENT}
      - HOST=0.0.0.0
      - PORT=8000
      - RELOAD=false
      - LOG_LEVEL=info
    volumes:
      - ./data:/app/data
      - ./logs:/app/logs
    restart: unless-stopped
```

#### 3. Deploy

```bash
# Build and run
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

---

### Option 2: Cloud Platform Deployment

#### AWS EC2

1. **Launch EC2 Instance:**
   - AMI: Ubuntu 22.04 LTS
   - Instance type: t3.large (minimum)
   - Storage: 30GB+

2. **Setup:**

```bash
# Connect to instance
ssh -i your-key.pem ubuntu@your-instance-ip

# Install dependencies
sudo apt update
sudo apt install python3-pip python3-venv nginx -y

# Clone repository
git clone <your-repo-url>
cd hybrid-rag-search-engine

# Create virtual environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Configure environment
cp .env.example .env
nano .env  # Add API keys

# Index documents
python scripts/index_documents.py --data-dir data/documents
```

3. **Setup Systemd Service:**

Create `/etc/systemd/system/hybrid-rag.service`:

```ini
[Unit]
Description=Hybrid RAG Search Engine
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/hybrid-rag-search-engine
Environment="PATH=/home/ubuntu/hybrid-rag-search-engine/venv/bin"
ExecStart=/home/ubuntu/hybrid-rag-search-engine/venv/bin/python main.py
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
# Enable and start service
sudo systemctl enable hybrid-rag
sudo systemctl start hybrid-rag
sudo systemctl status hybrid-rag
```

4. **Configure Nginx:**

Create `/etc/nginx/sites-available/hybrid-rag`:

```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}
```

```bash
# Enable site
sudo ln -s /etc/nginx/sites-available/hybrid-rag /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx
```

---

#### Google Cloud Platform (GCP)

1. **Create VM Instance:**

```bash
gcloud compute instances create hybrid-rag \
  --machine-type=n1-standard-2 \
  --image-family=ubuntu-2204-lts \
  --image-project=ubuntu-os-cloud \
  --boot-disk-size=30GB
```

2. Follow EC2 setup steps above

---

#### Heroku

1. **Create `Procfile`:**

```
web: python main.py
```

2. **Create `runtime.txt`:**

```
python-3.10.12
```

3. **Deploy:**

```bash
heroku create your-app-name
heroku config:set OPENAI_API_KEY=your-key
heroku config:set COHERE_API_KEY=your-key
git push heroku main
```

---

### Option 3: Kubernetes Deployment

#### 1. Create `deployment.yaml`

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: hybrid-rag
spec:
  replicas: 3
  selector:
    matchLabels:
      app: hybrid-rag
  template:
    metadata:
      labels:
        app: hybrid-rag
    spec:
      containers:
        - name: hybrid-rag
          image: your-registry/hybrid-rag:latest
          ports:
            - containerPort: 8000
          env:
            - name: OPENAI_API_KEY
              valueFrom:
                secretKeyRef:
                  name: api-keys
                  key: openai-key
            - name: COHERE_API_KEY
              valueFrom:
                secretKeyRef:
                  name: api-keys
                  key: cohere-key
          resources:
            requests:
              memory: "2Gi"
              cpu: "1"
            limits:
              memory: "4Gi"
              cpu: "2"
---
apiVersion: v1
kind: Service
metadata:
  name: hybrid-rag-service
spec:
  selector:
    app: hybrid-rag
  ports:
    - port: 80
      targetPort: 8000
  type: LoadBalancer
```

#### 2. Deploy

```bash
# Create secrets
kubectl create secret generic api-keys \
  --from-literal=openai-key=your-openai-key \
  --from-literal=cohere-key=your-cohere-key

# Deploy
kubectl apply -f deployment.yaml

# Check status
kubectl get pods
kubectl get services
```

---

## Production Configuration

### 1. Environment Variables

```ini
# Production settings
RELOAD=false
LOG_LEVEL=warning
HOST=0.0.0.0
PORT=8000

# API Keys
OPENAI_API_KEY=your-production-key
COHERE_API_KEY=your-production-key
PINECONE_API_KEY=your-production-key

# Use production vector DB
VECTOR_DB_PROVIDER=pinecone

# Optimize for production
TOP_K_BM25=10
TOP_K_VECTOR=10
TOP_K_RERANK=5
```

### 2. Security Best Practices

1. **Use HTTPS:**
   - Configure SSL/TLS certificates
   - Use Let's Encrypt for free certificates

2. **Add Authentication:**

```python
# Add to app/main.py
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer()

@app.post("/api/v1/search")
async def search(
    request: SearchRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security)
):
    # Validate token
    if not validate_token(credentials.credentials):
        raise HTTPException(status_code=401, detail="Invalid token")
    # ... rest of endpoint
```

3. **Rate Limiting:**

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/api/v1/search")
@limiter.limit("10/minute")
async def search(request: Request, search_request: SearchRequest):
    # ... endpoint code
```

4. **CORS Configuration:**

```python
# Restrict CORS in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-frontend.com"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
```

### 3. Performance Optimization

1. **Use Production Vector DB:**
   - Pinecone, Weaviate, or Milvus
   - Better scalability than local storage

2. **Enable Caching:**

```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def cached_search(query: str, top_k: int):
    # Cache frequent queries
    pass
```

3. **Use Gunicorn:**

```bash
pip install gunicorn

# Run with multiple workers
gunicorn app.main:app -w 4 -k uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --access-logfile logs/access.log \
  --error-logfile logs/error.log
```

4. **Database Connection Pooling:**
   - Use connection pools for vector DBs
   - Implement proper connection management

### 4. Monitoring

1. **Logging:**

```python
# Configure production logging
setup_logging(
    log_level="WARNING",
    log_file="logs/hybrid-rag.log"
)
```

2. **Metrics:**

```python
# Add Prometheus metrics
from prometheus_fastapi_instrumentator import Instrumentator

Instrumentator().instrument(app).expose(app)
```

3. **Health Checks:**
   - Monitor /health endpoint
   - Set up alerts for failures

4. **APM Tools:**
   - New Relic
   - DataDog
   - Sentry for error tracking

---

## Scaling Strategies

### Horizontal Scaling

1. **Load Balancer:**
   - Use Nginx, HAProxy, or cloud load balancer
   - Distribute traffic across multiple instances

2. **Database Replication:**
   - Replicate vector indices across instances
   - Use shared storage (S3, NFS)

### Vertical Scaling

1. **Increase Resources:**
   - More RAM for caching
   - More CPU for processing
   - GPU for faster embeddings

2. **Optimize Models:**
   - Use quantized models
   - Batch processing
   - Async operations

---

## Backup and Recovery

### 1. Backup Indices

```bash
# Backup script
#!/bin/bash
DATE=$(date +%Y%m%d)
tar -czf backups/indices-$DATE.tar.gz data/index/
```

### 2. Automated Backups

```bash
# Cron job (every day at 2 AM)
0 2 * * * /path/to/backup-script.sh
```

### 3. Disaster Recovery

1. Store backups in cloud storage (S3, GCS)
2. Document recovery procedures
3. Test recovery regularly

---

## Maintenance

### Regular Tasks

1. **Monitor Logs:**

```bash
tail -f logs/hybrid-rag.log
```

2. **Update Dependencies:**

```bash
pip list --outdated
pip install --upgrade package-name
```

3. **Reindex Documents:**

```bash
python scripts/index_documents.py --data-dir data/documents
```

4. **Clear Old Logs:**

```bash
find logs/ -name "*.log" -mtime +30 -delete
```

---

## Troubleshooting

### High Memory Usage

- Reduce batch sizes
- Use smaller models
- Enable memory limits in Docker

### Slow Queries

- Check index statistics
- Enable query caching
- Optimize top_k values

### Connection Timeouts

- Increase timeout values
- Check network connectivity
- Monitor API rate limits

---

## Support

For issues and questions:

- Check logs in `logs/` directory
- Review [README.md](README.md)
- Open GitHub issue
- Contact support team
