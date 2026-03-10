"""Example API usage script."""
import requests
import json


# Configuration
BASE_URL = "http://localhost:8000"
API_URL = f"{BASE_URL}/api/v1"


def test_health():
    """Test health endpoint."""
    print("\n" + "=" * 60)
    print("Testing Health Endpoint")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_search(query: str):
    """Test search endpoint."""
    print("\n" + "=" * 60)
    print(f"Testing Search: {query}")
    print("=" * 60)
    
    payload = {
        "query": query,
        "top_k": 5,
        "use_rerank": True
    }
    
    response = requests.post(f"{API_URL}/search", json=payload)
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"\nFound {data['total_results']} results")
        print(f"Processing time: {data['processing_time_ms']:.2f}ms")
        print(f"BM25 results: {data['bm25_count']}")
        print(f"Vector results: {data['vector_count']}")
        print(f"Re-ranked: {data['reranked']}")
        
        for i, result in enumerate(data['results'][:3], 1):
            print(f"\n[Result {i}] Score: {result['score']:.4f}")
            print(f"Content: {result['content'][:150]}...")
    else:
        print(f"Error: {response.text}")


def test_chat(query: str):
    """Test chat endpoint."""
    print("\n" + "=" * 60)
    print(f"Testing Chat: {query}")
    print("=" * 60)
    
    payload = {
        "query": query,
        "top_k": 5,
        "stream": False
    }
    
    response = requests.post(f"{API_URL}/chat", json=payload)
    print(f"Status: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"\nAnswer:")
        print(data['answer'])
        print(f"\nSources: {len(data['sources'])} documents")
        print(f"Model: {data['model']}")
    else:
        print(f"Error: {response.text}")


def test_index():
    """Test indexing endpoint."""
    print("\n" + "=" * 60)
    print("Testing Index Endpoint")
    print("=" * 60)
    
    documents = [
        {
            "content": "Python is a high-level programming language known for its simplicity and readability.",
            "metadata": {"source": "example1.txt", "category": "programming"}
        },
        {
            "content": "Machine learning is a subset of AI that enables systems to learn from data.",
            "metadata": {"source": "example2.txt", "category": "ai"}
        }
    ]
    
    payload = {
        "documents": documents,
        "batch_size": 100
    }
    
    response = requests.post(f"{API_URL}/index", json=payload)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


def test_stats():
    """Test stats endpoint."""
    print("\n" + "=" * 60)
    print("Testing Stats Endpoint")
    print("=" * 60)
    
    response = requests.get(f"{API_URL}/stats")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")


if __name__ == "__main__":
    print("Hybrid RAG Search Engine - API Test Suite")
    print("=" * 60)
    print("Make sure the server is running: python main.py")
    print("=" * 60)
    
    try:
        # Test health
        test_health()
        
        # Test stats
        test_stats()
        
        # Test search
        test_search("What is machine learning?")
        test_search("Explain neural networks")
        
        # Test chat
        test_chat("What are the types of machine learning?")
        test_chat("How do transformers work in NLP?")
        
        print("\n" + "=" * 60)
        print("All tests completed!")
        print("=" * 60)
    
    except requests.exceptions.ConnectionError:
        print("\nError: Could not connect to server")
        print("Please make sure the server is running: python main.py")
    except Exception as e:
        print(f"\nError: {e}")
