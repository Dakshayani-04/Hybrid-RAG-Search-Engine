"""RAG service for generating answers using retrieved context."""
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.hybrid_search import HybridSearchEngine
from app.config import settings


class RAGService:
    """Retrieval-Augmented Generation service."""
    
    def __init__(
        self,
        search_engine: HybridSearchEngine,
        llm_model: str = None,
        temperature: float = None,
        max_tokens: int = None
    ):
        """Initialize RAG service.
        
        Args:
            search_engine: Hybrid search engine instance
            llm_model: LLM model name
            temperature: Generation temperature
            max_tokens: Maximum tokens in response
        """
        self.search_engine = search_engine
        self.llm_model = llm_model or settings.llm_model
        self.temperature = temperature or settings.temperature
        self.max_tokens = max_tokens or settings.max_tokens
        
        # Initialize LLM
        if settings.openai_api_key:
            self.llm = ChatOpenAI(
                model=self.llm_model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                openai_api_key=settings.openai_api_key
            )
            logger.info(f"RAG service initialized with model: {self.llm_model}")
        else:
            logger.warning("OpenAI API key not provided, RAG functionality will be limited")
            self.llm = None
        
        # Conversation history (simple in-memory store)
        self.conversations: Dict[str, List[Dict[str, str]]] = {}
    
    def generate_answer(
        self,
        query: str,
        top_k: int = 5,
        conversation_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        use_rerank: bool = True
    ) -> Dict[str, Any]:
        """Generate answer using RAG.
        
        Args:
            query: User query
            top_k: Number of context documents to retrieve
            conversation_id: Optional conversation ID for maintaining context
            system_prompt: Optional custom system prompt
            use_rerank: Whether to use re-ranking
            
        Returns:
            Dictionary with answer, sources, and metadata
        """
        # Validate LLM is available
        if not self.llm:
            return {
                'error': 'LLM not configured. Please set OPENAI_API_KEY',
                'query': query,
                'answer': None,
                'sources': []
            }
        
        # 1. Retrieve relevant context
        logger.info(f"RAG: Retrieving context for query: {query[:100]}...")
        results, search_metadata = self.search_engine.search(
            query=query,
            top_k=top_k,
            use_rerank=use_rerank
        )
        
        if not results:
            logger.warning("No relevant context found")
            return {
                'query': query,
                'answer': "I couldn't find any relevant information to answer your question.",
                'sources': [],
                'conversation_id': conversation_id or str(uuid.uuid4()),
                'timestamp': datetime.utcnow(),
                'model': self.llm_model
            }
        
        # 2. Prepare context
        context = self._format_context(results)
        
        # 3. Generate answer
        answer = self._generate_with_llm(
            query=query,
            context=context,
            conversation_id=conversation_id,
            system_prompt=system_prompt
        )
        
        # 4. Prepare response
        conversation_id = conversation_id or str(uuid.uuid4())
        response = {
            'query': query,
            'answer': answer,
            'sources': results,
            'conversation_id': conversation_id,
            'timestamp': datetime.utcnow(),
            'model': self.llm_model,
            'search_metadata': search_metadata
        }
        
        # 5. Store in conversation history
        self._update_conversation(conversation_id, query, answer)
        
        logger.info(f"RAG: Generated answer for query: {query[:50]}...")
        return response
    
    def _format_context(self, results: List[Dict[str, Any]]) -> str:
        """Format search results into context string.
        
        Args:
            results: Search results
            
        Returns:
            Formatted context string
        """
        context_parts = []
        for i, result in enumerate(results, 1):
            content = result['content']
            metadata = result.get('metadata', {})
            source = metadata.get('source', 'Unknown')
            
            context_parts.append(
                f"[Document {i}] (Source: {source})\n{content}\n"
            )
        
        return "\n".join(context_parts)
    
    def _generate_with_llm(
        self,
        query: str,
        context: str,
        conversation_id: Optional[str] = None,
        system_prompt: Optional[str] = None
    ) -> str:
        """Generate answer using LLM.
        
        Args:
            query: User query
            context: Retrieved context
            conversation_id: Optional conversation ID
            system_prompt: Optional custom system prompt
            
        Returns:
            Generated answer
        """
        # Default system prompt
        if not system_prompt:
            system_prompt = """You are a helpful AI assistant. Your task is to answer questions based on the provided context.

Instructions:
1. Use ONLY the information from the provided context to answer the question
2. If the context doesn't contain enough information, say so honestly
3. Be concise and precise in your answers
4. Cite the document number when referencing specific information
5. If multiple documents provide relevant information, synthesize them coherently
"""
        
        # Build conversation history
        messages = [SystemMessage(content=system_prompt)]
        
        if conversation_id and conversation_id in self.conversations:
            for msg in self.conversations[conversation_id][-3:]:  # Last 3 exchanges
                messages.append(HumanMessage(content=msg['query']))
                messages.append(SystemMessage(content=msg['answer']))
        
        # Add current query with context
        user_message = f"""Context:
{context}

Question: {query}

Please provide a comprehensive answer based on the context above."""
        
        messages.append(HumanMessage(content=user_message))
        
        try:
            # Generate response
            response = self.llm.invoke(messages)
            answer = response.content.strip()
            return answer
        except Exception as e:
            logger.error(f"Error generating answer with LLM: {e}")
            return f"Error generating answer: {str(e)}"
    
    def _update_conversation(
        self,
        conversation_id: str,
        query: str,
        answer: str
    ) -> None:
        """Update conversation history.
        
        Args:
            conversation_id: Conversation ID
            query: User query
            answer: Generated answer
        """
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []
        
        self.conversations[conversation_id].append({
            'query': query,
            'answer': answer,
            'timestamp': datetime.utcnow().isoformat()
        })
        
        # Keep only last 10 exchanges per conversation
        if len(self.conversations[conversation_id]) > 10:
            self.conversations[conversation_id] = self.conversations[conversation_id][-10:]
    
    def get_conversation_history(
        self,
        conversation_id: str
    ) -> List[Dict[str, str]]:
        """Get conversation history.
        
        Args:
            conversation_id: Conversation ID
            
        Returns:
            List of conversation exchanges
        """
        return self.conversations.get(conversation_id, [])
    
    def clear_conversation(self, conversation_id: str) -> None:
        """Clear conversation history.
        
        Args:
            conversation_id: Conversation ID
        """
        if conversation_id in self.conversations:
            del self.conversations[conversation_id]
            logger.info(f"Cleared conversation: {conversation_id}")
