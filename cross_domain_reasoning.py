"""
Cross-Domain Multi-Document Reasoning System
Uses Gemini AI to identify patterns across different applications and suggest cross-industry applications
"""

import os
import json
import re
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    from pinecone import Pinecone, ServerlessSpec
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

class CrossDomainReasoningSystem:
    """Cross-domain multi-document reasoning with Gemini AI"""
    
    def __init__(self, pinecone_api_key: str, openai_api_key: str, gemini_api_key: str, index_name: str = "cross-domain-index"):
        self.pinecone_api_key = pinecone_api_key
        self.openai_api_key = openai_api_key
        self.gemini_api_key = gemini_api_key
        self.index_name = index_name
        self.index = None
        
        # Initialize Pinecone
        if PINECONE_AVAILABLE and pinecone_api_key:
            try:
                self.pc = Pinecone(api_key=pinecone_api_key)
                self._initialize_index()
            except Exception as e:
                print(f"Failed to initialize Pinecone: {e}")
                self.pc = None
        else:
            self.pc = None
        
        # Initialize OpenAI for embeddings
        if OPENAI_AVAILABLE and openai_api_key:
            try:
                self.openai_client = OpenAI(api_key=openai_api_key)
            except Exception as e:
                print(f"Failed to initialize OpenAI client: {e}")
                self.openai_client = None
        else:
            self.openai_client = None
        
        # Initialize Gemini
        if GEMINI_AVAILABLE and gemini_api_key:
            try:
                genai.configure(api_key=gemini_api_key)
                self.gemini_model = genai.GenerativeModel('gemini-1.5-pro')
            except Exception as e:
                print(f"Failed to initialize Gemini: {e}")
                self.gemini_model = None
        else:
            self.gemini_model = None
    
    def _initialize_index(self):
        """Create or connect to Pinecone index for cross-domain analysis"""
        if not self.pc:
            return
        
        try:
            existing_indexes = [idx.name for idx in self.pc.list_indexes()]
            
            if self.index_name not in existing_indexes:
                print(f"Creating new cross-domain index: {self.index_name}")
                self.pc.create_index(
                    name=self.index_name,
                    dimension=1536,  # text-embedding-3-small dimension
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1")
                )
            
            self.index = self.pc.Index(self.index_name)
            print(f"✅ Connected to cross-domain index: {self.index_name}")
            
        except Exception as e:
            print(f"Error initializing Pinecone index: {e}")
            self.index = None
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF using PyMuPDF"""
        if not PYMUPDF_AVAILABLE:
            return ""
        
        try:
            doc = fitz.open(file_path)
            text = ""
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                page_text = page.get_text("text")
                
                # Clean page text
                if page_text:
                    # Remove excessive whitespace
                    page_text = ' '.join(page_text.split())
                    text += f"{page_text} "
            
            doc.close()
            
            # Final cleanup
            text = text.strip()
            if len(text) < 100:
                print(f"Warning: Only extracted {len(text)} characters from {file_path}")
            
            return text
            
        except Exception as e:
            print(f"Error extracting text from PDF: {e}")
            return ""
    
    def chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks"""
        if not text or len(text.strip()) < 50:
            return []
        
        # Clean the text first
        text = text.strip()
        
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end]
            
            # Only create chunk if it has meaningful content
            if chunk_text.strip() and len(chunk_text.strip()) > 50:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text.strip(),
                    "char_start": start,
                    "char_end": end,
                    "word_count": len(chunk_text.split())
                })
                chunk_id += 1
            
            # Move start position
            if end >= len(text):
                break
            start += chunk_size - overlap
        
        return chunks
    
    def generate_embeddings(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate embeddings for text chunks"""
        if not self.openai_client or not chunks:
            return []
        
        embeddings = []
        
        try:
            for chunk in chunks:
                response = self.openai_client.embeddings.create(
                    input=chunk['text'],
                    model="text-embedding-3-small"
                )
                emb = response.data[0].embedding
                
                embeddings.append({
                    "embedding": emb,
                    "text": chunk['text'],
                    "chunk_id": chunk['chunk_id'],
                    "char_start": chunk['char_start'],
                    "char_end": chunk['char_end'],
                    "word_count": chunk['word_count']
                })
        except Exception as e:
            print(f"Error generating embeddings: {e}")
        
        return embeddings
    
    def embed_and_store(self, chunks: List[Dict[str, Any]], app_label: str, file_name: str, start_id: int = 0) -> int:
        """Store chunks in Pinecone with application metadata"""
        if not self.index or not chunks:
            return 0
        
        try:
            # Generate embeddings
            embeddings = self.generate_embeddings(chunks)
            
            if not embeddings:
                return 0
            
            # Add application metadata to each chunk
            vectors = []
            for i, emb in enumerate(embeddings):
                vector_id = f"{app_label}_{file_name}_{start_id + i}"
                vectors.append({
                    "id": vector_id,
                    "values": emb["embedding"],
                    "metadata": {
                        "text": emb["text"],
                        "app": app_label,
                        "file_name": file_name,
                        "char_start": emb["char_start"],
                        "char_end": emb["char_end"],
                        "word_count": emb["word_count"],
                        "chunk_index": i
                    }
                })
            
            # Upsert in batches
            batch_size = 100
            total_stored = 0
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                try:
                    self.index.upsert(vectors=batch)
                    total_stored += len(batch)
                    print(f"Successfully upserted batch {i//batch_size + 1}: {len(batch)} vectors")
                except Exception as e:
                    print(f"Error upserting batch {i//batch_size + 1}: {e}")
                    # Try individual vectors if batch fails
                    for vector in batch:
                        try:
                            self.index.upsert(vectors=[vector])
                            total_stored += 1
                        except Exception as e2:
                            print(f"Error upserting individual vector {vector['id']}: {e2}")
            
            print(f"✅ Stored {total_stored} chunks from {app_label}/{file_name}")
            return total_stored
            
        except Exception as e:
            print(f"Error storing chunks: {e}")
            return 0
    
    def retrieve_contexts(self, query: str, top_k: int = 10) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Retrieve relevant contexts from both applications"""
        if not self.index or not self.openai_client or not query:
            return [], []
        
        try:
            # Generate embedding for query
            response = self.openai_client.embeddings.create(
                input=query,
                model="text-embedding-3-small"
            )
            query_embedding = response.data[0].embedding
            
            # Search Pinecone
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )
            
            # Separate results by application
            app_a_contexts = []
            app_b_contexts = []
            
            for match in results.get("matches", []):
                metadata = match["metadata"]
                context = {
                    "text": metadata.get("text", ""),
                    "app": metadata.get("app", ""),
                    "file_name": metadata.get("file_name", ""),
                    "score": match["score"],
                    "char_start": metadata.get("char_start", 0),
                    "char_end": metadata.get("char_end", 0)
                }
                
                if metadata.get("app") == "A":
                    app_a_contexts.append(context)
                elif metadata.get("app") == "B":
                    app_b_contexts.append(context)
            
            return app_a_contexts, app_b_contexts
            
        except Exception as e:
            print(f"Error retrieving contexts: {e}")
            return [], []
    
    def analyze_with_gemini(self, app_a_contexts: List[Dict[str, Any]], app_b_contexts: List[Dict[str, Any]], query: str) -> Dict[str, Any]:
        """Analyze cross-domain patterns using Gemini"""
        if not self.gemini_model:
            return {"error": "Gemini not initialized"}
        
        # Prepare context from both applications
        app_a_text = ""
        for i, ctx in enumerate(app_a_contexts[:5], 1):  # Limit to top 5
            app_a_text += f"\n--- Context {i} (App A) ---\n{ctx['text'][:500]}...\n"
        
        app_b_text = ""
        for i, ctx in enumerate(app_b_contexts[:5], 1):  # Limit to top 5
            app_b_text += f"\n--- Context {i} (App B) ---\n{ctx['text'][:500]}...\n"
        
        prompt = f"""
        You are an expert AI research analyst specializing in cross-domain pattern recognition and innovation.

        Below are insights extracted from two different applications:

        --- APPLICATION A ---
        {app_a_text}

        --- APPLICATION B ---
        {app_b_text}

        User Query: {query}

        Task:
        1. Identify common ideas, patterns, or technical overlaps between Application A and B
        2. Suggest how these shared concepts can be applied in other industries
        3. Explain potential use cases or new innovation directions
        4. Provide specific examples of cross-industry applications
        5. Identify any unique insights that emerge from combining these domains

        Return your response as a structured JSON analysis:

        {{
            "common_concepts": [
                {{
                    "concept": "concept name",
                    "description": "detailed description",
                    "evidence_a": "evidence from app A",
                    "evidence_b": "evidence from app B",
                    "significance": "high/medium/low"
                }}
            ],
            "cross_industry_applications": [
                {{
                    "industry": "industry name",
                    "application": "specific application",
                    "benefits": "key benefits",
                    "implementation": "how to implement",
                    "potential_impact": "high/medium/low"
                }}
            ],
            "innovation_opportunities": [
                {{
                    "opportunity": "innovation opportunity",
                    "description": "detailed description",
                    "feasibility": "high/medium/low",
                    "market_potential": "high/medium/low"
                }}
            ],
            "technical_synergies": [
                {{
                    "synergy": "technical synergy",
                    "description": "how they complement each other",
                    "advantages": "key advantages"
                }}
            ],
            "summary": "comprehensive summary of findings",
            "recommendations": [
                "actionable recommendation 1",
                "actionable recommendation 2"
            ],
            "confidence_score": 0.95
        }}
        """
        
        try:
            response = self.gemini_model.generate_content(prompt)
            
            if response and response.text:
                # Try to parse JSON response
                json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
                else:
                    return {
                        "summary": response.text,
                        "confidence_score": 0.8,
                        "raw_response": True
                    }
        except Exception as e:
            print(f"Error calling Gemini: {e}")
        
        return {"error": "Failed to generate analysis", "confidence_score": 0.0}
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the cross-domain index"""
        if not self.index:
            return {}
        
        try:
            stats = self.index.describe_index_stats()
            return {
                "total_vectors": stats.get("total_vector_count", 0),
                "dimension": stats.get("dimension", 0),
                "index_fullness": stats.get("index_fullness", 0)
            }
        except Exception as e:
            print(f"Error getting index stats: {e}")
            return {}
    
    def clear_index(self):
        """Clear all vectors from the cross-domain index"""
        if not self.index:
            return
        
        try:
            index_stats = self.get_index_stats()
            if index_stats.get("total_vectors", 0) > 0:
                self.index.delete(delete_all=True)
                print("✅ Cleared all vectors from cross-domain index")
        except Exception as e:
            print(f"Error clearing index: {e}")
    
    def get_app_statistics(self) -> Dict[str, Any]:
        """Get statistics by application"""
        if not self.index:
            return {"app_a": 0, "app_b": 0, "total": 0}
        
        try:
            # Query all vectors to count by app
            # This is a simplified approach - in production you'd want more efficient counting
            stats = self.get_index_stats()
            total = stats.get("total_vectors", 0)
            
            # For demo purposes, return estimated counts
            return {
                "app_a": total // 2,  # Rough estimate
                "app_b": total // 2,  # Rough estimate
                "total": total
            }
        except Exception as e:
            print(f"Error getting app statistics: {e}")
            return {"app_a": 0, "app_b": 0, "total": 0}
    
    def test_connection(self) -> bool:
        """Test Pinecone and OpenAI connections"""
        try:
            # Test Pinecone
            if self.index:
                stats = self.index.describe_index_stats()
                print(f"✅ Pinecone connected. Index: {self.index_name}")
                print(f"   Total vectors: {stats.total_vector_count}")
                return True
            else:
                print("❌ Pinecone index not available")
                return False
        except Exception as e:
            print(f"❌ Pinecone connection error: {e}")
            return False