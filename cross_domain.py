"""
Cross-Domain Reasoning Demo
Demonstrates the multi-document cross-domain analysis capabilities
"""

import os
import json
from cross_domain_reasoning import CrossDomainReasoningSystem

def create_demo_documents():
    """Create sample documents for cross-domain analysis"""
    
    # Application A: Healthcare AI
    app_a_docs = [
        {
            "filename": "healthcare_ai_diagnosis.pdf",
            "content": """
            Healthcare AI Diagnosis System
            
            This paper presents an AI-powered diagnostic system for medical imaging analysis.
            The system uses deep learning algorithms to analyze X-rays, CT scans, and MRIs.
            Key features include:
            - Convolutional Neural Networks (CNNs) for image analysis
            - Transfer learning from pre-trained models
            - Real-time diagnosis with 95% accuracy
            - Integration with electronic health records
            - Automated report generation
            
            The system processes medical images and provides diagnostic suggestions
            to healthcare professionals, reducing diagnosis time by 60%.
            Clinical trials showed significant improvement in early disease detection.
            The AI system can identify patterns invisible to human eyes.
            """
        },
        {
            "filename": "patient_monitoring_ai.pdf", 
            "content": """
            AI-Powered Patient Monitoring
            
            This research describes an intelligent patient monitoring system using IoT sensors
            and machine learning algorithms. The system continuously monitors vital signs
            and predicts potential health complications.
            
            Technical components:
            - IoT sensor networks for data collection
            - Machine learning models for pattern recognition
            - Real-time alert system for critical conditions
            - Predictive analytics for health trends
            - Integration with hospital management systems
            
            The system uses anomaly detection algorithms to identify unusual patterns
            in patient data. It can predict sepsis onset 4 hours earlier than traditional methods.
            Machine learning models achieve 92% accuracy in predicting patient deterioration.
            """
        }
    ]
    
    # Application B: Financial Technology
    app_b_docs = [
        {
            "filename": "fintech_risk_assessment.pdf",
            "content": """
            AI-Driven Financial Risk Assessment
            
            This paper presents an AI system for automated financial risk assessment
            using machine learning and big data analytics. The system analyzes
            customer behavior patterns to assess creditworthiness and fraud risk.
            
            Key technologies:
            - Machine learning algorithms for pattern recognition
            - Real-time data processing and analysis
            - Automated decision-making systems
            - Integration with banking systems
            - Predictive analytics for risk modeling
            
            The system processes transaction data, social media activity, and
            financial history to generate risk scores. It can detect fraudulent
            transactions with 98% accuracy. Machine learning models identify
            patterns invisible to traditional rule-based systems.
            """
        },
        {
            "filename": "algorithmic_trading_ai.pdf",
            "content": """
            Algorithmic Trading with AI
            
            This research describes an AI-powered algorithmic trading system
            that uses machine learning to make investment decisions. The system
            analyzes market data, news sentiment, and economic indicators.
            
            Technical architecture:
            - Deep learning models for market prediction
            - Natural language processing for news analysis
            - Real-time data processing and decision making
            - Risk management algorithms
            - Automated portfolio optimization
            
            The system uses neural networks to identify market patterns and
            predict price movements. It processes vast amounts of data in real-time
            to make trading decisions. AI algorithms achieve 15% better returns
            compared to traditional trading strategies.
            """
        }
    ]
    
    return app_a_docs, app_b_docs

def demo_cross_domain_analysis():
    """Demonstrate cross-domain analysis capabilities"""
    print("🌐 Cross-Domain Multi-Document Reasoning Demo")
    print("=" * 60)
    
    # Initialize system (using demo keys)
    pinecone_key = "pcsk_4nHihm_UkNLaDqdTHvMWFSNzUZQdq4JQMdAPVszp54Gf1PtLK2ZtX8hK8GY8gqCMygMZcY"
    openai_key = "sk-demo"  # You'll need a real OpenAI key
    gemini_key = "AIzaSyC8Ze3ePYajFo2eQVZBCIXhKXTIGsyFo-0"
    
    print("1. Initializing Cross-Domain Reasoning System...")
    system = CrossDomainReasoningSystem(pinecone_key, openai_key, gemini_key)
    
    if not system.index:
        print("❌ Cross-domain system not initialized. Check your API keys.")
        return
    
    print("✅ Cross-domain system initialized successfully!")
    
    # Create demo documents
    print("\n2. Creating demo documents...")
    app_a_docs, app_b_docs = create_demo_documents()
    
    print(f"   Application A: {len(app_a_docs)} documents (Healthcare AI)")
    print(f"   Application B: {len(app_b_docs)} documents (Financial Technology)")
    
    # Process documents
    print("\n3. Processing documents...")
    total_chunks = 0
    
    # Process Application A
    for doc in app_a_docs:
        print(f"   Processing {doc['filename']} (App A)...")
        chunks = system.chunk_text(doc['content'])
        num_chunks = system.embed_and_store(chunks, "A", doc['filename'], total_chunks)
        total_chunks += num_chunks
        print(f"   ✅ Stored {num_chunks} chunks")
    
    # Process Application B
    for doc in app_b_docs:
        print(f"   Processing {doc['filename']} (App B)...")
        chunks = system.chunk_text(doc['content'])
        num_chunks = system.embed_and_store(chunks, "B", doc['filename'], total_chunks)
        total_chunks += num_chunks
        print(f"   ✅ Stored {num_chunks} chunks")
    
    print(f"\n✅ Total: {total_chunks} chunks processed")
    
    # Demo queries
    print("\n4. Cross-Domain Analysis Queries:")
    
    queries = [
        "What are the common AI concepts between healthcare and finance applications?",
        "How can machine learning patterns from healthcare be applied to financial services?",
        "What technical synergies exist between medical diagnosis and risk assessment?",
        "Identify shared methodologies and suggest cross-industry applications"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n   Query {i}: '{query}'")
        
        # Retrieve contexts
        app_a_contexts, app_b_contexts = system.retrieve_contexts(query, top_k=3)
        
        print(f"   Found {len(app_a_contexts)} contexts from App A, {len(app_b_contexts)} from App B")
        
        if app_a_contexts or app_b_contexts:
            # Analyze with Gemini
            analysis = system.analyze_with_gemini(app_a_contexts, app_b_contexts, query)
            
            if "error" not in analysis:
                print("   ✅ Analysis completed successfully!")
                
                # Show summary
                summary = analysis.get("summary", "No summary available")
                print(f"   Summary: {summary[:200]}...")
                
                # Show common concepts
                if "common_concepts" in analysis:
                    print(f"   Common Concepts: {len(analysis['common_concepts'])} identified")
                
                # Show cross-industry applications
                if "cross_industry_applications" in analysis:
                    print(f"   Cross-Industry Applications: {len(analysis['cross_industry_applications'])} suggested")
                
                # Show confidence
                confidence = analysis.get("confidence_score", 0)
                print(f"   Confidence: {confidence:.1%}")
            else:
                print(f"   ❌ Analysis failed: {analysis.get('error', 'Unknown error')}")
        else:
            print("   No relevant contexts found")
    
    # Index statistics
    print("\n5. Index Statistics:")
    stats = system.get_index_stats()
    app_stats = system.get_app_statistics()
    
    print(f"   Total Vectors: {stats.get('total_vectors', 0)}")
    print(f"   App A Documents: {app_stats.get('app_a', 0)}")
    print(f"   App B Documents: {app_stats.get('app_b', 0)}")
    print(f"   Index Fullness: {stats.get('index_fullness', 0):.2%}")
    
    print("\n🎉 Cross-Domain Analysis Demo Completed!")
    print("\n📚 How to use in the app:")
    print("1. Go to '🌐 Cross-Domain Multi-Document Reasoning' section")
    print("2. Upload PDFs for Application A and Application B")
    print("3. Click 'Process Documents for Cross-Domain Analysis'")
    print("4. Ask questions about patterns and cross-industry applications")
    print("5. Get AI-powered insights with Gemini analysis")

if __name__ == "__main__":
    demo_cross_domain_analysis()