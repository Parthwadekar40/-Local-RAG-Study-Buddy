"""Local RAG Study Buddy — a 100% local, zero-API-key document Q&A assistant.

Package layout:
    src.config   – environment / settings
    src.db       – PostgreSQL + pgvector data access
    src.ingest   – PDF extraction, chunking, embedding, storage
    src.rag      – retrieval + Ollama generation with source grounding
"""
