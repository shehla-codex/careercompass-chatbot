"""
chatbot/nlp.py
--------------
Bilingual Natural Language Processing (NLP) module for English and Roman Urdu.

Purpose:
    Preprocesses and normalizes student messages before intent classification
    and career matching so CareerCompass understands mixed English and Roman
    Urdu queries accurately.

Planned Responsibilities:
    - Lowercasing, punctuation cleanup, and tokenization.
    - Roman Urdu spelling normalization and variant mapping (e.g., mapping
      common transliteration variations such as "kya/kia", "karna/krna",
      "mujhe/mjhe" to canonical tokens).
    - Bilingual stopword filtering and keyword extraction.
    - Fuzzy token matching helpers (using `rapidfuzz`) and text vectorization
      utilities (using `scikit-learn`) shared across the chatbot pipeline.
"""
