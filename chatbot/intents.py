"""
chatbot/intents.py
------------------
Intent recognition and routing module for CareerCompass.

Purpose:
    Classifies incoming student queries (in English or Roman Urdu) into
    actionable counselling intents using `data/intents.json`.

Planned Responsibilities:
    - Loading intent definitions, sample utterances, and response templates
      from `data/intents.json`.
    - Training/running a lightweight intent classifier (e.g., TF-IDF +
      scikit-learn classifier) combined with fuzzy fallback matching.
    - Detecting intents such as greeting, career exploration, career match
      quiz, skill-gap analysis, roadmap request, career comparison, Pakistan-
      specific higher studies/certifications, mock interview, and out-of-scope
      fallback.
"""
