"""
chatbot/matcher.py
------------------
Career matching, skill-gap analysis, and career comparison engine.

Purpose:
    Evaluates a student's interests, academic background, strengths, and
    current skills against the 10 supported fields stored in `data/careers.json`.

Supported Fields:
    1. Computer Science / IT / AI
    2. Electrical Engineering
    3. Mechanical Engineering
    4. Civil Engineering
    5. Business & Management
    6. Accounting & Finance
    7. Medical & Pharmacy
    8. Media & Design
    9. Law
    10. Psychology & Education

Planned Responsibilities:
    - Scoring and ranking career matches from quiz responses or free-text
      descriptions using cosine similarity and fuzzy keyword matching.
    - Performing skill-gap analysis by comparing a student's existing skills
      against target field requirements.
    - Generating structured side-by-side comparisons between any two fields
      (eligibility, scope in Pakistan, key skills, degrees, and career paths).
"""
