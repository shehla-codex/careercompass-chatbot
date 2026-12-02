"""
chatbot/memory.py
-----------------
Conversation memory and student profile state manager.

Purpose:
    Maintains multi-turn conversational context and stores the student's
    evolving profile throughout a counselling session.

Planned Responsibilities:
    - Tracking chat history, active conversation mode (general chat, quiz,
      mock interview, or comparison), and last referenced career field(s).
    - Storing extracted student attributes such as education level (Matric,
      FSc/A-Levels, Bachelor's), preferred language (English/Roman Urdu),
      stated interests, and current skills.
    - Providing clean state reset and serialization helpers compatible with
      Streamlit's `st.session_state`.
"""
