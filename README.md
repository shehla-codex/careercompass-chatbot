# CareerCompass: An AI-Based Career Guidance Chatbot for Pakistani Students

**Course:** CS-280 Artificial Intelligence (Project-Based Learning)  
**Topic:** Interactive AI Chatbot Development: career guidance in English and Roman Urdu  

| Author | Registration No. |
|---|---|
| Shehla Bibi | F25608069 |
| Manhal Fida | F25608057 |

**Live demo:** https://careercompass-chatbot-ddycodtachycaankrtec8f.streamlit.app/

---

## 1. What is CareerCompass?

CareerCompass is a Python and Streamlit chatbot that guides Pakistani students (Matric, FSc/ICS/FA, O/A-Levels, undergraduates) in choosing a career. A student can type a question in **English or Roman Urdu** (for example *"Mujhe AI aur coding mein interest hai, konsi degree best rahegi?"*) and the chatbot understands the intent, finds the right information and answers.

It covers **10 career fields and 40 careers**, and 12 detailed field guides (Computer Science is split into Software, AI and Data Science, and Cyber Security) with a roadmap, universities, approximate fee level, scope and industry demand.

**Fields:** Computer Science / IT / AI, Electrical Engineering, Mechanical Engineering, Civil Engineering, Business & Management, Accounting & Finance, Medical & Pharmacy, Media & Design, Law, Psychology & Education.

## 2. Problem statement

Pakistani students often choose a degree without clear information: which fields exist, what they pay, which entry tests are needed, which universities offer them and what skills to learn. Advice is scattered and mostly in English. CareerCompass puts this in one conversational assistant that also understands Roman Urdu.

## 3. Objectives

* Understand student questions in English and Roman Urdu, including spelling mistakes.
* Recommend careers from the student's quiz answers, interests and skills.
* Give roadmaps, entry tests, universities, scholarships and approximate salaries for Pakistan.
* Remember the conversation and answer follow-up questions.
* Explain *why* the bot gave an answer (explainable AI).
* Optionally use a real Large Language Model, grounded in the project's own data.

## 4. Screenshots

| Dashboard (offline mode) | AI Career Assistant (Generative AI active) |
|---|---|
| ![Dashboard](docs/screenshots/01-dashboard.png) | ![AI Assistant](docs/screenshots/02-ai-assistant.png) |

| Career Assessment | Career Roadmap |
|---|---|
| ![Assessment](docs/screenshots/03-career-assessment.png) | ![Roadmap](docs/screenshots/04-career-roadmap.png) |

| Explore Careers | Pakistan Universities |
|---|---|
| ![Explore](docs/screenshots/05-explore-careers.png) | ![Universities](docs/screenshots/06-pakistan-universities.png) |

| Career Comparison | Saved Career Plans |
|---|---|
| ![Comparison](docs/screenshots/07-career-comparison.png) | ![Saved](docs/screenshots/08-saved-plans.png) |

## 5. Features

* **Chat** with greeting, 16 intents, unknown-input handling, exit option, New Chat, Clear Chat and chat history.
* **Career Match Quiz:** 8 questions, ranked results from all 40 careers.
* **Mock Interview:** 5 questions with keyword-based scoring and feedback.
* **Skill-gap analysis** and **side-by-side career comparison**.
* **Pakistan Universities** page: entry tests, scholarships, and per-field guides with university list and fee levels.
* **Roadmap** progress tracker, saved career plans, light and dark theme.
* **Voice** input and "Listen" button (optional).
* **"Why this answer?"** panel showing the detected intent, confidence and matched keywords.
* **Smart mode** (optional Generative AI) with Retry button, typing indicator and follow-up suggestions.

## 6. System design

```
Browser  ->  Streamlit app (app.py)
                |
                +-- NLP pipeline (chatbot/nlp.py)         cleaning, Roman Urdu mapping, typo correction
                +-- Intent classifier (chatbot/intents.py) TF-IDF + Logistic Regression
                +-- Matcher / Quiz (matcher.py, quiz.py)   TF-IDF + cosine similarity
                +-- Conversation manager + memory          follow-ups, modes, session context
                +-- Knowledge base (data/*.json, field_guides.py)
                +-- Smart mode (llm.py)  ->  retrieval (RAG)  ->  LLM API (optional)
```

## 7. AI techniques used (how and why)

| Layer | Technique | Why we chose it |
|---|---|---|
| Text preparation | Lower-casing, Roman Urdu dictionary mapping, `rapidfuzz` typo correction | Students mix English and Roman Urdu and make spelling mistakes |
| Intent detection | TF-IDF (word and character n-grams) + Logistic Regression, confidence threshold 0.35 | Fast, explainable, works offline, small data |
| Career matching | TF-IDF vectors + cosine similarity over 40 careers | Ranks careers against quiz answers and skills |
| Skill gap | Keyword and fuzzy matching of skills | Shows what is missing for a target career |
| Mock interview | Keyword scoring | Simple, transparent feedback |
| Retrieval | TF-IDF cosine similarity over careers and 12 field guides, plus alias keywords and recent messages for follow-ups | Finds the right facts instead of relying on keywords alone |
| Generative AI (optional) | Retrieval-Augmented Generation (RAG) with an LLM | Natural answers to any wording, grounded in project data |

### Smart mode (Generative AI)
1. **Retrieve:** the question (plus recent messages) is matched against careers and field guides.
2. **Augment:** retrieved facts, the student's assessment results (quiz answers, skills, interests) and the **last 12 messages** of the current chat are placed in the prompt.
3. **Generate:** the configured LLM writes the answer. The system prompt asks it to separate *CareerCompass data*, *approximate estimates* and *general guidance*, to quote fees only as bands, and never to invent facts.

Providers: **Groq** (`openai/gpt-oss-120b`, used in our tests) or **Google Gemini**. Both are optional. Without an API key the app still works with the offline NLP engine, and the header shows **Offline NLP** instead of **Generative AI active**.

Safety and limits: input is validated (maximum 1500 characters), 15 AI requests per minute, friendly error messages, a **Retry** button, and API keys are never written to code, logs or GitHub.

## 8. Setup

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Optional: enable Generative AI
Copy `.env.example` to `.env` and fill in **one** provider (the `.env` file is ignored by Git):

```
LLM_PROVIDER=groq
GROQ_API_KEY=your_key_here
```
Get a Groq key at https://console.groq.com/keys. For Gemini use `LLM_PROVIDER=gemini` and `GEMINI_API_KEY`.

### Deployment on Streamlit Community Cloud
1. Push the repository to GitHub (never commit `.env` or keys).
2. On https://share.streamlit.io choose this repository, branch `main`, main file `app.py`.
3. In **Advanced settings -> Secrets** add:
```
LLM_PROVIDER = "groq"
GROQ_API_KEY = "your_key_here"
```

## 9. Testing and results

```
python -m pytest -q
```
**315 automated tests pass** (NLP, intents, matcher, conversation, quiz, interview, storage, accounts, voice, UI pages, retrieval, and the LLM integration). The LLM tests mock the network, so they run offline and check: new questions, different wordings, follow-ups, assessment context, New/Clear Chat, history, missing API key, invalid responses and connection failures. The intent classifier scores about 99% on held-out phrases (see `tests/intent_results.md`).

We also tested the real Groq API manually through the app (question, follow-up question, comparison question).

## 10. Limitations

* **Salaries and fees are approximate** (fees are shown only as bands). Always verify on the university website. The data is not live.
* The generative answers can contain mistakes. Smart mode is grounded in our data but the LLM can still make errors.
* Memory is **session based**: the bot remembers the current chat (last 12 messages) and the saved chat history of the same device. It is not permanent AI memory.
* On Streamlit Community Cloud the disk is temporary, so saved chats and local accounts can disappear when the app restarts.
* When Smart mode is on, the student's question and the retrieved data are sent to the LLM provider. Students should not type personal information. We do not claim end-to-end encryption.
* Voice features need extra packages and an internet connection.

## 11. Future work

Live university data, more fields and cities, a bigger Roman Urdu dictionary, user feedback buttons to improve answers.

## 12. Project structure

```
app.py                  Streamlit app (9 pages)
chatbot/                nlp, intents, matcher, quiz, interview, conversation, memory,
                        storage, auth, voice, llm (Smart mode), field_guides, ui_helpers
data/                   careers.json, intents.json, interview_questions.json, roman_urdu_map.json
docs/screenshots/       screenshots used in this README
tests/                  automated tests
.env.example            template for API keys (never commit the real .env)
```
