# CareerCompass: An AI-Based Career Guidance Chatbot for Pakistani Students

**Course:** CS-280 (Artificial Intelligence)  
**Status:** Project Skeleton Initialized

---

## Overview

**CareerCompass** is an AI-powered career counselling chatbot built specifically for Pakistani students (Matric, FSc/ICS/ICom/FA, O/A-Levels, and undergraduate levels). It helps students discover suitable academic and professional pathways, identify skill gaps, and plan step-by-step career roadmaps localized to Pakistan's education system and job market.

To ensure accessibility across Pakistan, CareerCompass is designed to understand and respond smoothly to both **English** and **Roman Urdu** queries (for example, *"Mujhe AI aur coding mein interest hai, konsi degree best rahegi?"*).

---

## Supported Career Fields (10 Fields)

1. **Computer Science / IT / AI**
2. **Electrical Engineering**
3. **Mechanical Engineering**
4. **Civil Engineering**
5. **Business & Management**
6. **Accounting & Finance**
7. **Medical & Pharmacy**
8. **Media & Design**
9. **Law**
10. **Psychology & Education**

---

## Planned Features

- **Career Match Quiz:** Interactive interest, aptitude, and academic-background quiz to rank the best-fitting fields out of the 10 supported domains.
- **Skill-Gap Analysis:** Compares a student's current technical and soft skills against target field requirements and highlights what to learn next.
- **Career Roadmaps:** Stage-by-stage progression ladders (from school/intermediate to university, internships, and specialization) with visual progress tracking.
- **Career Comparison:** Side-by-side comparison of any two fields across eligibility, required skills, Pakistani market scope, and growth trajectory.
- **Pakistan-Specific Certifications & Higher-Study Guidance:** Localized guidance on entry tests (ECAT, NET, MDCAT, LAT, NAT), HEC-recognized university degrees, professional/regulatory bodies (PEC, PMDC, ICAP/ACCA, PBC), and industry certifications.
- **Mock Interview:** Practice field-specific interview questions with structured tips and feedback to prepare students for university admissions and entry-level jobs.
- **Roman Urdu Support:** Bilingual NLP pipeline capable of normalizing Roman Urdu spelling variations alongside standard English text.

---

## Project Structure

```text
careercompass-chatbot/
├── .streamlit/
│   └── config.toml          # Royal blue & beige Streamlit theme
├── assets/                  # Compass logo, field icons, and UI graphics
├── chatbot/
│   ├── __init__.py          # Package initialization
│   ├── nlp.py               # English & Roman Urdu text preprocessing
│   ├── intents.py           # Bilingual intent classification
│   ├── matcher.py           # Career matching, skill-gap & comparison logic
│   ├── memory.py            # Conversation state & student profile memory
│   └── roadmap.py           # Career roadmaps, local guidance & mock interviews
├── data/
│   ├── careers.json         # Knowledge base for the 10 career fields
│   └── intents.json         # Bilingual intent patterns & response templates
├── tests/
│   ├── __init__.py
│   └── test_chatbot.py      # Pytest test suite
├── app.py                   # Streamlit web UI entry point
├── requirements.txt         # Project dependencies
├── .gitignore               # Python & environment ignore rules
└── README.md                # Project documentation
```

---

## Design Direction

- **Color Palette:** Royal Blue (`#4169E1` / `#1F3FAE`) and Beige (`#E8DCC4` / `#F5F0E1`) with Dark Navy (`#14213D`) text, configured in `.streamlit/config.toml`.
- **Planned Visual Elements:** A compass logo icon, dedicated icons for each of the 10 career fields, a roadmap/ladder-style progress visual, and a clean conversational chat layout.

---

## Setup Instructions

1. **Clone or open the repository:**
   ```bash
   git clone <repository-url>
   cd careercompass-chatbot
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

5. **Run the test suite:**
   ```bash
   pytest
   ```
