# SAM: Sriram's Autonomous Messenger (AI-SDR)

SAM is an autonomous, LangGraph-powered multi-agent system designed to automate high-intent cold outreach for Senior AI/ML Engineers. It transitions from generic prospecting to "Proof of Work" by researching companies, identifying technical bottlenecks, and pitching surgical solutions based on my approach. <br> **Though it does the research autonomously , it has been built based on the framework i use to solve the problems and acts on the input contacts i provide to it**. 

## 🚀 Core Vision
Instead of "telling" a founder what you can do, SAM "shows" them. The agent itself is a testament to the candidate's ability to build production-grade agentic workflows using **LangGraph**, **FastAPI**, and **RAG**.

---

## 🏗 System Workflow

The following diagram represents the Directed Acyclic Graph (DAG) of the SAM multi-agent system:

```mermaid
graph TD
    Start((Start)) --> Researcher[Researcher Node]
    Researcher --> Strategist[Strategist Node]
    Strategist --> Writer[Writer Node]
    Writer --> Reviewer{Reviewer Node}
    
    Reviewer -- "Fail (Retry < 3)" --> Writer
    Reviewer -- "Pass / Max Retries" --> HITL[HITL Node: Sheets Upload]
    
    HITL --> End((Wait for Approval))
    
    subgraph "Manual Approval & Dispatch"
    Approved{Status = APPROVED?} -- Yes --> Dispatcher[Dispatcher Node: Gmail API]
    Dispatcher --> Sent((Email Sent))
    end
```

---

## 🧠 Strategic Frameworks

SAM doesn't just write emails; it thinks through two psychological frameworks:

### 1. E-NEEDS (The Target's State)
**E**xisting **D**ifficulties & **N**ew **E**mergencies.
The **Researcher Node** scans the web for triggers:
- **New Emergencies:** Recent funding rounds, new product launches, or rapid scaling needs.
- **Existing Difficulties:** Technical debt, pipeline latency, or infrastructure bottlenecks.

### 2. STEEKQ (The Candidate's Solution)
**S**kills, **T**alent, **E**ducation, **E**xperience, **K**nowledge, and **Q**ualities.
The **Strategist Node** maps the specific E-NEED to the candidate's exact STEEKQ.

---

## ⚡ Free-Tier Optimization & LLM Quotas

SAM is architected to run entirely on **free-tier LLM resources** while maintaining high quality. It utilizes a fallback-and-shuffle mechanism to navigate rate limits:

- **Model Rotation:** The system shuffles requests across **Gemini 2.0**, **Groq (Llama 3)**, and **NVIDIA NIM** to maximize available RPM (Requests Per Minute).
- **Rate Limit Handling:** If a 429 (Rate Limit) error is hit, the specific provider is temporarily blacklisted for the session, and the system fails over to the next available resource.
- **Sequential Processing:** To respect the strict RPM limits of free tiers (like Gemini's 15 RPM), SAM processes targets sequentially with a randomized jitter (2-5 seconds) between steps.

---

## 🤝 Human-in-the-Loop (HITL) Process

To ensure zero "hallucinated spam," SAM enforces a strict manual checkpoint via Google Sheets:

1.  **Draft Generation:** After the Researcher, Strategist, and Writer nodes complete their work, the `HITL Node` uploads the full context (Draft, E-NEEDS, and STEEKQ) to a Google Sheet.
2.  **Review:** The user reviews the row. You can tweak the draft or the strategic angle directly in the sheet.
3.  **Approval:** Change the `Status` column from `PENDING` to **`APPROVED`**.
4.  **Dispatch:** The `dispatcher.py` script periodically checks the sheet for `APPROVED` rows and executes the actual email send via the Gmail REST API.

---

## 📋 Operational Workflow

### 1. Running the Pipeline
The pipeline processes contacts from the Google Sheet and generates tailored pitches.
```bash
# Process 10 new contacts from the sheet
python3 src/ingestor.py 10
```

### 2. Dispatching & Follow-ups
The dispatcher sends approved emails and handles automated follow-ups (Follow-up 1 and Follow-up 2) every 48 hours if no reply is detected.
```bash
python3 src/dispatcher.py
```

---

## ⚙️ Configuration

### Environment Variables
The system requires a `.env` file with:
- `GEMINI_API_KEY`, `GROQ_API_KEY`, `TAVILY_API_KEY`, etc.
- `GOOGLE_SHEETS_ID`: The ID of your central tracking spreadsheet.
- `GOOGLE_SHEETS_CREDS_FILE`: Path to your `service_account.json`.

---
*Built with ❤️ by Sriram.*
