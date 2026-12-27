# Agentic Resume-Screening RAG

A notebook that builds a resume-screening assistant in stages, from basic retrieval-augmented generation (RAG) to an agent built with LangGraph. Each stage addresses a weakness in the one before it.

- **LLM:** Gemini (`gemini-3.5-flash-lite`)
- **Embeddings:** `BAAI/bge-small-en-v1.5`, run locally
- **Vector store:** LangChain's in-memory store, rebuilt on each run

## Quick start

Requires Python 3.10 or later and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Sarkar-09/agentic-resume-screening-rag.git
cd agentic-resume-screening-rag
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your GOOGLE_API_KEY
jupyter notebook agentic_resume_screening_rag.ipynb
```

On Google Colab, upload the notebook and the `resumes/` folder, then run it. It asks for the key and the folder path.

## Resume folder

The `resumes/` folder holds the 25 sample resumes used in the walkthrough, taken from the [supplementary resume set](https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline/tree/main/data/supplementary-data/pdf-resumes) of Resume-Screening-RAG-Pipeline. When the notebook asks for a folder, press Enter to use it.

Email addresses, phone numbers, personal profile links and file metadata have been removed, so character and chunk counts may differ slightly from those quoted in the notebook.

<details>
<summary>Original filenames of the 25 files</summary>

| # | Original filename | Name here |
|---|---|---|
| 1 | `Adelina_Erimia_PMP1.pdf` | `adelina_project_manager.pdf` |
| 2 | `Adhi Gopalam - SM.pdf` | `adhi_scrum_master.pdf` |
| 3 | `Amar Sr BSA.pdf` | `amar_business_systems_analyst.pdf` |
| 4 | `Anudeep N_Sr Java Developer.pdf` | `anudeep_java_developer.pdf` |
| 5 | `Ashwini J2EE Developer.pdf` | `ashwini_j2ee_developer.pdf` |
| 6 | `Bapuji Hadoop developer.pdf` | `bapuji_hadoop_developer.pdf` |
| 7 | `CHETAN_Sr Java Developer.pdf` | `chetan_java_developer.pdf` |
| 8 | `Gautami Bulusu Mobile Testing 3.pdf` | `gautami_qa_mobile_testing.pdf` |
| 9 | `Krishna Sr. BSA Resume.pdf` | `krishna_business_systems_analyst.pdf` |
| 10 | `mahesh_Java.pdf` | `mahesh_java_developer.pdf` |
| 11 | `Mani_Hadoop.pdf` | `mani_hadoop_developer.pdf` |
| 12 | `Murali_Project Manager QA.pdf` | `murali_pm_qa.pdf` |
| 13 | `BA - Navneet.pdf` | `navneet_business_analyst.pdf` |
| 14 | `Nilesh-resume_1_phplead.pdf` | `nilesh_php_lead.pdf` |
| 15 | `Pavan Kumar Full Stack Java Developer.pdf` | `pavan_java_developer.pdf` |
| 16 | `PM RESUME.pdf` | `avinash_project_manager.pdf` |
| 17 | `Priyanka Sr BSA Resume.pdf` | `priyanka_business_systems_analyst.pdf` |
| 18 | `Raju Goduguchinta_Technical Program Manager.pdf` | `raju_technical_program_manager.pdf` |
| 19 | `Ranjan_Project Manager-Scrum Master.pdf` | `ranjan_pm_scrum_master.pdf` |
| 20 | `RaviBurra_Certified PM_DevOps.pdf` | `ravi_pm_devops.pdf` |
| 21 | `Shail_Tank-Business Analyst .pdf` | `shail_business_analyst.pdf` |
| 22 | `Sharath Java.pdf` | `sharath_java_developer.pdf` |
| 23 | `Sougandh_Java Fullstack Developer.pdf` | `sougandh_java_developer.pdf` |
| 24 | `Srivatsan_Project_Manager.pdf` | `srivatsan_project_manager.pdf` |
| 25 | `Venkata_Sr.PHP_Developer.pdf` | `venkata_php_developer.pdf` |

</details>

To use your own resumes, put text-based PDFs (scanned images will not work) in a separate folder, one per candidate, named after them, for example `jane-doe.pdf`. Then run the notebook and type that folder's path when asked. Use a hyphen or space between names, not an underscore. You don't need a `candidates.json`. The folder can be inside the project: `.gitignore` excludes all PDFs outside `resumes/`, so they aren't committed. Don't put your own files in `resumes/`, and clear the notebook outputs before committing, since they can contain resume details.

Some demo questions name people from the original sample set. Change them to suit your files.

## How it works

Every strategy starts from the same index:

```mermaid
flowchart LR
    classDef source fill:#BDE0FE,stroke:#1D4ED8,color:#102A43,stroke-width:2.5px
    classDef process fill:#DDD6FE,stroke:#6D28D9,color:#3B0764,stroke-width:2.5px
    classDef retrieval fill:#99F6E4,stroke:#0F766E,color:#134E4A,stroke-width:2.5px
    classDef llm fill:#FDE68A,stroke:#B45309,color:#78350F,stroke-width:2.5px
    classDef output fill:#BBF7D0,stroke:#15803D,color:#14532D,stroke-width:2.5px
    classDef decision fill:#FBCFE8,stroke:#BE185D,color:#831843,stroke-width:2.5px

    A[Resume PDFs] --> B["Extract text"]
    B --> C["Split into chunks<br/>800 chars, 100 overlap"]
    C --> D[Embed locally]
    D --> E[(Vector store)]
    class A source
    class B,C,D process
    class E retrieval
```

### Baseline: naive RAG

```mermaid
flowchart LR
    classDef source fill:#BDE0FE,stroke:#1D4ED8,color:#102A43,stroke-width:2.5px
    classDef process fill:#DDD6FE,stroke:#6D28D9,color:#3B0764,stroke-width:2.5px
    classDef retrieval fill:#99F6E4,stroke:#0F766E,color:#134E4A,stroke-width:2.5px
    classDef llm fill:#FDE68A,stroke:#B45309,color:#78350F,stroke-width:2.5px
    classDef output fill:#BBF7D0,stroke:#15803D,color:#14532D,stroke-width:2.5px
    classDef decision fill:#FBCFE8,stroke:#BE185D,color:#831843,stroke-width:2.5px

    Q[Question] --> S["Top 4 chunks"] --> L[LLM] --> A[Answer]
    class Q source
    class S retrieval
    class L llm
    class A output
```

It fails in three ways: facts get split across chunks, most candidates are never seen, and nothing forces the model to admit missing information.

### 1. Small-to-big retrieval

Search small chunks, then give the model the whole resume each one came from.

```mermaid
flowchart LR
    classDef source fill:#BDE0FE,stroke:#1D4ED8,color:#102A43,stroke-width:2.5px
    classDef process fill:#DDD6FE,stroke:#6D28D9,color:#3B0764,stroke-width:2.5px
    classDef retrieval fill:#99F6E4,stroke:#0F766E,color:#134E4A,stroke-width:2.5px
    classDef llm fill:#FDE68A,stroke:#B45309,color:#78350F,stroke-width:2.5px
    classDef output fill:#BBF7D0,stroke:#15803D,color:#14532D,stroke-width:2.5px
    classDef decision fill:#FBCFE8,stroke:#BE185D,color:#831843,stroke-width:2.5px

    Q[Question] --> S["Top 4 chunks"] --> M["Map to candidates<br/>remove duplicates"] --> F[Full resumes] --> L[LLM] --> A[Answer]
    class Q source
    class S retrieval
    class M process
    class F retrieval
    class L llm
    class A output
```

### 2. Structured, grounded output

The model fills a fixed schema, with a field for what the resume does not say.

```mermaid
flowchart LR
    classDef source fill:#BDE0FE,stroke:#1D4ED8,color:#102A43,stroke-width:2.5px
    classDef process fill:#DDD6FE,stroke:#6D28D9,color:#3B0764,stroke-width:2.5px
    classDef retrieval fill:#99F6E4,stroke:#0F766E,color:#134E4A,stroke-width:2.5px
    classDef llm fill:#FDE68A,stroke:#B45309,color:#78350F,stroke-width:2.5px
    classDef output fill:#BBF7D0,stroke:#15803D,color:#14532D,stroke-width:2.5px
    classDef decision fill:#FBCFE8,stroke:#BE185D,color:#831843,stroke-width:2.5px

    C[Full resumes] --> L["LLM with schema"]
    L --> R["summary"]
    L --> K["per candidate:<br/>score, evidence, unknowns"]
    class C source
    class L llm
    class R,K output
```

### 3. Re-ranking

Fetch more chunks than needed, then let the LLM score them against the question.

```mermaid
flowchart LR
    classDef source fill:#BDE0FE,stroke:#1D4ED8,color:#102A43,stroke-width:2.5px
    classDef process fill:#DDD6FE,stroke:#6D28D9,color:#3B0764,stroke-width:2.5px
    classDef retrieval fill:#99F6E4,stroke:#0F766E,color:#134E4A,stroke-width:2.5px
    classDef llm fill:#FDE68A,stroke:#B45309,color:#78350F,stroke-width:2.5px
    classDef output fill:#BBF7D0,stroke:#15803D,color:#14532D,stroke-width:2.5px
    classDef decision fill:#FBCFE8,stroke:#BE185D,color:#831843,stroke-width:2.5px

    Q[Question] --> S["Top 15 chunks"] --> R["LLM scores each 0-10"] --> T["Keep best 4"] --> F[Full resumes]
    class Q source
    class S retrieval
    class R llm
    class T process
    class F retrieval
```

The best 4 are chunks, not people, so they may belong to only one or two candidates.

### 4. Adaptive RAG

A router picks the strategy that suits the question.

```mermaid
flowchart TD
    classDef source fill:#BDE0FE,stroke:#1D4ED8,color:#102A43,stroke-width:2.5px
    classDef process fill:#DDD6FE,stroke:#6D28D9,color:#3B0764,stroke-width:2.5px
    classDef retrieval fill:#99F6E4,stroke:#0F766E,color:#134E4A,stroke-width:2.5px
    classDef llm fill:#FDE68A,stroke:#B45309,color:#78350F,stroke-width:2.5px
    classDef output fill:#BBF7D0,stroke:#15803D,color:#14532D,stroke-width:2.5px
    classDef decision fill:#FBCFE8,stroke:#BE185D,color:#831843,stroke-width:2.5px

    Q[Question] --> R{Router}
    R -->|names specific people| S["Their full resumes"]
    R -->|who has X?| T["Re-ranked small-to-big"]
    R -->|list or compare everyone| P["Per candidate and skill:<br/>top 3 chunks + exact mention"]
    S --> A[Text answer]
    T --> A
    P --> J[Structured shortlist]
    class Q source
    class R decision
    class S,T,P retrieval
    class A,J output
```

### 5. Corrective RAG

Grade the retrieved context before answering.

```mermaid
flowchart TD
    classDef source fill:#BDE0FE,stroke:#1D4ED8,color:#102A43,stroke-width:2.5px
    classDef process fill:#DDD6FE,stroke:#6D28D9,color:#3B0764,stroke-width:2.5px
    classDef retrieval fill:#99F6E4,stroke:#0F766E,color:#134E4A,stroke-width:2.5px
    classDef llm fill:#FDE68A,stroke:#B45309,color:#78350F,stroke-width:2.5px
    classDef output fill:#BBF7D0,stroke:#15803D,color:#14532D,stroke-width:2.5px
    classDef decision fill:#FBCFE8,stroke:#BE185D,color:#831843,stroke-width:2.5px

    Q[Question] --> R["Re-ranked retrieval"]
    R --> G{Sufficient?}
    G -->|yes| A[Answer]
    G -->|"no, first try"| W["Rewrite query<br/>k: 4 to 6"]
    W --> R
    G -->|no, after retry| D[Say what is missing]
    class Q source
    class R retrieval
    class G decision
    class W process
    class A,D output
```

### 6. Agentic RAG with LangGraph

The model decides which tool to call, reads the result, and either calls another or answers. A step limit stops runaway loops.

```mermaid
flowchart TD
    classDef source fill:#BDE0FE,stroke:#1D4ED8,color:#102A43,stroke-width:2.5px
    classDef process fill:#DDD6FE,stroke:#6D28D9,color:#3B0764,stroke-width:2.5px
    classDef retrieval fill:#99F6E4,stroke:#0F766E,color:#134E4A,stroke-width:2.5px
    classDef llm fill:#FDE68A,stroke:#B45309,color:#78350F,stroke-width:2.5px
    classDef output fill:#BBF7D0,stroke:#15803D,color:#14532D,stroke-width:2.5px
    classDef decision fill:#FBCFE8,stroke:#BE185D,color:#831843,stroke-width:2.5px

    START((Start)) --> agent["agent<br/>LLM with tools"]
    agent -->|tool call| tools
    tools --> agent
    agent -->|no tool call| END((End))
    subgraph tools [tools]
        g1[get_resume]
        g2["search_resumes<br/>includes corrective check"]
        g3["screen_all_candidates<br/>searches each skill"]
    end
    class START source
    class agent llm
    class tools,g1,g2,g3 retrieval
    class END output
```

## Limitations

- **Shortlists can miss people.** Whole-pool screening reads excerpts, not full resumes. Each skill is searched separately and exact mentions are always included, but experience described in other words can still be missed, and the model may misjudge what it reads. A mention is not proof of experience, so check shortlists by hand.
- **Results vary** between runs.
- **Not for unsupervised hiring decisions.** Scores are model judgements and have not been tested for accuracy or bias. Check the laws on automated hiring tools that apply to you.
- **Privacy:** resume text is sent to Google. Free-tier data may be used to improve its products, so do not use real applicants' resumes without permission.
- **Quota:** a full run makes roughly 26 or more Gemini calls, spaced 10 seconds apart.

## Credits

The sample resumes come from [Resume-Screening-RAG-Pipeline](https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline) and are distributed under the Apache 2.0 license. See [`NOTICE.md`](NOTICE.md) for the changes made to them. This repository is licensed under [Apache 2.0](LICENSE).
