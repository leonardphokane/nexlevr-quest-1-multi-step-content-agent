# Quest 1: Multi-Step Content Agent (`Planner -> Researcher -> Writer -> Reviewer`)

A Python multi-step AI agent pipeline built with the `google-genai` SDK that orchestrates four specialized agents—**Planner**, **Researcher** (with Google Search grounding), **Writer**, and **Reviewer**—to generate a weekly brand content pack (**1 blog draft, 3 social posts, and 1 newsletter**), log every tool call, and catch/remove unsourced claims before final approval.

## Architecture & Workflow

```text
brand_brief.json
      │
      ▼
[1] Planner Agent      ──► Defines editorial angles & verification questions
      │
      ▼
[2] Researcher Agent   ──► Queries Google Search grounding & collects verified URLs
      │
      ▼
[3] Writer Agent       ──► Drafts blog post, 3 social posts & newsletter
      │
      ▼
[4] Reviewer Agent     ──► Audits every claim against sources, flags & strips unsourced claims
      │
      ├──► tool_call_log.json      (Complete JSON audit trail of every tool call)
      └──► weekly_content_pack.md  (Source audit + final approved content pack)
```

## Repository Structure

```text
nexlevr-quest-1-multi-step-content-agent/
├── content_agent.py
├── brand_brief.json
├── .env.example
├── .gitignore
├── assets/
│   └── screenshot.png
├── tool_call_log.json
├── weekly_content_pack.md
└── README.md
```

## Setup & Run

### 1. Install the SDK

```bash
pip install google-genai
```

### 2. Set `GEMINI_API_KEY` and Run

#### Windows (PowerShell)

```powershell
$env:GEMINI_API_KEY="your_real_gemini_api_key_here"
python -u content_agent.py
```

#### macOS / Linux

```bash
export GEMINI_API_KEY="your_real_gemini_api_key_here"
python -u content_agent.py
```

## Generated Artifacts

- **`tool_call_log.json`** — Logs every step (`Planner`, `Researcher` Google Search calls, `Writer`, `Reviewer`), timestamps, inputs, retrieved source URLs, model used, and execution latency.
- **`weekly_content_pack.md`** — Contains the **Reviewer Source Audit** (highlighting caught unsourced claims) followed by the **Final Approved Weekly Content Pack** (blog draft, LinkedIn/X/Instagram posts, and weekly newsletter).

## Step-by-Step PowerShell Commands to Run, Capture, and Push

```powershell
# 1. Create project folder
mkdir C:\Users\mokga\Projects\nexlevr-quest-1-multi-step-content-agent
cd C:\Users\mokga\Projects\nexlevr-quest-1-multi-step-content-agent
mkdir assets

# 2. Save content_agent.py, brand_brief.json, .env.example, .gitignore, and README.md in this folder

# 3. Run the multi-step content agent (generates tool_call_log.json and weekly_content_pack.md)
# Capture your PowerShell terminal output as assets\screenshot.png
$env:GEMINI_API_KEY="your_real_gemini_api_key_here"
python -u content_agent.py

# 4. Initialize Git, commit, and push to GitHub (create empty repo first)
git init
git add content_agent.py brand_brief.json tool_call_log.json weekly_content_pack.md .env.example .gitignore README.md assets\screenshot.png
git status
git commit -m "Add multi-step content agent with tool call logging and source-checking reviewer"
git branch -M main
git remote add origin https://github.com/leonardphokane/nexlevr-quest-1-multi-step-content-agent.git
git push -u origin main
```