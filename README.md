# AI RESUME ANALYZER

**Smart AI-Powered Resume Evaluation and Career Improvement.**

An end-to-end **Streamlit** web application powered by the **Groq API (`openai/gpt-oss-120b`)** and **`pdfplumber`** that extracts text from PDF resumes, evaluates skills, experience, education, and ATS readiness out of 100 using transparent criteria, compares resumes against any target job description, and delivers personalized career advice.

---

## Features

- **PDF Resume Upload & Text Extraction**: Validates PDF files cleanly and extracts text using `pdfplumber` with clear handling for invalid, empty, encrypted, or image-only PDFs.
- **Groq AI Analysis (`openai/gpt-oss-120b`)**: Identifies candidate contact info, technical skills, soft skills, education, work experience, and missing skills.
- **Transparent 100-Point Scoring**: Breaks down the score across 5 criteria:
  - Skills & Core Competencies (30 pts)
  - Experience & Quantified Impact (25 pts)
  - Education & Credentials (15 pts)
  - ATS Formatting & Structure (15 pts)
  - Role / Job Description Alignment (15 pts)
- **Job Description Comparison**: Paste any target job description to calculate a match percentage, highlight matching skills, and uncover missing keywords.
- **ATS & Personalized Career Guidance**: Actionable formatting fixes and next-step career recommendations.
- **Export Reports**: Download evaluation summaries as `.txt` or `.json`.

---

## Project Folder Structure

```text
AI-Resume-Analyzer/
│
├── app.py                  # Main Streamlit web application
├── requirements.txt        # Python dependencies
├── .env                    # Local environment variables (excluded from Git)
├── .env.example            # Template for environment variables
├── .gitignore              # Git ignore rules
├── README.md               # Documentation
├── .streamlit/
│   └── config.toml         # Streamlit theme configuration
├── assets/
│   ├── style.css           # Custom responsive dashboard CSS
│   └── sample_resume.pdf   # Built-in sample PDF resume for quick testing
└── tests/
    └── test_app.py         # Automated test suite
```

---

## Local Installation & Setup (Windows PowerShell)

### 1. Clone or open the project folder

```powershell
cd AI-Resume-Analyzer
```

### 2. Create and activate a virtual environment

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
py -m pip install -r requirements.txt
```

### 4. Configure your Groq API key

1. Get an API key from [console.groq.com/keys](https://console.groq.com/keys).
2. Copy `.env.example` to `.env` (or edit `.env`) and add your key:
   ```env
   GROQ_API_KEY=your_real_groq_api_key_here
   ```
   > **Security Notice:** Never commit `.env` or hardcode your API key in source code. `.gitignore` automatically excludes `.env` and `.streamlit/secrets.toml`.

### 5. Run the application locally

```powershell
py -m streamlit run app.py
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository to your GitHub account as `AI-Resume-Analyzer`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **Create app** -> **Deploy a public app from GitHub**.
4. Select:
   - **Repository**: `<your-github-username>/AI-Resume-Analyzer`
   - **Branch**: `main`
   - **Main file path**: `app.py`
5. Open **Advanced settings** (or **Settings -> Secrets** after creation) and add your Groq API key:
   ```toml
   GROQ_API_KEY = "your_real_groq_api_key_here"
   ```
6. Click **Deploy**. Streamlit Community Cloud installs packages from `requirements.txt` and starts the live web app.

---

## Updating the Project on GitHub & Redeploying

After making local code edits:

```powershell
git add .
git commit -m "Describe your update"
git push origin main
```

Streamlit Community Cloud automatically detects pushes to `main` and redeploys the app. To manually restart or redeploy from Streamlit Cloud:
1. Open your app management menu at [share.streamlit.io](https://share.streamlit.io/).
2. Click the **`⋮`** menu next to your app and select **Reboot app** (or **Rerun**).
