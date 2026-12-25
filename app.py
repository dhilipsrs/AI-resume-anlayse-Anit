"""AI Resume Analyzer — Streamlit Web Application powered by Groq (openai/gpt-oss-120b)."""

from __future__ import annotations

import io
import json
import os
import re
from html import escape
from pathlib import Path
from typing import Any

import pdfplumber
import streamlit as st
from dotenv import load_dotenv
from groq import APIConnectionError, APIError, APITimeoutError, AuthenticationError, Groq, RateLimitError

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
CSS_PATH = ASSETS_DIR / "style.css"
SAMPLE_RESUME_PATH = ASSETS_DIR / "sample_resume.pdf"

GROQ_MODEL = "openai/gpt-oss-120b"
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_RESUME_CHARS = 50
MAX_RESUME_CHARS_FOR_LLM = 18000
MAX_JD_CHARS_FOR_LLM = 8000

SCORE_CRITERIA_MAX = {
    "skills_competencies": 30,
    "experience_impact": 25,
    "education_credentials": 15,
    "ats_formatting": 15,
    "role_alignment": 15,
}

NAV_PAGES = [
    "Dashboard & Upload",
    "Skills & Profile",
    "Job Match & Keywords",
    "ATS & Career Advice",
    "Extracted Text & Export",
    "Setup & Guide",
]

SAMPLE_JOB_DESCRIPTION = """Senior Python & AI Engineer

We are seeking a Python & AI Engineer with 3+ years of experience building LLM-powered applications, REST APIs, and data pipelines.

Responsibilities:
- Design and deploy AI workflows using Python, FastAPI, Streamlit, and modern LLM APIs.
- Build scalable data processing pipelines with Pandas, SQL, and PostgreSQL.
- Containerize and deploy microservices using Docker, CI/CD, and AWS.
- Collaborate across product and engineering teams to deliver reliable, well-tested software.

Required Qualifications:
- Bachelor's or Master's degree in Computer Science, Data Science, or equivalent.
- Strong experience in Python, SQL, Git, Docker, REST APIs, and Machine Learning / NLP.
- Excellent problem-solving, communication, and system design skills.
"""


class ResumeExtractionError(Exception):
    """Raised when an uploaded PDF cannot be validated or extracted."""


class GroqAnalysisError(Exception):
    """Raised when Groq API configuration, connectivity, or response parsing fails."""


st.set_page_config(
    page_title="AI RESUME ANALYZER",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    """Inject custom CSS from assets/style.css."""
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize Streamlit session state keys."""
    defaults: dict[str, Any] = {
        "resume_filename": "",
        "resume_text": "",
        "resume_pages": 0,
        "job_description": "",
        "analysis_result": None,
        "session_api_key": "",
        "active_page": NAV_PAGES[0],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def resolve_groq_api_key() -> str:
    """Resolve Groq API key securely from session override, Streamlit Secrets, or .env."""
    session_key = (st.session_state.get("session_api_key") or "").strip()
    if session_key:
        return session_key

    try:
        secret_key = (st.secrets.get("GROQ_API_KEY") or "").strip()
        if secret_key and secret_key != "your_api_key_here":
            return secret_key
    except Exception:
        # st.secrets raises if no secrets.toml exists locally; safely fall back to os.getenv
        pass

    env_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if env_key and env_key != "your_api_key_here":
        return env_key

    return ""


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> tuple[str, int]:
    """Validate and extract text from a PDF byte payload using pdfplumber."""
    if not filename.lower().endswith(".pdf"):
        raise ResumeExtractionError(
            f"Unsupported file format for '{filename}'. Please upload a PDF (.pdf) file."
        )

    if not file_bytes or len(file_bytes) == 0:
        raise ResumeExtractionError("The uploaded PDF file is empty (0 bytes).")

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ResumeExtractionError(
            f"File size exceeds the {MAX_FILE_SIZE_MB} MB limit. Please upload a smaller PDF."
        )

    if not file_bytes.lstrip().startswith(b"%PDF"):
        raise ResumeExtractionError(
            "Invalid PDF file. The uploaded file does not have a valid PDF header."
        )

    extracted_pages: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            page_count = len(pdf.pages)
            if page_count == 0:
                raise ResumeExtractionError("The uploaded PDF contains zero pages.")

            for idx, page in enumerate(pdf.pages, start=1):
                try:
                    page_text = page.extract_text() or ""
                    if page_text.strip():
                        extracted_pages.append(page_text.strip())
                except Exception as page_exc:
                    raise ResumeExtractionError(
                        f"Failed while extracting text from page {idx}: {page_exc}"
                    ) from page_exc
    except ResumeExtractionError:
        raise
    except Exception as exc:
        err_msg = str(exc).lower()
        if "password" in err_msg or "encrypt" in err_msg:
            raise ResumeExtractionError(
                "This PDF is password-protected or encrypted. Please upload an unlocked PDF."
            ) from exc
        raise ResumeExtractionError(
            f"Could not read the PDF file (it may be corrupted or malformed): {exc}"
        ) from exc

    full_text = "\n\n".join(extracted_pages).strip()
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)

    if len(full_text) < MIN_RESUME_CHARS:
        raise ResumeExtractionError(
            "No meaningful text could be extracted from this PDF. "
            "If your resume is a scanned image, please export it as a text-based PDF."
        )

    return full_text, page_count


def _parse_json_response(raw_content: str) -> dict[str, Any]:
    """Safely parse JSON output from Groq LLM, stripping markdown fences if present."""
    cleaned = (raw_content or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise GroqAnalysisError("The AI model returned an unexpected response format. Please retry.")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise GroqAnalysisError(f"Could not parse structured AI analysis JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise GroqAnalysisError("Expected a JSON object from Groq AI analysis.")
    return data


def _clamp_int(value: Any, low: int, high: int, default: int = 0) -> int:
    """Coerce numeric value cleanly within [low, high]."""
    try:
        return max(low, min(high, int(round(float(value)))))
    except (TypeError, ValueError):
        return default


def _normalize_str_list(value: Any) -> list[str]:
    """Ensure a JSON field is normalized into a clean list of non-empty strings."""
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _normalize_analysis_payload(raw: dict[str, Any], has_jd: bool) -> dict[str, Any]:
    """Validate and normalize Groq response fields so UI rendering never crashes."""
    breakdown_raw = raw.get("score_breakdown") if isinstance(raw.get("score_breakdown"), dict) else {}
    breakdown = {
        "skills_competencies": _clamp_int(breakdown_raw.get("skills_competencies"), 0, 30, 15),
        "experience_impact": _clamp_int(breakdown_raw.get("experience_impact"), 0, 25, 12),
        "education_credentials": _clamp_int(breakdown_raw.get("education_credentials"), 0, 15, 8),
        "ats_formatting": _clamp_int(breakdown_raw.get("ats_formatting"), 0, 15, 8),
        "role_alignment": _clamp_int(breakdown_raw.get("role_alignment"), 0, 15, 8),
    }
    computed_total = sum(breakdown.values())

    ats_raw = raw.get("ats_analysis") if isinstance(raw.get("ats_analysis"), dict) else {}
    jd_raw = raw.get("job_match") if isinstance(raw.get("job_match"), dict) else {}

    return {
        "candidate_name": str(raw.get("candidate_name") or "Not Detected").strip(),
        "email": str(raw.get("email") or "Not Detected").strip(),
        "phone": str(raw.get("phone") or "Not Detected").strip(),
        "current_or_target_role": str(raw.get("current_or_target_role") or "Not Specified").strip(),
        "professional_summary": str(raw.get("professional_summary") or "").strip(),
        "technical_skills": _normalize_str_list(raw.get("technical_skills")),
        "soft_skills": _normalize_str_list(raw.get("soft_skills")),
        "education": _normalize_str_list(raw.get("education")),
        "work_experience": _normalize_str_list(raw.get("work_experience")),
        "estimated_score": computed_total,
        "score_breakdown": breakdown,
        "score_explanation": str(
            raw.get("score_explanation")
            or "Score is computed transparently across Skills (30), Experience (25), Education (15), ATS Structure (15), and Role Alignment (15)."
        ).strip(),
        "missing_skills": _normalize_str_list(raw.get("missing_skills")),
        "improvement_suggestions": _normalize_str_list(raw.get("improvement_suggestions")),
        "career_advice": _normalize_str_list(raw.get("career_advice")),
        "ats_analysis": {
            "ats_readiness_score": _clamp_int(ats_raw.get("ats_readiness_score"), 0, 100, 70),
            "strengths": _normalize_str_list(ats_raw.get("strengths")),
            "issues": _normalize_str_list(ats_raw.get("issues")),
            "recommendations": _normalize_str_list(ats_raw.get("recommendations")),
        },
        "job_match": {
            "provided": has_jd,
            "match_percentage": _clamp_int(jd_raw.get("match_percentage"), 0, 100, 0) if has_jd else 0,
            "matching_skills": _normalize_str_list(jd_raw.get("matching_skills")) if has_jd else [],
            "missing_skills": _normalize_str_list(jd_raw.get("missing_skills")) if has_jd else [],
            "missing_keywords": _normalize_str_list(jd_raw.get("missing_keywords")) if has_jd else [],
            "summary": str(jd_raw.get("summary") or "").strip() if has_jd else "",
        },
    }


def analyze_resume_with_groq(
    resume_text: str,
    job_description: str,
    api_key: str,
) -> dict[str, Any]:
    """Send extracted resume text (and optional job description) to Groq openai/gpt-oss-120b."""
    if not api_key:
        raise GroqAnalysisError(
            "Missing Groq API key. Add GROQ_API_KEY to your .env file locally, "
            "configure it in Streamlit Secrets when deployed, or enter it in the sidebar."
        )

    trimmed_resume = resume_text[:MAX_RESUME_CHARS_FOR_LLM]
    trimmed_jd = (job_description or "").strip()[:MAX_JD_CHARS_FOR_LLM]
    has_jd = len(trimmed_jd) >= 20

    system_prompt = (
        "You are an expert technical recruiter, ATS specialist, and career coach. "
        "Analyze the candidate resume objectively and return ONLY a valid JSON object matching the requested schema. "
        "Do not fabricate skills or experience not present in the resume. "
        "Present scores as transparent alignment estimates, never as hiring guarantees."
    )

    jd_section = (
        f"\n\nTARGET JOB DESCRIPTION:\n{trimmed_jd}"
        if has_jd
        else "\n\nTARGET JOB DESCRIPTION:\nNone provided. Evaluate general role readiness and industry-standard ATS alignment."
    )

    user_prompt = f"""Analyze the following resume and return a single valid JSON object with this exact structure:
{{
  "candidate_name": "string",
  "email": "string",
  "phone": "string",
  "current_or_target_role": "string",
  "professional_summary": "2-3 sentence objective summary of candidate profile",
  "technical_skills": ["skill1", "skill2"],
  "soft_skills": ["skill1", "skill2"],
  "education": ["Degree, Institution, Year/Details"],
  "work_experience": ["Role | Company | Dates — concise impact highlight"],
  "score_breakdown": {{
    "skills_competencies": 0,
    "experience_impact": 0,
    "education_credentials": 0,
    "ats_formatting": 0,
    "role_alignment": 0
  }},
  "score_explanation": "Brief transparent explanation of how the 5 sub-scores were assigned",
  "missing_skills": ["important skills missing for the target role or industry"],
  "improvement_suggestions": ["specific, actionable resume edits"],
  "career_advice": ["personalized next-step career growth recommendations"],
  "ats_analysis": {{
    "ats_readiness_score": 0,
    "strengths": ["ATS formatting strengths"],
    "issues": ["ATS parsing or readability risks"],
    "recommendations": ["actionable ATS improvements"]
  }},
  "job_match": {{
    "match_percentage": 0,
    "matching_skills": ["skills found in both resume and JD"],
    "missing_skills": ["skills required in JD but absent from resume"],
    "missing_keywords": ["important JD keywords/phrases missing from resume"],
    "summary": "2-sentence comparison of resume vs job description"
  }}
}}

Scoring rules for score_breakdown (integers):
- skills_competencies: 0 to 30
- experience_impact: 0 to 25
- education_credentials: 0 to 15
- ats_formatting: 0 to 15
- role_alignment: 0 to 15 (compare against JD if provided, else general role clarity)

RESUME TEXT:
{trimmed_resume}{jd_section}
"""

    try:
        client = Groq(api_key=api_key, timeout=45.0)
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_completion_tokens=2400,
            response_format={"type": "json_object"},
        )
    except AuthenticationError as exc:
        raise GroqAnalysisError(
            "Incorrect Groq API key. Please check your GROQ_API_KEY in .env, Streamlit Secrets, or the sidebar."
        ) from exc
    except (APIConnectionError, APITimeoutError) as exc:
        raise GroqAnalysisError(
            "Network or timeout error while connecting to Groq API. Check your internet connection and retry."
        ) from exc
    except RateLimitError as exc:
        raise GroqAnalysisError(
            "Groq API rate limit exceeded. Please wait a moment and try again."
        ) from exc
    except APIError as exc:
        raise GroqAnalysisError(f"Groq API returned an error: {exc}") from exc
    except Exception as exc:
        raise GroqAnalysisError(f"Unexpected error calling Groq AI: {exc}") from exc

    raw_text = completion.choices[0].message.content if completion.choices else ""
    parsed = _parse_json_response(raw_text)
    return _normalize_analysis_payload(parsed, has_jd=has_jd)


def build_text_report(filename: str, result: dict[str, Any]) -> str:
    """Create a downloadable plain-text summary report."""
    lines = [
        "============================================================",
        "                    AI RESUME ANALYZER                      ",
        "============================================================",
        f"Resume File:       {filename}",
        f"Candidate:         {result['candidate_name']}",
        f"Email / Phone:     {result['email']} | {result['phone']}",
        f"Target Role:       {result['current_or_target_role']}",
        f"Estimated Score:   {result['estimated_score']} / 100",
        f"ATS Readiness:     {result['ats_analysis']['ats_readiness_score']} / 100",
        "",
        "--- SCORE BREAKDOWN ---",
        f"Skills & Competencies:     {result['score_breakdown']['skills_competencies']} / 30",
        f"Experience & Impact:       {result['score_breakdown']['experience_impact']} / 25",
        f"Education & Credentials:   {result['score_breakdown']['education_credentials']} / 15",
        f"ATS Formatting:            {result['score_breakdown']['ats_formatting']} / 15",
        f"Role Alignment:            {result['score_breakdown']['role_alignment']} / 15",
        f"Explanation: {result['score_explanation']}",
        "",
        "--- SKILLS ---",
        "Technical Skills: " + (", ".join(result["technical_skills"]) or "None"),
        "Soft Skills:      " + (", ".join(result["soft_skills"]) or "None"),
        "Missing Skills:   " + (", ".join(result["missing_skills"]) or "None"),
        "",
        "--- EDUCATION ---",
        *(f"- {e}" for e in (result["education"] or ["Not specified"])),
        "",
        "--- WORK EXPERIENCE ---",
        *(f"- {w}" for w in (result["work_experience"] or ["Not specified"])),
        "",
        "--- IMPROVEMENT SUGGESTIONS ---",
        *(f"- {s}" for s in (result["improvement_suggestions"] or ["None"])),
        "",
        "--- PERSONALIZED CAREER ADVICE ---",
        *(f"- {c}" for c in (result["career_advice"] or ["None"])),
    ]
    if result["job_match"]["provided"]:
        jm = result["job_match"]
        lines.extend(
            [
                "",
                "--- JOB DESCRIPTION COMPARISON ---",
                f"Match Percentage: {jm['match_percentage']}%",
                f"Summary:          {jm['summary']}",
                "Matching Skills:  " + (", ".join(jm["matching_skills"]) or "None"),
                "Missing Skills:   " + (", ".join(jm["missing_skills"]) or "None"),
                "Missing Keywords: " + (", ".join(jm["missing_keywords"]) or "None"),
            ]
        )
    return "\n".join(lines)


def render_hero() -> None:
    """Render the consistent top hero banner."""
    st.markdown(
        """
        <div class="hero-header">
            <h1>AI RESUME ANALYZER</h1>
            <p>Smart AI-Powered Resume Evaluation and Career Improvement.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str = "", highlight: bool = False) -> None:
    """Render a styled KPI card."""
    cls = "metric-card highlight" if highlight else "metric-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="metric-label">{escape(label)}</div>
            <div class="metric-value">{escape(value)}</div>
            <div class="metric-sub">{escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tags(items: list[str], tag_class: str, empty_text: str = "None identified") -> None:
    """Render a flex-wrapped set of visual skill/keyword tags."""
    if not items:
        st.caption(empty_text)
        return
    tags_html = "".join(f'<span class="skill-tag {tag_class}">{escape(item)}</span>' for item in items)
    st.markdown(f'<div class="tag-wrap">{tags_html}</div>', unsafe_allow_html=True)


def render_progress_bar(label: str, score: int, max_score: int) -> None:
    """Render a visual progress bar for a scoring criterion."""
    pct = 0.0 if max_score <= 0 else min(100.0, (score / max_score) * 100.0)
    st.markdown(
        f"""
        <div class="bar-item">
            <div class="bar-header">
                <span>{escape(label)}</span>
                <span>{score} / {max_score} ({pct:.0f}%)</span>
            </div>
            <div class="bar-track">
                <div class="bar-fill" style="width: {pct:.1f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def require_analysis_banner() -> dict[str, Any] | None:
    """Return current analysis result or display a friendly prompt."""
    result = st.session_state.get("analysis_result")
    if result is None:
        st.info("Upload a PDF resume on **Dashboard & Upload** and run AI analysis to view these results.")
        return None
    return result


def page_dashboard_and_upload() -> None:
    """Main upload, job description input, and overview dashboard page."""
    col_up, col_jd = st.columns([1.05, 1.15])

    with col_up:
        st.markdown('<div class="section-card"><h3>1. Upload Resume (PDF)</h3>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose a PDF resume",
            type=["pdf"],
            help=f"Only PDF files up to {MAX_FILE_SIZE_MB} MB are supported.",
        )
        if uploaded_file is not None:
            try:
                text, pages = extract_text_from_pdf(uploaded_file.getvalue(), uploaded_file.name)
                st.session_state["resume_filename"] = uploaded_file.name
                st.session_state["resume_text"] = text
                st.session_state["resume_pages"] = pages
                st.success(f"Extracted {len(text.split())} words across {pages} page(s) from **{uploaded_file.name}**.")
            except ResumeExtractionError as exc:
                st.session_state["resume_text"] = ""
                st.session_state["analysis_result"] = None
                st.error(str(exc))

        if SAMPLE_RESUME_PATH.exists():
            if st.button("Load Built-in Sample Resume & Job Description"):
                try:
                    sample_bytes = SAMPLE_RESUME_PATH.read_bytes()
                    text, pages = extract_text_from_pdf(sample_bytes, SAMPLE_RESUME_PATH.name)
                    st.session_state["resume_filename"] = SAMPLE_RESUME_PATH.name
                    st.session_state["resume_text"] = text
                    st.session_state["resume_pages"] = pages
                    st.session_state["job_description"] = SAMPLE_JOB_DESCRIPTION
                    st.success("Loaded sample PDF resume and sample job description! Click **Analyze Resume with Groq AI** below.")
                except ResumeExtractionError as exc:
                    st.error(str(exc))
        st.markdown("</div>", unsafe_allow_html=True)

    with col_jd:
        st.markdown('<div class="section-card"><h3>2. Target Job Description (Optional)</h3>', unsafe_allow_html=True)
        jd_text = st.text_area(
            "Paste a job description to compare skills and keywords",
            value=st.session_state["job_description"],
            height=195,
            placeholder="Paste job responsibilities, required skills, and qualifications here...",
        )
        st.session_state["job_description"] = jd_text
        st.markdown("</div>", unsafe_allow_html=True)

    # Analyze action button
    has_resume = bool(st.session_state["resume_text"])
    if st.button("Analyze Resume with Groq AI", type="primary", disabled=not has_resume, width="stretch"):
        api_key = resolve_groq_api_key()
        with st.spinner(f"Analyzing resume using Groq ({GROQ_MODEL})..."):
            try:
                result = analyze_resume_with_groq(
                    resume_text=st.session_state["resume_text"],
                    job_description=st.session_state["job_description"],
                    api_key=api_key,
                )
                st.session_state["analysis_result"] = result
                st.success("AI resume evaluation complete!")
            except GroqAnalysisError as exc:
                st.error(str(exc))

    result: dict[str, Any] | None = st.session_state.get("analysis_result")
    if result is None:
        return

    st.markdown("---")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Resume Score", f"{result['estimated_score']} / 100", "Transparent 5-factor total", highlight=True)
    with k2:
        render_metric_card("ATS Readiness", f"{result['ats_analysis']['ats_readiness_score']} / 100", "Parsing & structure check")
    with k3:
        jm = result["job_match"]
        jd_val = f"{jm['match_percentage']}%" if jm["provided"] else "No JD"
        jd_sub = f"{len(jm['matching_skills'])} matching skills" if jm["provided"] else "Add JD to compare"
        render_metric_card("Job Match", jd_val, jd_sub)
    with k4:
        total_skills = len(result["technical_skills"]) + len(result["soft_skills"])
        render_metric_card("Skills Found", str(total_skills), f"{len(result['technical_skills'])} technical / {len(result['soft_skills'])} soft")

    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        st.markdown('<div class="section-card"><h3>Transparent Score Breakdown</h3>', unsafe_allow_html=True)
        bd = result["score_breakdown"]
        render_progress_bar("Skills & Core Competencies", bd["skills_competencies"], SCORE_CRITERIA_MAX["skills_competencies"])
        render_progress_bar("Experience & Quantified Impact", bd["experience_impact"], SCORE_CRITERIA_MAX["experience_impact"])
        render_progress_bar("Education & Credentials", bd["education_credentials"], SCORE_CRITERIA_MAX["education_credentials"])
        render_progress_bar("ATS Formatting & Structure", bd["ats_formatting"], SCORE_CRITERIA_MAX["ats_formatting"])
        render_progress_bar("Role / Job Description Alignment", bd["role_alignment"], SCORE_CRITERIA_MAX["role_alignment"])
        st.caption(result["score_explanation"])
        st.markdown(
            '<div class="disclaimer-banner">Note: Scores are AI-assisted estimates based on resume content and keyword alignment—not a guarantee of hiring.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="section-card"><h3>Candidate Snapshot</h3>', unsafe_allow_html=True)
        st.markdown(f"**Name:** {result['candidate_name']}")
        st.markdown(f"**Role Focus:** {result['current_or_target_role']}")
        st.markdown(f"**Email:** {result['email']}  |  **Phone:** {result['phone']}")
        if result["professional_summary"]:
            st.markdown(f"**AI Summary:** {result['professional_summary']}")
        st.markdown("**Top Technical Skills**")
        render_tags(result["technical_skills"][:12], "tag-tech")
        st.markdown("</div>", unsafe_allow_html=True)


def page_skills_and_profile() -> None:
    """Display extracted technical/soft skills, education, and work experience."""
    result = require_analysis_banner()
    if result is None:
        return

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-card"><h3>Technical Skills</h3>', unsafe_allow_html=True)
        render_tags(result["technical_skills"], "tag-tech", "No technical skills detected.")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="section-card"><h3>Soft Skills</h3>', unsafe_allow_html=True)
        render_tags(result["soft_skills"], "tag-soft", "No soft skills detected.")
        st.markdown("</div>", unsafe_allow_html=True)

    e_col, w_col = st.columns(2)
    with e_col:
        st.markdown('<div class="section-card"><h3>Educational Qualifications</h3>', unsafe_allow_html=True)
        if result["education"]:
            for item in result["education"]:
                st.markdown(f"- {item}")
        else:
            st.info("No educational qualifications were clearly identified.")
        st.markdown("</div>", unsafe_allow_html=True)

    with w_col:
        st.markdown('<div class="section-card"><h3>Work Experience</h3>', unsafe_allow_html=True)
        if result["work_experience"]:
            for item in result["work_experience"]:
                st.markdown(f"- {item}")
        else:
            st.info("No work experience entries were clearly identified.")
        st.markdown("</div>", unsafe_allow_html=True)


def page_job_match() -> None:
    """Display job description comparison, matching skills, and missing keywords."""
    result = require_analysis_banner()
    if result is None:
        return

    jm = result["job_match"]
    if not jm["provided"]:
        st.warning("No job description was entered before running analysis. Paste a job description on **Dashboard & Upload** and re-run **Analyze Resume with Groq AI**.")
        st.markdown('<div class="section-card"><h3>General Missing Skills for Your Target Role</h3>', unsafe_allow_html=True)
        render_tags(result["missing_skills"], "tag-missing", "No major skill gaps flagged.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card("JD Match Percentage", f"{jm['match_percentage']}%", "Role & keyword overlap", highlight=True)
    with m2:
        render_metric_card("Matching Skills", str(len(jm["matching_skills"])), "Found in resume & JD")
    with m3:
        render_metric_card("Missing Keywords", str(len(jm["missing_keywords"])), "Recommended to add naturally")

    st.markdown('<div class="section-card"><h3>Comparison Summary</h3>', unsafe_allow_html=True)
    st.write(jm["summary"] or "Comparison complete.")
    st.progress(jm["match_percentage"] / 100.0)
    st.markdown("</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-card"><h3>Matching Skills</h3>', unsafe_allow_html=True)
        render_tags(jm["matching_skills"], "tag-match", "No direct matches detected.")
        st.markdown("</div>", unsafe_allow_html=True)
    with col_b:
        st.markdown('<div class="section-card"><h3>Missing Skills & Keywords</h3>', unsafe_allow_html=True)
        st.markdown("**Missing Skills**")
        render_tags(jm["missing_skills"], "tag-missing", "No missing skills detected!")
        st.markdown("**Missing Keywords**")
        render_tags(jm["missing_keywords"], "tag-keyword", "No missing keywords detected!")
        st.markdown("</div>", unsafe_allow_html=True)


def page_ats_and_advice() -> None:
    """Display ATS-friendly evaluation, resume improvements, and career advice."""
    result = require_analysis_banner()
    if result is None:
        return

    ats = result["ats_analysis"]
    st.markdown('<div class="section-card"><h3>ATS-Friendly Evaluation</h3>', unsafe_allow_html=True)
    render_progress_bar("ATS Readiness Score", ats["ats_readiness_score"], 100)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**ATS Strengths**")
        for s in ats["strengths"] or ["Clear document text extraction."]:
            st.markdown(f"- {s}")
    with c2:
        st.markdown("**ATS Risks / Issues**")
        for issue in ats["issues"] or ["No major ATS formatting issues detected."]:
            st.markdown(f"- {issue}")
    if ats["recommendations"]:
        st.markdown("**ATS Recommendations**")
        for rec in ats["recommendations"]:
            st.markdown(f"- {rec}")
    st.markdown("</div>", unsafe_allow_html=True)

    s_col, c_col = st.columns(2)
    with s_col:
        st.markdown('<div class="section-card"><h3>Resume Improvement Suggestions</h3>', unsafe_allow_html=True)
        for item in result["improvement_suggestions"] or ["No additional suggestions."]:
            st.markdown(f'<div class="advice-card">{escape(item)}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c_col:
        st.markdown('<div class="section-card"><h3>Personalized Career Advice</h3>', unsafe_allow_html=True)
        for item in result["career_advice"] or ["Continue building portfolio projects aligned with your target role."]:
            st.markdown(f'<div class="advice-card">{escape(item)}</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def page_extracted_and_export() -> None:
    """Display extracted raw PDF text and downloadable evaluation reports."""
    if not st.session_state["resume_text"]:
        st.info("Upload a PDF resume on **Dashboard & Upload** to view extracted text and download reports.")
        return

    st.markdown('<div class="section-card"><h3>Extracted Resume Text</h3>', unsafe_allow_html=True)
    st.caption(
        f"File: {st.session_state['resume_filename']} | Pages: {st.session_state['resume_pages']} | "
        f"Words: {len(st.session_state['resume_text'].split())}"
    )
    st.text_area("Extracted PDF Content", value=st.session_state["resume_text"], height=320, disabled=True)
    st.markdown("</div>", unsafe_allow_html=True)

    result = st.session_state.get("analysis_result")
    if result is not None:
        st.markdown('<div class="section-card"><h3>Download Analysis Report</h3>', unsafe_allow_html=True)
        stem = Path(st.session_state["resume_filename"] or "resume").stem
        txt_report = build_text_report(st.session_state["resume_filename"], result)
        json_report = json.dumps(result, indent=2)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Text Report (.txt)",
                data=txt_report,
                file_name=f"{stem}_ai_analysis.txt",
                mime="text/plain",
                type="primary",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download JSON Report (.json)",
                data=json_report,
                file_name=f"{stem}_ai_analysis.json",
                mime="application/json",
                width="stretch",
            )
        st.markdown("</div>", unsafe_allow_html=True)


def page_setup_and_guide() -> None:
    """Explain architecture, Groq API key configuration, and scoring transparency."""
    st.markdown(
        f"""
        <div class="section-card">
            <h3>How It Works</h3>
            <ul>
                <li><strong>PDF Extraction:</strong> Uses <code>pdfplumber</code> to validate and extract text cleanly from PDF resumes.</li>
                <li><strong>AI Evaluation:</strong> Calls Groq Cloud API using model <code>{GROQ_MODEL}</code> to identify skills, education, work experience, ATS readiness, and personalized suggestions.</li>
                <li><strong>Transparent 100-Point Scoring:</strong> Skills & Competencies (30), Experience & Impact (25), Education & Credentials (15), ATS Formatting (15), and Role Alignment (15).</li>
            </ul>
        </div>
        <div class="section-card">
            <h3>Configuring Your Groq API Key</h3>
            <ul>
                <li><strong>Local Development:</strong> Add <code>GROQ_API_KEY=gsk_...</code> inside your local <code>.env</code> file (never commit <code>.env</code> to GitHub).</li>
                <li><strong>Streamlit Community Cloud:</strong> Open your app dashboard -> <strong>Settings</strong> -> <strong>Secrets</strong> and add:<br/><code>GROQ_API_KEY = "gsk_..."</code></li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Application entry point."""
    load_css()
    init_session_state()

    with st.sidebar:
        st.markdown("## 📄 AI RESUME ANALYZER")
        st.caption(f"Powered by Groq (`{GROQ_MODEL}`)")
        st.markdown("---")
        selected = st.radio("Navigation", NAV_PAGES, key="active_page")
        st.markdown("---")

        key_present = bool(resolve_groq_api_key())
        if key_present:
            st.success("Groq API Key: Configured")
        else:
            st.warning("Groq API Key: Not Found")

        with st.expander("Override Groq API Key (Optional)"):
            st.text_input(
                "Temporary Session Key",
                type="password",
                key="session_api_key",
                placeholder="gsk_...",
                help="Overrides .env / Streamlit Secrets for this browser session only.",
            )

        if st.session_state["resume_filename"]:
            st.info(f"Loaded: {st.session_state['resume_filename']}")
        if st.session_state["analysis_result"] is not None:
            st.success(f"Score: {st.session_state['analysis_result']['estimated_score']} / 100")

    render_hero()

    handlers = {
        "Dashboard & Upload": page_dashboard_and_upload,
        "Skills & Profile": page_skills_and_profile,
        "Job Match & Keywords": page_job_match,
        "ATS & Career Advice": page_ats_and_advice,
        "Extracted Text & Export": page_extracted_and_export,
        "Setup & Guide": page_setup_and_guide,
    }
    handlers[selected]()


if __name__ == "__main__":
    main()
