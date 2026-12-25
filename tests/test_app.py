"""Automated tests for AI-Resume-Analyzer."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from groq import APIConnectionError, AuthenticationError, RateLimitError
from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as resume_app


def _make_pdf_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 770
    for line in text.strip().splitlines():
        c.drawString(40, y, line[:95])
        y -= 14
    c.save()
    return buf.getvalue()


SAMPLE_RESUME = """
Aarav Mehta
aarav.mehta@example.com | +91 98765 43210
Summary: Python & AI Engineer with 4 years of experience building NLP and FastAPI services.
Skills: Python, SQL, FastAPI, Streamlit, Docker, AWS, Machine Learning, Git
Experience: Senior AI Engineer at DataPulse Labs (2022 - Present) - Improved NLP accuracy by 18%.
Education: B.Tech in Computer Science, NIT (2016 - 2020)
"""

MOCK_GROQ_JSON = {
    "candidate_name": "Aarav Mehta",
    "email": "aarav.mehta@example.com",
    "phone": "+91 98765 43210",
    "current_or_target_role": "Python & AI Engineer",
    "professional_summary": "Experienced Python & AI engineer focused on NLP and cloud services.",
    "technical_skills": ["Python", "SQL", "FastAPI", "Streamlit", "Docker", "AWS"],
    "soft_skills": ["Communication", "Problem Solving"],
    "education": ["B.Tech in Computer Science, NIT (2016 - 2020)"],
    "work_experience": ["Senior AI Engineer | DataPulse Labs | 2022 - Present"],
    "score_breakdown": {
        "skills_competencies": 26,
        "experience_impact": 21,
        "education_credentials": 13,
        "ats_formatting": 13,
        "role_alignment": 13,
    },
    "score_explanation": "Strong alignment across Python, APIs, and measurable impact.",
    "missing_skills": ["Kubernetes"],
    "improvement_suggestions": ["Add quantified latency metrics on API endpoints."],
    "career_advice": ["Explore Kubernetes orchestration for ML deployments."],
    "ats_analysis": {
        "ats_readiness_score": 88,
        "strengths": ["Standard headings and clean text layout."],
        "issues": ["Could include a GitHub link."],
        "recommendations": ["Add portfolio/GitHub URL in header."],
    },
    "job_match": {
        "match_percentage": 85,
        "matching_skills": ["Python", "FastAPI", "Docker", "AWS"],
        "missing_skills": ["Kubernetes"],
        "missing_keywords": ["CI/CD", "PostgreSQL"],
        "summary": "Strong match for core Python and AI engineering requirements.",
    },
}


def test_pdf_extraction_success():
    pdf_bytes = _make_pdf_bytes(SAMPLE_RESUME)
    text, pages = resume_app.extract_text_from_pdf(pdf_bytes, "resume.pdf")
    assert pages == 1
    assert "Aarav Mehta" in text
    assert "FastAPI" in text


def test_unsupported_file_format():
    with pytest.raises(resume_app.ResumeExtractionError, match="Unsupported file format"):
        resume_app.extract_text_from_pdf(b"hello", "resume.docx")


def test_empty_file_and_empty_pdf():
    with pytest.raises(resume_app.ResumeExtractionError, match="empty"):
        resume_app.extract_text_from_pdf(b"", "empty.pdf")

    zero_page_pdf = _make_pdf_bytes("")
    with pytest.raises(resume_app.ResumeExtractionError, match="zero pages"):
        resume_app.extract_text_from_pdf(zero_page_pdf, "zero.pdf")

    blank_pdf = _make_pdf_bytes("Hello")
    with pytest.raises(resume_app.ResumeExtractionError, match="No meaningful text"):
        resume_app.extract_text_from_pdf(blank_pdf, "blank.pdf")


def test_sample_resume_pdf_readable():
    sample_pdf = PROJECT_ROOT / "assets" / "sample_resume.pdf"
    assert sample_pdf.exists()
    text, pages = resume_app.extract_text_from_pdf(sample_pdf.read_bytes(), sample_pdf.name)
    assert pages >= 1
    assert "Aarav Mehta" in text


def test_invalid_or_corrupted_pdf():
    with pytest.raises(resume_app.ResumeExtractionError, match="Invalid PDF"):
        resume_app.extract_text_from_pdf(b"not a pdf", "bad.pdf")

    with pytest.raises(resume_app.ResumeExtractionError, match="Could not read the PDF"):
        resume_app.extract_text_from_pdf(b"%PDF-1.7 corrupted payload", "corrupt.pdf")


def test_missing_api_key_error():
    with pytest.raises(resume_app.GroqAnalysisError, match="Missing Groq API key"):
        resume_app.analyze_resume_with_groq(SAMPLE_RESUME, "", "")


def test_groq_error_handling_auth_connection_rate_limit():
    fake_req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    fake_resp_401 = httpx.Response(401, request=fake_req)
    fake_resp_429 = httpx.Response(429, request=fake_req)

    with patch.object(resume_app, "Groq") as mock_groq_cls:
        instance = mock_groq_cls.return_value

        instance.chat.completions.create.side_effect = AuthenticationError(
            "Invalid key", response=fake_resp_401, body=None
        )
        with pytest.raises(resume_app.GroqAnalysisError, match="Incorrect Groq API key"):
            resume_app.analyze_resume_with_groq(SAMPLE_RESUME, "", "gsk_bad")

        instance.chat.completions.create.side_effect = APIConnectionError(request=fake_req)
        with pytest.raises(resume_app.GroqAnalysisError, match="Network or timeout error"):
            resume_app.analyze_resume_with_groq(SAMPLE_RESUME, "", "gsk_test")

        instance.chat.completions.create.side_effect = RateLimitError(
            "Rate limit", response=fake_resp_429, body=None
        )
        with pytest.raises(resume_app.GroqAnalysisError, match="rate limit"):
            resume_app.analyze_resume_with_groq(SAMPLE_RESUME, "", "gsk_test")


def test_groq_analysis_and_report_builder():
    mock_completion = MagicMock()
    mock_completion.choices = [MagicMock(message=MagicMock(content=json.dumps(MOCK_GROQ_JSON)))]

    with patch.object(resume_app, "Groq") as mock_groq_cls:
        mock_groq_cls.return_value.chat.completions.create.return_value = mock_completion
        result = resume_app.analyze_resume_with_groq(
            SAMPLE_RESUME,
            resume_app.SAMPLE_JOB_DESCRIPTION,
            "gsk_valid_mock",
        )

    assert result["estimated_score"] == 86
    assert result["job_match"]["provided"] is True
    assert result["job_match"]["match_percentage"] == 85
    assert "Python" in result["technical_skills"]

    report = resume_app.build_text_report("sample_resume.pdf", result)
    assert "AI RESUME ANALYZER" in report
    assert "86 / 100" in report
    assert "JOB DESCRIPTION COMPARISON" in report


def test_streamlit_ui_renders_all_pages():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert not at.exception
    for page in resume_app.NAV_PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on page {page}: {at.exception}"
