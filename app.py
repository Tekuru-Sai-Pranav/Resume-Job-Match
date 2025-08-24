import re
import numpy as np
import gradio as gr
from typing import List, Dict, Set
from sentence_transformers import SentenceTransformer, util

try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

def read_pdf_text(file_path: str) -> str:
    if PdfReader is None:
        return ""
    try:
        reader = PdfReader(file_path)
        pages = [p.extract_text() or "" for p in reader.pages]
        return "\n".join(pages)
    except Exception:
        return ""

def clean_text(text: str) -> str:
    text = re.sub(r'\u00A0', ' ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{2,}', '\n', text)
    return text.strip()

def split_sentences(text: str) -> List[str]:
    parts = re.split(r'(?<=[.!?])\s+|\n+|•\s*', text)
    return [p.strip() for p in parts if p and len(p.strip()) > 3][:200]

def embed(texts: List[str]):
    return model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)

def cosine_percent(a, b) -> float:
    score = util.cos_sim(a, b).item() * 100.0
    return round(max(0.0, min(100.0, float(score))), 1)

BASE_SKILLS = [
    "Python", "Java", "C++", "SQL",
    "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
    "PyTorch", "TensorFlow", "scikit-learn",
    "Pandas", "NumPy", "FastAPI", "Flask", "Django",
    "Docker", "Kubernetes", "AWS", "GCP", "Azure", "Git"
]

def detect_skills(text: str, vocab: List[str]) -> Set[str]:
    found = set()
    for skill in vocab:
        if re.search(rf'(?<!\w){re.escape(skill)}(?!\w)', text, flags=re.IGNORECASE):
            found.add(skill)
    return found

def compute_match(resume_text: str, jd_text: str) -> Dict:
    resume_text, jd_text = clean_text(resume_text), clean_text(jd_text)
    emb_resume = embed([resume_text])
    emb_jd = embed([jd_text])
    overall = cosine_percent(emb_resume, emb_jd)

    resume_sents, jd_sents = split_sentences(resume_text), split_sentences(jd_text)
    evidence = []
    if resume_sents and jd_sents:
        E_resume, E_jd = embed(resume_sents), embed(jd_sents)
        sim = util.cos_sim(E_jd, E_resume)
        for i, jd_sent in enumerate(jd_sents):
            j = int(sim[i].argmax().item())
            score = float(sim[i, j].item() * 100.0)
            evidence.append({
                "jd": jd_sent,
                "resume": resume_sents[j],
                "score": round(score, 1)
            })
        evidence.sort(key=lambda x: x["score"], reverse=True)
        evidence = evidence[:5]

    skills_resume = detect_skills(resume_text, BASE_SKILLS)
    skills_jd = detect_skills(jd_text, BASE_SKILLS)
    missing = sorted(list(skills_jd - skills_resume))
    covered = sorted(list(skills_resume & skills_jd))

    return {"overall": overall, "evidence": evidence, "missing": missing, "covered": covered}

EXAMPLE_RESUME = """Final-year CSE student.
Projects: NLP classifier with BERT, URL shortener (React).
Skills: Python, PyTorch, scikit-learn, Pandas, Docker, Git, AWS.
Experience: Intern — Built sentiment model, deployed with FastAPI + Docker.
"""

EXAMPLE_JD = """We are hiring an AI/ML Engineer with:
- Strong Python and ML foundations
- Hands-on with PyTorch, scikit-learn
- REST APIs (FastAPI/Flask)
- Docker and AWS
- Bonus: Kubernetes and MLOps
"""

def analyze(resume_text, resume_pdf, jd_text):
    if not resume_text and resume_pdf is not None:
        resume_text = read_pdf_text(resume_pdf.name)

    if not resume_text or not jd_text:
        return 0.0, "Please provide both Resume and Job Description."

    result = compute_match(resume_text, jd_text)

    evidence_md = "### Evidence (JD ↔ Resume)\n"
    for e in result["evidence"]:
        evidence_md += f"- **JD:** {e['jd']}\n  **Resume:** {e['resume']}  \n  **Score:** {e['score']}%\n\n"

    summary_md = f"**Missing skills:** {', '.join(result['missing']) or 'None 🎉'}\n\n"
    summary_md += f"**Covered skills:** {', '.join(result['covered']) or '(none)'}"

    return result["overall"], evidence_md + "\n" + summary_md

with gr.Blocks(title="Resume ↔ Job Match") as demo:
    gr.Markdown("# 🔎 Resume ↔ Job Match\nPaste your Resume + Job Description to see match score.")
    with gr.Row():
        with gr.Column():
            resume_txt = gr.Textbox(label="Resume Text", value=EXAMPLE_RESUME, lines=12)
            resume_pdf = gr.File(label="Or upload Resume PDF", file_types=[".pdf"])
        with gr.Column():
            jd_txt = gr.Textbox(label="Job Description", value=EXAMPLE_JD, lines=12)
    btn = gr.Button("Analyze")
    score = gr.Number(label="Match Score (%)")
    output = gr.Markdown()
    btn.click(analyze, inputs=[resume_txt, resume_pdf, jd_txt], outputs=[score, output])

if __name__ == "__main__":
    demo.launch()
