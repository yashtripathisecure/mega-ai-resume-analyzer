"""
MEGA AI Resume Analyzer - backend
Run:  uvicorn main:app --reload     then open http://localhost:8000

ML used:
  1. TF-IDF + Logistic Regression  -> predicts the best-fit job roles for a resume
  2. TF-IDF cosine similarity      -> matches the resume against a job description
  3. Rule + NLP scoring            -> ATS score, skills gap, suggestions
"""
import io
import re
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import make_pipeline

import extras

BASE = Path(__file__).parent
app = FastAPI(title="MEGA AI Resume Analyzer")
extras.init_db()

# --------------------------------------------------------------------------
# 1. Role classifier (trained at startup on seed data)
#    For better accuracy, replace ROLE_SEED with a real labelled resume dataset
#    (e.g. the "UpdatedResumeDataSet.csv" from Kaggle) and retrain.
# --------------------------------------------------------------------------
ROLE_SEED = {
    "Machine Learning Engineer": [
        "python scikit-learn tensorflow pytorch model training feature engineering deep learning neural networks mlops",
        "built machine learning models, hyperparameter tuning, model deployment, pandas numpy, computer vision nlp",
        "deep learning cnn rnn transformers keras model evaluation accuracy f1 score data preprocessing",
    ],
    "Data Scientist": [
        "data analysis statistics pandas numpy matplotlib seaborn sql hypothesis testing regression visualization",
        "exploratory data analysis predictive modeling a/b testing power bi tableau python r jupyter",
        "statistical modeling clustering classification data cleaning dashboards insights business analytics",
    ],
    "Full Stack Developer": [
        "react javascript html css node.js express mongodb rest api frontend backend responsive web application",
        "built web applications using react, redux, typescript, fastapi, django, postgresql, deployed on vercel",
        "frontend components ui ux tailwind css api integration authentication full stack development",
    ],
    "Backend Developer": [
        "java spring boot microservices rest api sql postgresql mysql redis docker kafka system design",
        "python django flask fastapi database design api development authentication caching scalability",
        "node.js express graphql mongodb orm unit testing ci/cd backend services performance optimization",
    ],
    "Cloud / DevOps Engineer": [
        "aws azure gcp docker kubernetes terraform jenkins ci/cd linux monitoring infrastructure as code",
        "cloud deployment ec2 s3 lambda vpc iam load balancer github actions ansible prometheus grafana",
        "devops pipeline automation containerization helm cloud architecture high availability",
    ],
    "Cyber Security Analyst": [
        "cloud security network security siem penetration testing vulnerability assessment owasp firewall iam",
        "incident response threat detection encryption wireshark nmap burp suite compliance soc analyst",
        "security monitoring risk assessment kali linux cryptography authentication zero trust",
    ],
    "Mobile App Developer": [
        "android kotlin java flutter dart react native ios swift mobile app ui firebase play store",
        "built mobile applications flutter firebase rest api state management material design",
    ],
}

_texts, _labels = [], []
for _role, _docs in ROLE_SEED.items():
    for _d in _docs:
        _texts.append(_d)
        _labels.append(_role)

role_model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english"),
    LogisticRegression(max_iter=1000, C=10),
)
role_model.fit(_texts, _labels)

MODEL_INFO = {"source": "built-in seed data (small)", "accuracy": None, "f1": None}
_csv = BASE / "data" / "resume_dataset.csv"  # columns: Category, Resume
if _csv.exists():
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    _df = pd.read_csv(_csv).dropna(subset=["Category", "Resume"])
    _xtr, _xte, _ytr, _yte = train_test_split(_df["Resume"], _df["Category"], test_size=0.2,
                                              random_state=42, stratify=_df["Category"])
    role_model.fit(_xtr, _ytr)
    _pred = role_model.predict(_xte)
    MODEL_INFO = {"source": f"{_csv.name} ({len(_df)} resumes)",
                  "accuracy": round(accuracy_score(_yte, _pred) * 100, 1),
                  "f1": round(f1_score(_yte, _pred, average="weighted") * 100, 1)}

# --------------------------------------------------------------------------
# 2. Skill dictionary + skills required per role
# --------------------------------------------------------------------------
SKILLS = [
    "python", "java", "c++", "c", "javascript", "typescript", "sql", "r", "go", "kotlin", "swift", "dart",
    "html", "css", "react", "angular", "vue", "node.js", "express", "django", "flask", "fastapi", "spring boot",
    "tailwind", "redux", "next.js", "flutter", "react native", "android",
    "machine learning", "deep learning", "nlp", "computer vision", "scikit-learn", "tensorflow", "pytorch",
    "keras", "pandas", "numpy", "matplotlib", "seaborn", "opencv", "transformers", "llm", "mlops",
    "statistics", "data analysis", "data visualization", "power bi", "tableau", "excel",
    "mysql", "postgresql", "mongodb", "redis", "firebase", "graphql", "rest api",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "jenkins", "ci/cd", "linux", "git",
    "github actions", "ansible", "prometheus", "grafana",
    "cloud security", "network security", "penetration testing", "siem", "owasp", "iam", "cryptography",
    "wireshark", "nmap", "burp suite", "incident response",
    "agile", "microservices", "system design", "unit testing", "data structures", "algorithms",
]

ROLE_SKILLS = {
    "Machine Learning Engineer": ["python", "machine learning", "deep learning", "scikit-learn", "tensorflow",
                                  "pytorch", "pandas", "numpy", "nlp", "computer vision", "docker", "git", "mlops"],
    "Data Scientist": ["python", "sql", "statistics", "pandas", "numpy", "matplotlib", "data visualization",
                       "machine learning", "power bi", "tableau", "data analysis"],
    "Full Stack Developer": ["javascript", "typescript", "react", "node.js", "html", "css", "rest api",
                             "mongodb", "sql", "git", "fastapi", "tailwind"],
    "Backend Developer": ["python", "java", "sql", "postgresql", "rest api", "docker", "redis",
                          "microservices", "system design", "git", "unit testing"],
    "Cloud / DevOps Engineer": ["aws", "docker", "kubernetes", "terraform", "linux", "ci/cd", "jenkins",
                                "github actions", "git", "ansible", "prometheus"],
    "Cyber Security Analyst": ["cloud security", "network security", "penetration testing", "siem", "owasp",
                               "linux", "cryptography", "wireshark", "nmap", "iam", "incident response"],
    "Mobile App Developer": ["flutter", "dart", "kotlin", "android", "firebase", "rest api", "git", "react native"],
}

ACTION_VERBS = [
    "built", "developed", "designed", "implemented", "created", "led", "improved", "optimized", "deployed",
    "automated", "trained", "analyzed", "engineered", "launched", "reduced", "increased", "managed",
    "integrated", "architected", "collaborated", "delivered", "achieved", "solved",
]

SECTION_PATTERNS = {
    "Summary / Objective": r"\b(summary|objective|profile|about me)\b",
    "Education": r"\b(education|academic|b\.?tech|bachelor|university|college|degree)\b",
    "Experience / Internships": r"\b(experience|internship|work history|employment)\b",
    "Projects": r"\b(projects?)\b",
    "Skills": r"\b(skills|technologies|tech stack|technical)\b",
    "Certifications": r"\b(certifications?|certificates?|courses?)\b",
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def extract_text(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join((p.extract_text() or "") for p in reader.pages)
        return text if len(text.strip()) >= 50 else (extras.ocr_pdf(data) or text)
    if name.endswith(".docx"):
        import docx
        doc = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    if name.endswith(".txt"):
        return data.decode("utf-8", "ignore")
    raise HTTPException(400, "Unsupported file type. Upload a PDF, DOCX or TXT file.")


def has_term(text: str, term: str) -> bool:
    pattern = r"(?<![A-Za-z0-9+#])" + re.escape(term) + r"(?![A-Za-z0-9+#])"
    return re.search(pattern, text, re.I) is not None


def find_skills(text: str):
    return [s for s in SKILLS if has_term(text, s)]


def similarity(a: str, b: str) -> float:
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    m = vec.fit_transform([a, b])
    return float(cosine_similarity(m[0], m[1])[0][0])


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def analyze(text: str, jd: str):
    words = re.findall(r"\w+", text)
    word_count = len(words)
    lower = text.lower()

    # --- ML: role prediction
    probs = role_model.predict_proba([text])[0]
    ranked = sorted(zip(role_model.classes_, probs), key=lambda x: -x[1])
    top_roles = [{"role": r, "confidence": round(float(p) * 100, 1)} for r, p in ranked[:3]]
    best_role = ranked[0][0]

    # --- Skills
    found = find_skills(text)
    required = ROLE_SKILLS.get(best_role, [])
    jd_skills = find_skills(jd) if jd.strip() else []
    target = jd_skills or required
    missing = [s for s in target if s not in found]
    matched = [s for s in target if s in found]
    skill_cov = len(matched) / max(len(target), 1)

    # --- ML: JD similarity
    jd_pct, match_method = None, None
    if jd.strip():
        sem, match_method = extras.semantic_similarity(text, jd)
        jd_pct = min(sem / 0.6, 1) if sem is not None else min(similarity(text, jd) / 0.35, 1)

    # --- Sections & contact
    sections = {name: re.search(p, lower) is not None for name, p in SECTION_PATTERNS.items()}
    has_email = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text) is not None
    has_phone = re.search(r"(\+?\d[\d\s-]{8,}\d)", text) is not None
    has_links = re.search(r"(linkedin\.com|github\.com)", lower) is not None

    # --- Impact: action verbs + quantified results
    verbs = sum(1 for v in ACTION_VERBS if has_term(lower, v))
    numbers = len(re.findall(r"\b\d+(\.\d+)?\s?(%|x|\+|k|users|ms|seconds)?", text))
    metrics = len(re.findall(r"\d+\s?%|\d+\s?(users|x|ms|k\b)", lower))

    # --- Score breakdown (100 total)
    core_sections = ["Education", "Projects", "Skills", "Summary / Objective", "Experience / Internships"]
    s_sections = sum(sections[s] for s in core_sections) * 4                      # 20
    s_contact = (5 if has_email else 0) + (3 if has_phone else 0) + (2 if has_links else 0)  # 10
    s_skills = round(min(len(found), 12) / 12 * 20)                               # 20
    s_impact = min(verbs, 8) + min(metrics, 4) * 2                                # 16 max
    s_length = 10 if 250 <= word_count <= 900 else 5 if 120 <= word_count < 250 or 900 < word_count <= 1200 else 0
    if jd_pct is not None:
        s_match = round(jd_pct * 24)                               # 24
    else:
        s_match = round(skill_cov * 24)
    breakdown = {
        "Sections": (s_sections, 20),
        "Contact info": (s_contact, 10),
        "Skills": (s_skills, 20),
        "Impact & action verbs": (s_impact, 16),
        "Length": (s_length, 10),
        "Job match" if jd_pct is not None else "Role skill match": (s_match, 24),
    }
    total = min(sum(v[0] for v in breakdown.values()), 100)

    # --- Suggestions
    tips = []
    for name, ok in sections.items():
        if not ok and name != "Certifications":
            tips.append(f"Add a clear '{name}' section.")
    if not sections["Certifications"]:
        tips.append("Add certifications or online courses to show continuous learning.")
    if not has_email:
        tips.append("Add a professional email address.")
    if not has_phone:
        tips.append("Add a phone number so recruiters can reach you.")
    if not has_links:
        tips.append("Link your GitHub and LinkedIn profiles.")
    if verbs < 5:
        tips.append("Start bullet points with action verbs such as built, deployed, optimized or automated.")
    if metrics < 2:
        tips.append("Quantify results, for example 'improved accuracy to 94%' or 'served 500+ users'.")
    if word_count < 250:
        tips.append("Your resume is short. Expand project descriptions with the problem, tools and result.")
    if word_count > 900:
        tips.append("Your resume is long. Keep it to one or two pages.")
    if missing:
        tips.append("Consider learning or adding: " + ", ".join(missing[:6]) + ".")
    if not tips:
        tips.append("Strong resume. Tailor it to each job description before applying.")

    return {
        "score": total,
        "breakdown": [{"label": k, "score": v[0], "max": v[1]} for k, v in breakdown.items()],
        "top_roles": top_roles,
        "best_role": best_role,
        "jd_match": None if jd_pct is None else round(jd_pct * 100, 1),
        "match_method": match_method,
        "skills_found": found,
        "skills_matched": matched,
        "skills_missing": missing,
        "sections": sections,
        "stats": {"words": word_count, "action_verbs": verbs, "metrics": metrics},
        "suggestions": tips,
    }


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
async def read_resume(f: UploadFile) -> str:
    data = await f.read()
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(400, f"{f.filename} is larger than 5 MB.")
    text = extract_text(f.filename or "", data).strip()
    if len(text) < 50:
        raise HTTPException(400, f"Could not read text from {f.filename}. Try a text-based PDF or DOCX.")
    return text


def user_id(authorization):
    token = (authorization or "").replace("Bearer", "").strip()
    return extras.user_from_token(token) if token else None


@app.post("/api/analyze")
async def analyze_resume(file: UploadFile | None = File(None), text: str = Form(""),
                         job_description: str = Form(""), ai_review: bool = Form(False),
                         authorization: str = Header(None)):
    name = "pasted text"
    if file is not None and file.filename:
        name, text = file.filename, await read_resume(file)
    text = text.strip()
    if len(text) < 50:
        raise HTTPException(400, "Upload a resume or paste at least a few lines of text.")
    result = analyze(text, job_description)
    result.update(extras.enrich(text, job_description, result, SECTION_PATTERNS))
    result["text"] = text
    if ai_review:
        try:
            result["ai_review"] = extras.llm_review(text, job_description) or \
                "AI feedback is off. Set the ANTHROPIC_API_KEY environment variable to enable it."
        except Exception as e:
            result["ai_review"] = f"AI feedback failed: {e}"
    uid = user_id(authorization)
    if uid:
        extras.save_history(uid, name, result)
    return result


@app.post("/api/rank")
async def rank_resumes(files: list[UploadFile] = File(...), job_description: str = Form(...)):
    if not job_description.strip():
        raise HTTPException(400, "Paste a job description to rank resumes against.")
    rows = []
    for f in files[:20]:
        try:
            a = analyze(await read_resume(f), job_description)
            rows.append({"name": f.filename, "score": a["score"], "jd_match": a["jd_match"], "role": a["best_role"],
                         "missing": a["skills_missing"][:5],
                         "rank_score": round(0.6 * a["jd_match"] + 0.4 * a["score"], 1)})
        except HTTPException as e:
            rows.append({"name": f.filename, "error": e.detail, "rank_score": -1})
    rows.sort(key=lambda r: -r["rank_score"])
    return rows


@app.post("/api/compare")
async def compare_resumes(file_a: UploadFile = File(...), file_b: UploadFile = File(...),
                          job_description: str = Form("")):
    a, b = analyze(await read_resume(file_a), job_description), analyze(await read_resume(file_b), job_description)
    pack = lambda n, x: {"name": n, "score": x["score"], "role": x["best_role"], "jd_match": x["jd_match"],
                         "skills": x["skills_found"], "breakdown": x["breakdown"]}
    return {"a": pack(file_a.filename, a), "b": pack(file_b.filename, b), "delta": b["score"] - a["score"],
            "skills_gained": [s for s in b["skills_found"] if s not in a["skills_found"]],
            "skills_lost": [s for s in a["skills_found"] if s not in b["skills_found"]]}


@app.post("/api/export-docx")
async def export_docx(text: str = Form(...)):
    import docx
    d = docx.Document()
    for line in text.splitlines():
        d.add_paragraph(line)
    buf = io.BytesIO()
    d.save(buf)
    buf.seek(0)
    return StreamingResponse(buf, headers={"Content-Disposition": "attachment; filename=resume.docx"},
                             media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


@app.post("/api/register")
def register(email: str = Form(...), password: str = Form(...)):
    try:
        return extras.register(email, password)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/login")
def login(email: str = Form(...), password: str = Form(...)):
    try:
        return extras.login(email, password)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/history")
def history(authorization: str = Header(None)):
    uid = user_id(authorization)
    if not uid:
        raise HTTPException(401, "Log in to see your history.")
    return extras.get_history(uid)


@app.get("/api/model-info")
def model_info():
    return MODEL_INFO


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
