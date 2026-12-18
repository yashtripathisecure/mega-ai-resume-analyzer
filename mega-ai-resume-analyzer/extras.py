"""Extra features for MEGA AI Resume Analyzer.
Heavy libraries (sentence-transformers, spaCy, Tesseract) are optional and fall back gracefully."""
import hashlib
import os
import re
import secrets
import sqlite3
import time
from collections import Counter
from pathlib import Path

DB_PATH = Path(os.getenv("MEGA_DB", Path(__file__).parent / "mega.db"))

# ---------------------------------------------------------------- semantic match
_st = None


def semantic_similarity(a: str, b: str):
    """Cosine similarity of sentence embeddings. Returns (score, method); score is None if unavailable."""
    global _st
    if _st is None:
        try:
            from sentence_transformers import SentenceTransformer
            _st = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            _st = False
    if not _st:
        return None, "TF-IDF"
    from sentence_transformers import util
    e = _st.encode([a[:4000], b[:4000]], convert_to_tensor=True)
    return max(0.0, float(util.cos_sim(e[0], e[1]))), "semantic embeddings"


# ---------------------------------------------------------------- AI written review
def llm_review(text: str, jd: str = ""):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    import httpx
    prompt = (
        "You are an expert technical recruiter. Review this resume"
        + (" for the job description below" if jd.strip() else "")
        + ".\n1) Give brief feedback per section (summary, education, projects, skills).\n"
        "2) Rewrite the 5 weakest bullet points using a strong action verb and a measurable result. "
        "Never invent facts; use placeholders like [X%] where a number is missing.\n"
        "Use plain text, no markdown.\n\nRESUME:\n" + text[:6000]
        + ("\n\nJOB DESCRIPTION:\n" + jd[:3000] if jd.strip() else "")
    )
    r = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"), "max_tokens": 1400,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=90,
    )
    r.raise_for_status()
    return r.json()["content"][0]["text"]


# ---------------------------------------------------------------- NER
_nlp = None


def entities(text: str):
    global _nlp
    degrees = list(dict.fromkeys(
        d.upper() for d in re.findall(r"\b(B\.?Tech|M\.?Tech|B\.?E|B\.?Sc|M\.?Sc|MBA|BCA|MCA|Ph\.?D)\b", text, re.I)))
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm")
        except Exception:
            _nlp = False
    if _nlp:
        doc = _nlp(text[:5000])
        pick = lambda labels: list(dict.fromkeys(e.text.strip() for e in doc.ents if e.label_ in labels))[:6]
        return {"organizations": pick({"ORG"}), "dates": pick({"DATE"}), "locations": pick({"GPE"}),
                "degrees": degrees, "method": "spaCy NER"}
    years = sorted(set(re.findall(r"\b(?:19|20)\d{2}\b", text)))[:6]
    return {"organizations": [], "dates": years, "locations": [], "degrees": degrees,
            "method": "pattern matching (install spaCy for full NER)"}


# ---------------------------------------------------------------- language, keywords, roadmap, depth
WEAK = ["responsible for", "worked on", "helped", "assisted", "participated in", "tried to", "various",
        "etc", "hardworking", "team player", "hard working"]
STOP = set("the and for with you our are will have this that from your all can who has not but their they work "
           "team role experience skills ability strong job candidate years able must should including".split())

ROADMAP = {
    "pytorch": "Rebuild one of your Keras or TensorFlow models in PyTorch and compare the training curves.",
    "docker": "Containerize one of your FastAPI projects and push the image to Docker Hub.",
    "kubernetes": "Deploy a containerized app on a local cluster with minikube and add a health check.",
    "aws": "Deploy a project on EC2 or Elastic Beanstalk and store its files in S3.",
    "sql": "Design a 3-table schema for one of your projects and write joins and aggregate queries.",
    "git": "Use feature branches and pull requests on one of your repositories.",
    "typescript": "Convert a small React project to TypeScript.",
    "react": "Build a dashboard that calls your own API and shows charts.",
    "nlp": "Train a text classifier and compare TF-IDF against transformer embeddings.",
    "computer vision": "Train a CNN image classifier and report accuracy with a confusion matrix.",
    "mlops": "Track experiments with MLflow and serve the best model behind an API.",
    "statistics": "Run a hypothesis test and a regression on a public dataset and explain the results.",
    "power bi": "Build a dashboard from a public dataset and add a screenshot to your README.",
    "terraform": "Provision a small VM and a storage bucket from code.",
    "ci/cd": "Add a GitHub Actions workflow that runs tests and deploys on every push.",
}


def language_check(text: str):
    low, issues = text.lower(), []
    for w in WEAK:
        n = len(re.findall(r"\b" + re.escape(w) + r"\b", low))
        if n:
            issues.append(f"Replace the weak phrase '{w}' ({n}x) with a strong action verb.")
    passive = len(re.findall(r"\b(?:was|were|been|being)\s+\w+ed\b", low))
    if passive >= 2:
        issues.append(f"{passive} passive-voice phrases found. Use active voice, for example 'Built X' not 'X was built'.")
    if len(re.findall(r"\b(?:i|my|me)\b", low)) > 3:
        issues.append("Avoid first-person words (I, my, me) in resume bullets.")
    return issues


def jd_keywords(jd: str, text: str):
    words = [w for w in re.findall(r"[a-zA-Z][a-zA-Z+#.]{2,}", jd.lower()) if w not in STOP]
    top = [w for w, _ in Counter(words).most_common(25)]
    low = text.lower()
    return {"present": [w for w in top if w in low], "missing": [w for w in top if w not in low]}


def roadmap(missing):
    return [{"skill": s, "plan": ROADMAP.get(s, f"Build a small project with {s} and add it to your GitHub.")}
            for s in missing[:6]]


def section_depth(text: str, patterns: dict):
    low, pos = text.lower(), []
    for name, p in patterns.items():
        m = re.search(p, low)
        if m:
            pos.append((m.start(), name))
    pos.sort()
    out = {}
    for i, (start, name) in enumerate(pos):
        end = pos[i + 1][0] if i + 1 < len(pos) else len(text)
        out[name] = min(round(len(text[start:end].split()) / 50 * 100), 100)  # 50 words = full depth
    return out


def enrich(text: str, jd: str, result: dict, patterns: dict):
    return {
        "language": language_check(text),
        "roadmap": roadmap(result["skills_missing"]),
        "entities": entities(text),
        "depth": section_depth(text, patterns),
        "keywords": jd_keywords(jd, text) if jd.strip() else None,
    }


# ---------------------------------------------------------------- OCR
def ocr_pdf(data: bytes) -> str:
    try:
        import pytesseract
        from pdf2image import convert_from_bytes
        return "\n".join(pytesseract.image_to_string(img) for img in convert_from_bytes(data, dpi=200)[:3])
    except Exception:
        return ""


# ---------------------------------------------------------------- accounts + history (SQLite)
def _db():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with _db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE, salt BLOB, pw BLOB);
        CREATE TABLE IF NOT EXISTS tokens(token TEXT PRIMARY KEY, user_id INTEGER);
        CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, user_id INTEGER, created REAL,
            filename TEXT, score INTEGER, role TEXT, jd_match REAL);
        """)


def _hash(pw: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 200_000)


def register(email: str, pw: str):
    email = email.strip().lower()
    if "@" not in email or len(pw) < 6:
        raise ValueError("Enter a valid email and a password of at least 6 characters.")
    salt = secrets.token_bytes(16)
    try:
        with _db() as c:
            c.execute("INSERT INTO users(email, salt, pw) VALUES(?,?,?)", (email, salt, _hash(pw, salt)))
    except sqlite3.IntegrityError:
        raise ValueError("This email is already registered. Log in instead.")
    return login(email, pw)


def login(email: str, pw: str):
    email = email.strip().lower()
    with _db() as c:
        u = c.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if not u or not secrets.compare_digest(u["pw"], _hash(pw, u["salt"])):
            raise ValueError("Wrong email or password.")
        token = secrets.token_urlsafe(32)
        c.execute("INSERT INTO tokens VALUES(?,?)", (token, u["id"]))
    return {"token": token, "email": email}


def user_from_token(token: str):
    with _db() as c:
        r = c.execute("SELECT user_id FROM tokens WHERE token=?", (token,)).fetchone()
    return r["user_id"] if r else None


def save_history(uid: int, filename: str, a: dict):
    with _db() as c:
        c.execute("INSERT INTO history(user_id, created, filename, score, role, jd_match) VALUES(?,?,?,?,?,?)",
                  (uid, time.time(), filename, a["score"], a["best_role"], a["jd_match"]))


def get_history(uid: int):
    with _db() as c:
        rows = c.execute("SELECT created, filename, score, role, jd_match FROM history "
                         "WHERE user_id=? ORDER BY created", (uid,)).fetchall()
    return [dict(r) for r in rows]
