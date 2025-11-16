# app.py
import os
import io
import json
import re
import time
import requests
import streamlit as st
from typing import List
from dotenv import load_dotenv
import pdfplumber
import docx2txt

load_dotenv()

# ---------------- CONFIG ----------
HF_API_TOKEN = os.getenv("HF_API_TOKEN")  # if present, prefer Hugging Face Inference API
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-3B-Instruct")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "1024"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "120"))

# ---------------- TRY TO LOAD TRANSFORMERS (FALLBACK) -----
tokenizer = None
model = None
pipeline_obj = None
transformer_error = None
use_transformers_fallback = False

if not HF_API_TOKEN:
    # If no HF token present, attempt to load local transformers model (may be heavy)
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        import torch

        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(HF_MODEL, trust_remote_code=True, device_map="auto", low_cpu_mem_usage=True)
        use_transformers_fallback = True
    except Exception as e:
        transformer_error = str(e)
        try:
            # final fallback: pipeline (may still download)
            pipeline_obj = pipeline("text-generation", model=HF_MODEL, trust_remote_code=True, device=0 if __import__("torch").cuda.is_available() else -1)
            use_transformers_fallback = True
        except Exception as e2:
            transformer_error = f"{transformer_error}\nFallback pipeline error: {e2}"
            use_transformers_fallback = False

# ---------------- HELPERS ----------------
def extract_text_from_file(file) -> str:
    name = file.name.lower()
    data = file.read()
    if name.endswith(".pdf"):
        try:
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                return "\n".join(p.extract_text() or "" for p in pdf.pages)
        except Exception:
            return data.decode(errors="ignore")
    if name.endswith(".docx") or name.endswith(".doc"):
        try:
            return docx2txt.process(io.BytesIO(data))
        except Exception:
            return data.decode(errors="ignore")
    try:
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return ""

def simple_regex_extract(text):
    email = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    phone = re.search(r"(\+?\d[\d\-\s]{6,}\d)", text)
    return (email.group(0) if email else None, phone.group(0) if phone else None)

def chunk_text(text: str, max_chars: int = 10000):
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks = []
    cur = ""
    for p in paragraphs:
        if len(cur) + len(p) + 2 <= max_chars:
            cur += ("\n\n" if cur else "") + p
        else:
            if cur:
                chunks.append(cur)
            if len(p) > max_chars:
                for i in range(0, len(p), max_chars):
                    chunks.append(p[i:i+max_chars])
                cur = ""
            else:
                cur = p
    if cur:
        chunks.append(cur)
    return chunks

# Prompt builder (same as your original)
def build_prompt_for_candidate(job_description: str, resume_texts: dict, threshold: float = 0.6) -> str:
    schema = {
      "candidate_rankings": [
        "NAME: RANKING (High/Medium/Low) - Rationale (1-2 sentences explaining the fit against the JD)."
      ],
      "skill_matches": {
        "KEY_SKILL_1_FROM_JD": ["Candidate Name"],
      },
      "interview_recommendations": [
        "NAME: Key discussion point with reasoning (1 sentence)."
      ],
      "hiring_insights": [
        "Insight 1"
      ],
      "match_score": "numeric between 0 and 1 representing fraction of JD skills matched (float)."
    }

    example = {
"candidate_rankings": [
"Alice: High - Strong match on SQL, Python and Power BI; 4 years relevant experience."
],
"skill_matches": {"SQL": ["Alice"], "Python": ["Alice"], "Power BI": ["Alice"]},
"interview_recommendations": ["Alice: Ask about dashboard refresh strategies."],
"hiring_insights": ["Alice: Ready for mid-level Data Analyst role."],
"match_scores": {"Alice": 0.83},
"shortlist": ["Alice"]
}
    
    resumes_block = "\n\n".join([f"---\nCandidate: {name}\n\n{txt}" for name, txt in resume_texts.items()])

    prompt = f"""
You are an expert recruitment analyst. RETURN ONLY valid JSON exactly matching the SCHEMA described.

INSTRUCTIONS (must follow):
1) From the Job Description below, EXTRACT 5-7 absolutely critical skills/requirements. Use them as keys under "skill_matches".
2) For EACH candidate provided, compute a numeric "match_score" between 0 and 1 representing fraction of extracted JD skills matched (0=no skills, 1=all skills).
3) Use these match_scores to assign ranking:
   - match_score >= {threshold} => "High"
   - 0.4 <= match_score < {threshold} => "Medium"
   - match_score < 0.4 => "Low"
4) Produce concise rationales (1-2 sentences) in candidate_rankings.
5) Include interview_recommendations ONLY for High or Medium candidates.
6) Provide "shortlist" as ALL candidates with match_score >= {threshold}. Do NOT limit to top N. If no candidate meets the threshold, return an empty shortlist list.
7) DO NOT invent skills beyond JD unless marking them as "inferred". No extra

SCHEMA:
{json.dumps(schema, indent=2)}

EXAMPLE:
{json.dumps(example, indent=2)}

--- JOB DESCRIPTION:
{job_description}

--- CANDIDATE:
{resumes_block}

**BEGIN JSON OUTPUT NOW:**
"""
    return prompt.strip()

# ---------------- INFERECE: Hugging Face Inference API ----------------
def call_hf_inference(prompt: str, model: str = HF_MODEL, max_new_tokens: int = MAX_NEW_TOKENS, timeout: int = REQUEST_TIMEOUT) -> str:
    """
    Calls Hugging Face Inference API (text generation).
    Returns generated text (string) or raises on error.
    """
    if not HF_API_TOKEN:
        raise RuntimeError("HF_API_TOKEN not set; cannot call Hugging Face Inference API.")

    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "inputs": prompt,
        "options": {"use_cache": False, "wait_for_model": True},
        "parameters": {"max_new_tokens": max_new_tokens, "temperature": 0.0}
    }
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    resp = r.json()
    
    if isinstance(resp, list) and resp and "generated_text" in resp[0]:
        return resp[0]["generated_text"]
   
    if isinstance(resp, dict) and "generated_text" in resp:
        return resp["generated_text"]
    
    if isinstance(resp, dict) and resp.get("error"):
        raise RuntimeError(f"Hugging Face API error: {resp.get('error')}")
    # fallback: stringify
    return json.dumps(resp)

# ---------------- FALLBACK: transformers local/pipeline ----------------
def call_transformers_inference(prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    if tokenizer is None and pipeline_obj is None:
        raise RuntimeError(f"No transformers backend available. Details: {transformer_error}")
    # prefer tokenizer+model generation if available
    if model is not None and tokenizer is not None:
        try:
            messages = [{"role": "user", "content": prompt}]
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=0.0)
            gen = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            return gen
        except Exception as e:
            # if generation fails, try pipeline
            print("transformers model.generate failed, trying pipeline:", e)

    if pipeline_obj is not None:
        try:
            res = pipeline_obj(prompt, max_new_tokens=max_new_tokens, do_sample=False, return_full_text=False)
            if isinstance(res, list) and res and isinstance(res[0], dict) and "generated_text" in res[0]:
                return res[0]["generated_text"]
            return str(res)
        except Exception as e:
            raise RuntimeError(f"transformers pipeline failed: {e}")

    raise RuntimeError("No available transformers backend succeeded.")

# ---------------- PARSING / MERGE / VALIDATION (reuse your functions) ----------------
def parse_json_loose(text: str) -> dict:
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        s = text.find("{")
        e = text.rfind("}")
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(text[s:e+1])
            except json.JSONDecodeError:
                pass
    return {}

def merge_results(list_of_dicts: List[dict]) -> dict:
    merged = {
        "candidate_rankings": [],
        "skill_matches": {},
        "interview_recommendations": [],
        "hiring_insights": [],
        "match_scores": {}
    }
    for d in list_of_dicts:
        if not isinstance(d, dict):
            continue
        cr = d.get("candidate_rankings")
        if cr:
            if isinstance(cr, list):
                merged["candidate_rankings"].extend(cr)
            else:
                merged["candidate_rankings"].append(cr)
        sm = d.get("skill_matches") or {}
        for skill, names in sm.items():
            merged.setdefault("skill_matches", {})
            merged["skill_matches"].setdefault(skill, [])
            for n in names:
                if n not in merged["skill_matches"][skill]:
                    merged["skill_matches"][skill].append(n)

        ir = d.get("interview_recommendations") or []
        if isinstance(ir, list):
            for x in ir:
                if x not in merged["interview_recommendations"]:
                    merged["interview_recommendations"].append(x)
        hi = d.get("hiring_insights") or []
        if isinstance(hi, list):
            for x in hi:
                if x not in merged["hiring_insights"]:
                    merged["hiring_insights"].append(x)
                                
        ms = d.get("match_scores") or d.get("match_score")
        if isinstance(ms, dict):
            for name, val in ms.items():
                merged["match_scores"][name] = float(val)
    return merged

def compute_skill_scores_from_merged(merged: dict) -> dict:
    skill_matches = merged.get("skill_matches", {})
    candidates = set()
    for v in skill_matches.values():
        for name in v:
            candidates.add(name)
    counts = {c: 0 for c in candidates}
    for skill, names in skill_matches.items():
        for n in names:
            counts[n] = counts.get(n, 0) + 1
    total_skills = max(1, len(skill_matches.keys()))
    scores = {c: (counts.get(c, 0), counts.get(c, 0) / total_skills) for c in counts}
    for c in list(scores.keys()):
        if c in merged.get("match_scores", {}):
            scores[c] = (scores[c][0], float(merged["match_scores"][c]))
    return scores

def validate_and_fix(merged: dict, candidate_names: List[str]) -> dict:
    merged.setdefault("candidate_rankings", [])
    merged.setdefault("skill_matches", {})
    merged.setdefault("interview_recommendations", [])
    merged.setdefault("hiring_insights", [])
    merged.setdefault("match_scores", {})

    existing_names = []
    for r in merged["candidate_rankings"]:
        m = re.match(r"\s*([^:]+):\s*(High|Medium|Low)", r, flags=re.IGNORECASE)
        if m:
            existing_names.append(m.group(1).strip())

    for name in candidate_names:
        if name not in existing_names:
            score = merged["match_scores"].get(name)
            if score is None:
                continue
            if score >= 0.6:
                rank = "High"
            elif score >= 0.4:
                rank = "Medium"
            else:
                rank = "Low"
            merged["candidate_rankings"].append(f"{name}: {rank} - match_score={score:.2f}")

    allowed = set()
    for r in merged["candidate_rankings"]:
        m = re.match(r"\s*([^:]+):\s*(High|Medium|Low)", r, flags=re.IGNORECASE)
        if m and m.group(2).lower() in ("high", "medium"):
            allowed.add(m.group(1).strip())

    filtered_recs = []
    for rec in merged.get("interview_recommendations", []):
        m = re.match(r"\s*([^:]+):", rec)
        if m and m.group(1).strip() in allowed:
            filtered_recs.append(rec)
    merged["interview_recommendations"] = filtered_recs

    merged["candidate_rankings"] = list(dict.fromkeys(merged["candidate_rankings"]))
    merged["hiring_insights"] = list(dict.fromkeys(merged.get("hiring_insights", [])))
    return merged

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="Resume Parser (HF Inference API)", layout="wide")
st.title("📄 Resume Parser — Hugging Face Inference API (with transformers fallback)")

st.markdown(
    "- If `HF_API_TOKEN` is set in `.env`, the app will call the Hugging Face Inference API.\n"
    "- If no token, it will try to load a local transformer model (may be heavy)."
)

if transformer_error:
    st.warning("Transformer backend initialization issue (shown for debugging).")
    st.code(transformer_error)

if HF_API_TOKEN:
    st.success("HF_API_TOKEN found — using Hugging Face Inference API for generation.")
else:
    st.info("No HF_API_TOKEN found — will try transformers local/pipeline fallback (may fail if model unavailable).")

job_description = st.text_area("📋 Job Description (required for JD-aligned output)", height=160, placeholder="Paste job description (required for JD-focused matching)")
uploaded_files = st.file_uploader("📂 Upload Resumes (PDF/DOCX/TXT) — multiple allowed", type=["pdf", "docx", "txt"], accept_multiple_files=True)
threshold = st.slider("Shortlist threshold (match fraction)", min_value=0.1, max_value=1.0, value=0.6, step=0.05)

resume_texts = {}
if uploaded_files:
    for f in uploaded_files:
        resume_texts[f.name.split(".")[0]] = extract_text_from_file(f)

if resume_texts:
    st.write("Detected resumes:", list(resume_texts.keys()))
else:
    st.write("No resumes uploaded yet.")

if st.button("Analyze"):
    if not job_description.strip():
        st.error("Please provide a Job Description for JD-aligned matching.")
    elif not resume_texts:
        st.error("Provide at least one resume (upload or paste) to analyze.")
    else:
        with st.spinner("Running model inference..."):
            prompt_all = build_prompt_for_candidate(job_description, resume_texts, threshold=threshold)
            raw = None
            # prefer HF Inference API if token available
            if HF_API_TOKEN:
                try:
                    raw = call_hf_inference(prompt_all, model=HF_MODEL, max_new_tokens=MAX_NEW_TOKENS, timeout=REQUEST_TIMEOUT)
                except Exception as e:
                    st.error(f"Hugging Face Inference API failed: {e}")
                    raw = None

            # if HF failed or no token, try transformers fallback
            if raw is None and use_transformers_fallback:
                try:
                    raw = call_transformers_inference(prompt_all, max_new_tokens=MAX_NEW_TOKENS)
                except Exception as e:
                    st.error(f"Transformers fallback failed: {e}")
                    raw = None

            parsed = parse_json_loose(raw) if raw else {}
            if not parsed:
                st.warning("Model returned non-JSON or unparsable output. Showing raw preview (first 3000 chars):")
                st.text(raw[:3000] if raw else "(no raw output)")
                parsed = {}

            parsed.setdefault("candidate_rankings", [])
            parsed.setdefault("skill_matches", {})
            parsed.setdefault("interview_recommendations", [])
            parsed.setdefault("hiring_insights", [])
            parsed.setdefault("match_scores", {})
            parsed.setdefault("shortlist", [])

            merged = merge_results([parsed])
            scores = compute_skill_scores_from_merged(merged)

            final_shortlist = parsed.get("shortlist") or []
            if not final_shortlist:
                final_shortlist = [name for name, (count, frac) in scores.items() if frac >= threshold]

            merged = validate_and_fix(merged, list(resume_texts.keys()))

            existing = [re.match(r"\s*([^:]+):", r).group(1).strip() for r in merged.get("candidate_rankings", []) if re.match(r"\s*([^:]+):", r)]
            for name in resume_texts.keys():
                if name not in existing:
                    sc = scores.get(name, (0, 0.0))[1]
                    if sc > 0:
                        if sc >= threshold:
                            rank = "High"
                        elif sc >= 0.4:
                            rank = "Medium"
                        else:
                            rank = "Low"
                        merged["candidate_rankings"].append(f"{name}: {rank} - (auto-assigned)")

            st.success("✅ Analysis complete")
            st.subheader("Model-produced / merged JSON")
            st.json(merged)

            st.subheader("Final Shortlist (threshold-based)")
            st.write(f"Threshold = {threshold}")
            st.write(final_shortlist)

            st.subheader("Scores (match_count, fraction)")
            st.write(scores)

            st.subheader("Quick field checks")
            for name, txt in resume_texts.items():
                em, ph = simple_regex_extract(txt)
                st.write(f"- {name}: email={em} | phone={ph}")
