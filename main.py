import json
import re
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import httpx
import config

app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=False,
)

HEAD = {"Authorization": f"Bearer {config.AIPIPE_TOKEN}", "Content-Type": "application/json"}

REQUIRED_KEYS = ["vendor", "currency", "total_amount", "invoice_date", "due_in_days",
                  "is_paid", "priority", "contact_email", "line_items", "item_count"]


async def chat(messages, model=None, max_tokens=1200, retries=3):
    body = {"model": model or "gpt-4o", "messages": messages,
            "temperature": 0, "max_tokens": max_tokens,
            "response_format": {"type": "json_object"}}
    last_err = None
    async with httpx.AsyncClient(timeout=90) as c:
        for attempt in range(retries):
            try:
                r = await c.post(f"{config.AIPIPE_BASE}/chat/completions", headers=HEAD, json=body)
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    continue
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception as e:
                last_err = str(e)
    raise RuntimeError(f"chat failed after {retries} attempts: {last_err}")


def parse_json(s):
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", s).strip()
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {}
        return {}


last_debug_info = {}


@app.get("/")
async def root():
    return {"ok": True, "email": config.EMAIL}


@app.get("/debug")
async def get_debug():
    return last_debug_info


@app.post("/extract")
async def extract(request: Request):
    global last_debug_info
    body = await request.json()
    doc_id = body.get("document_id", "")
    text = body.get("text", "")
    schema = body.get("schema", {})

    last_debug_info = {"document_id": doc_id, "text": text}

    prompt = (
        "You are a strict invoice parser. Read the document and return JSON that "
        "matches this contract EXACTLY (these keys, these types, no extras):\n"
        "- vendor: the biller's proper name, exactly as written (do not add or drop "
        "punctuation that appears in the source).\n"
        "- currency: ISO 4217 code (USD/EUR/GBP/INR/JPY). Infer from words like "
        "'euros'->EUR, '₹'/'rupees'->INR, 'pounds sterling'->GBP, '$'->USD, '¥'->JPY.\n"
        "- total_amount: integer, main unit, NO separators/symbols. The source may "
        "spell it out ('twelve thousand four hundred eighty'->12480), use comma "
        "grouping ('12,480'->12480), Indian grouping ('1,24,800'->124800), or a "
        "'12K' suffix ('12K'->12000).\n"
        "- invoice_date: YYYY-MM-DD, normalized from whatever format appears.\n"
        "- due_in_days: integer ('Net 30'->30, 'payable within 45 days'->45, "
        "'due in two weeks'->14, 'due in one month'->30).\n"
        "- is_paid: boolean ('paid in full'/'payment received'->true, "
        "'awaiting payment'/'unpaid'/'outstanding'->false).\n"
        "- priority: EXACTLY one of low/normal/high/urgent. Read the cue carefully: "
        "'low priority'/'no rush'/'not urgent'/'whenever convenient'->low; "
        "'normal'/'standard'/'routine'->normal; 'high priority'/'important'/"
        "'expedite'->high; 'urgent'/'ASAP'/'immediately'/'critical'->urgent. "
        "Match the EXACT word the text implies; do not default to normal.\n"
        "- contact_email: lowercased, exactly as it appears otherwise.\n"
        "- line_items: array of {sku, quantity, unit_price(integer)} in the EXACT "
        "order they appear in the source text.\n"
        "- item_count: integer = number of line items.\n\n"
        f"SCHEMA HINT: {json.dumps(schema)}\n\nDOCUMENT:\n{text}"
    )

    out = {}
    try:
        raw = await chat([{"role": "user", "content": prompt}], model="gpt-4o", max_tokens=1200)
        last_debug_info["raw_model_output"] = raw
        out = parse_json(raw)
        last_debug_info["parsed_json"] = out
    except Exception as e:
        last_debug_info["exception"] = str(e)
        out = {}

    # --- deterministic post-processing / safety net ---
    if isinstance(out.get("vendor"), str):
        out["vendor"] = out["vendor"].strip()

    if isinstance(out.get("contact_email"), str):
        out["contact_email"] = out["contact_email"].strip().lower()
    else:
        out["contact_email"] = None

    if isinstance(out.get("currency"), str):
        out["currency"] = out["currency"].strip().upper()

    # total_amount: force plain integer
    ta = out.get("total_amount")
    try:
        if isinstance(ta, str):
            ta_clean = re.sub(r"[,\s₹$€£¥]", "", ta)
            m = re.search(r"-?\d+(?:\.\d+)?", ta_clean)
            ta = int(round(float(m.group(0)))) if m else None
        elif isinstance(ta, (int, float)):
            ta = int(round(ta))
        else:
            ta = None
    except Exception:
        ta = None
    out["total_amount"] = ta

    # due_in_days: force plain integer
    dd = out.get("due_in_days")
    try:
        if isinstance(dd, str):
            m = re.search(r"-?\d+", dd)
            dd = int(m.group(0)) if m else None
        elif isinstance(dd, (int, float)):
            dd = int(dd)
        else:
            dd = None
    except Exception:
        dd = None
    out["due_in_days"] = dd

    # is_paid: force boolean
    ip = out.get("is_paid")
    if isinstance(ip, str):
        out["is_paid"] = ip.strip().lower() in ("true", "yes", "paid")
    elif isinstance(ip, bool):
        pass
    else:
        out["is_paid"] = False

    # priority: force valid enum
    if out.get("priority") not in ("low", "normal", "high", "urgent"):
        out["priority"] = "normal"

    # line_items: coerce types, never trust model's item_count
    items = out.get("line_items")
    if not isinstance(items, list):
        items = []
    clean_items = []
    for it in items:
        if not isinstance(it, dict):
            continue
        sku = it.get("sku")
        qty = it.get("quantity")
        price = it.get("unit_price")
        try:
            qty = int(round(float(qty))) if qty is not None else None
        except Exception:
            qty = None
        try:
            if isinstance(price, str):
                pc = re.sub(r"[,\s₹$€£¥]", "", price)
                m = re.search(r"-?\d+(?:\.\d+)?", pc)
                price = int(round(float(m.group(0)))) if m else None
            elif isinstance(price, (int, float)):
                price = int(round(price))
            else:
                price = None
        except Exception:
            price = None
        clean_items.append({"sku": sku, "quantity": qty, "unit_price": price})
    out["line_items"] = clean_items
    out["item_count"] = len(clean_items)  # never trust the model's own count

    # invoice_date: ensure a string (leave format as returned by the model prompt)
    if not isinstance(out.get("invoice_date"), str):
        out["invoice_date"] = None

    last_debug_info["final_result"] = out

    # Guarantee: return exactly the required keys, nothing more, nothing less.
    return {k: out.get(k) for k in REQUIRED_KEYS}
