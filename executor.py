import os
import json
import subprocess
import sys
import re
import time
import anthropic
from dotenv import load_dotenv

load_dotenv()

TRANSIENT_API_ERROR_MARKERS = [
    "timeout",
    "timed out",
    "connection",
    "overloaded",
    "rate limit",
    "503",
    "504",
    "529",
    "temporarily unavailable",
]


def _is_transient_api_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_API_ERROR_MARKERS)


def _has_boxy_head_signature(code: str) -> bool:
    low = code.lower()
    boxy_head_regex = re.compile(
        r"head_basket\s*=\s*\((?:.|\n){0,320}?\.rect\([^\n]+\)(?:.|\n){0,160}?\.extrude\([^\n]+\)",
        re.IGNORECASE,
    )
    return bool(boxy_head_regex.search(low))


def _has_shell_inner_cut_signature(code: str) -> bool:
    low = code.lower()
    return (
        "head_basket = (" in low
        and "inner_cut = (" in low
        and "head_basket = head_basket.cut(inner_cut).clean()" in low
        and ".rect(head_length" in low
    )


def _has_beaded_bridge_signature(code: str) -> bool:
    low = code.lower()
    if "sphere(" not in low:
        return False
    return (
        "make_cathedral_arch_loft" in low
        or "make_arch_tube" in low
        or "make_shoulder_bridge" in low
    )


def _fails_visual_fidelity_checks(code: str, ring_data: dict) -> bool:
    shank = ring_data.get("shank", {}) if isinstance(ring_data, dict) else {}
    is_cathedral = bool(shank.get("is_cathedral", False))

    if is_cathedral:
        if _has_boxy_head_signature(code):
            return True
        if _has_shell_inner_cut_signature(code):
            return True
        if _has_beaded_bridge_signature(code):
            return True

    return False

def clean_code(text: str) -> str:
    """Strip ```python, ```, find first import line, return from there"""
    raw_text = text.strip()
    if raw_text.startswith("```python"):
        raw_text = raw_text[9:]
    elif raw_text.startswith("```"):
        raw_text = raw_text[3:]
        
    if raw_text.endswith("```"):
        raw_text = raw_text[:-3]
        
    raw_text = raw_text.strip()
    
    import_idx = raw_text.find("import ")
    if import_idx != -1:
        raw_text = raw_text[import_idx:]
        
    return raw_text.strip()

def execute_with_retry(code: str, ring_data: dict, max_retries: int = 3) -> bool:
    """
    Attempt loop:
    For attempt in range(1, max_retries + 1):
    
    1. Write code to: outputs/attempt_{attempt}.py
    2. Run with subprocess
    3. Check success
    4. If success: return True
    5. If failure, classify error from result.stderr
    6. Build repair prompt
    7. Send repair prompt to Anthropic
    8. After loop ends with no success: Save error report and raise RuntimeError
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is missing in .env file.")
    
    client = anthropic.Anthropic(api_key=api_key)
    api_retries = max(1, int(os.getenv("ANTHROPIC_API_RETRIES", "4")))
    backoff_seconds = max(0.5, float(os.getenv("ANTHROPIC_RETRY_BACKOFF_SECONDS", "2.0")))
    
    for attempt in range(1, max_retries + 1):
        file_path = f"outputs/attempt_{attempt}.py"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(code)
            
        try:
            result = subprocess.run(
                [sys.executable, file_path],
                capture_output=True,
                text=True,
                timeout=180
            )
        except subprocess.TimeoutExpired as e:
            class DummyResult:
                returncode = 1
                stderr = f"TimeoutExpired: {e.timeout} seconds"
                stdout = ""
            result = DummyResult()
            
        success = (
            result.returncode == 0 and 
            os.path.exists("outputs/ring.stl") and
            os.path.getsize("outputs/ring.stl") > 1000
        )

        # Reject style-degraded repairs that technically run but violate visual intent.
        if success and _fails_visual_fidelity_checks(code, ring_data):
            success = False
            result.stderr = (
                (result.stderr or "")
                + "\nVisual fidelity quality gate failed: boxy head basket or beaded bridge signature detected."
            )
        
        if success:
            return True
            
        stderr = result.stderr if result.stderr else ""
        error_type = "unknown"
        if "ImportError" in stderr: error_type = "import_error"
        if "BRep_API" in stderr: error_type = "brep_error"
        if "NoneType" in stderr: error_type = "none_type"
        if "StdFail_NotDone" in stderr: error_type = "occt_error"
        if "AttributeError" in stderr: error_type = "attribute_error"
        
        stdout = result.stdout if result.stdout else ""
        
        repair_prompt = f"""
CadQuery code failed on attempt {attempt}/{max_retries}.

ERROR TYPE: {error_type}
STDERR (last 2000 chars):
{stderr[-2000:]}

STDOUT:
{stdout[-500:]}

RING SPECIFICATION:
{json.dumps(ring_data, indent=2)[:1500]}

FAILED CODE:
{code}

Fix ALL errors. Specific guidance by error type:
- brep_error: add .clean() after each boolean op, try slightly smaller voids (subtract 0.05mm from radius)
- none_type: workplane operation returned None, check chain is unbroken, add null checks
- occt_error: simplify the failing geometry, split complex boolean into smaller steps
- import_error: ensure all imports at top: import cadquery as cq, import math, import numpy as np
- attribute_error: check CadQuery 2.x API, use cq.Workplane() not cq.workplane()

VISUAL FIDELITY CONSTRAINTS (do not violate):
- Preserve cathedral/open-basket jewelry style from original code.
- Do NOT replace the head with a full rectangular box extrusion.
- Do NOT use outer shell + inner_cut subtraction block for the head basket.
- Keep under-stone shank-to-head transition curved and seamless.
- For emerald/princess style, keep open basket architecture (posts/rails/windows), not a solid block.
- Do NOT create cathedral arches or shoulders as many unioned spheres; use smooth sweep/loft solids.
- Prongs must remain inward and seated on stone surface; slight tip overlap is acceptable.

Return ONLY the complete corrected Python script.
No markdown. No explanation.
"""
        model_name = os.getenv("MODEL_NAME", "claude-opus-4-6")
        response = None
        last_exc = None
        for api_attempt in range(1, api_retries + 1):
            try:
                response = client.messages.create(
                    model=model_name,
                    messages=[{"role": "user", "content": repair_prompt}],
                    max_tokens=8192,
                    temperature=0.1
                )
                break
            except Exception as exc:
                last_exc = exc
                is_transient = _is_transient_api_error(exc)
                if is_transient and api_attempt < api_retries:
                    sleep_s = min(backoff_seconds * (2 ** (api_attempt - 1)), 20.0)
                    print(
                        f"Repair API transient error on attempt {api_attempt}/{api_retries}: {exc}. "
                        f"Retrying in {sleep_s:.1f}s..."
                    )
                    time.sleep(sleep_s)
                    continue
                break

        if response is None:
            print(f"Repair API unavailable after retries ({last_exc}); keeping current code for next attempt.")
            continue

        code = clean_code(response.content[0].text)
        
    error_report = {
        "attempts": attempt,
        "last_error": error_type,
        "stderr": stderr[-3000:]
    }
    with open("outputs/error_report.json", "w", encoding="utf-8") as f:
        json.dump(error_report, f, indent=2)
        
    raise RuntimeError(f"Failed after {max_retries} attempts. Check outputs/error_report.json")
