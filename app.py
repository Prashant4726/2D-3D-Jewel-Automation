import streamlit as st
import os
import tempfile
import subprocess
import json
import time

from vision import extract_dimensions
from codegen import generate_cadquery_code, call_claude_for_repair
from validator import validate_stl

st.set_page_config(layout="wide", page_title="Jewel 3D Automation", page_icon="💍")

# --- Styling ---
st.markdown("""
<style>
.attempt-counter {
    font-size: 2rem;
    font-weight: bold;
    text-align: center;
    padding: 1rem;
    border-radius: 8px;
    background: #1e1e2e;
    color: #cdd6f4;
    margin: 0.5rem 0;
}
.success-box {
    padding: 1rem;
    border-radius: 8px;
    background: #a6e3a1;
    color: #1e1e2e;
    font-weight: bold;
}
.fail-box {
    padding: 1rem;
    border-radius: 8px;
    background: #fab387;
    color: #1e1e2e;
}
.viewer-link-box {
    padding: 1.2rem;
    border-radius: 8px;
    border: 2px solid #89b4fa;
    text-align: center;
    margin: 1rem 0;
}
.viewer-link-box a {
    font-size: 1.1rem;
    font-weight: bold;
    color: #89b4fa;
    text-decoration: none;
}
.upload-section {
    padding: 0.8rem;
    border-radius: 8px;
    border: 1px solid #313244;
    margin-bottom: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# Ensure outputs directory exists
os.makedirs("outputs", exist_ok=True)

# --- Session State Initialization ---
if "ring_data" not in st.session_state:
    st.session_state.ring_data = None
if "attempts" not in st.session_state:
    st.session_state.attempts = []
if "pipeline_complete" not in st.session_state:
    st.session_state.pipeline_complete = False
if "validation_result" not in st.session_state:
    st.session_state.validation_result = None

# --- Helpers ---
def save_uploaded_file(uploaded_file):
    if uploaded_file is None:
        return None
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        f.write(uploaded_file.getbuffer())
        return f.name

def build_repair_prompt(attempt, stderr, code, ring_data):
    error_type = "unknown"
    if "ImportError" in stderr: error_type = "import_error"
    if "BRep_API" in stderr: error_type = "brep_error"
    if "NoneType" in stderr: error_type = "none_type"
    if "StdFail_NotDone" in stderr: error_type = "occt_error"
    if "AttributeError" in stderr: error_type = "attribute_error"

    repair_prompt = f"""
CadQuery code failed on attempt {attempt}.

ERROR TYPE: {error_type}
STDERR (last 2000 chars):
{stderr[-2000:]}

RING SPECIFICATION:
{json.dumps(ring_data, indent=2)[:1500]}

FAILED CODE:
{code}

Fix ALL errors. Specific guidance by error type:
- brep_error: add .clean() after each boolean op, try slightly smaller voids
- none_type: workplane operation returned None, check chain is unbroken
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
    return repair_prompt

# --- Layout ---
left_col, right_col = st.columns([1, 1.5])

with left_col:
    st.markdown("<h1>💍 Jewel 3D Automation</h1>", unsafe_allow_html=True)
    st.markdown("<h3>Upload orthographic ring sketches to generate a 3D model</h3>", unsafe_allow_html=True)
    
    with st.container():
        st.markdown("<div class='upload-section'>", unsafe_allow_html=True)
        st.markdown("📐 **Front View**")
        front_file = st.file_uploader("Upload front view", type=["jpg", "jpeg", "png", "webp"], key="front")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.container():
        st.markdown("<div class='upload-section'>", unsafe_allow_html=True)
        st.markdown("⬆️ **Top View**")
        top_file = st.file_uploader("Upload top view", type=["jpg", "jpeg", "png", "webp"], key="top")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.container():
        st.markdown("<div class='upload-section'>", unsafe_allow_html=True)
        st.markdown("➡️ **Side View**")
        side_file = st.file_uploader("Upload side view", type=["jpg", "jpeg", "png", "webp"], key="side")
        st.markdown("</div>", unsafe_allow_html=True)

    uploaded_count = sum(1 for f in [front_file, top_file, side_file] if f is not None)
    
    if uploaded_count == 0:
        st.markdown("⚪ Waiting for images...")
    elif uploaded_count < 3:
        st.markdown("🟡 Upload all 3 views")
    else:
        st.markdown("🟢 Ready to generate")

    generate_clicked = st.button("🚀 Generate 3D Model", disabled=(uploaded_count < 3))

with right_col:
    if not generate_clicked and not st.session_state.pipeline_complete:
        st.markdown("*3D model output will appear here after generation.*")
    
    if generate_clicked:
        # Reset state for new run
        st.session_state.ring_data = None
        st.session_state.attempts = []
        st.session_state.pipeline_complete = False
        st.session_state.validation_result = None

        # 1. Save uploaded files
        front_path = save_uploaded_file(front_file)
        side_path = save_uploaded_file(side_file)
        top_path = save_uploaded_file(top_file)
        
        try:
            # Stage 1 — Vision Analysis
            with st.status("Analyzing ring sketches with Claude Vision...", expanded=True) as status:
                st.session_state.ring_data = extract_dimensions(front_path, side_path, top_path)
                ring_data = st.session_state.ring_data
                
                # Confidence badge
                conf_data = ring_data.get("confidence", {})
                if isinstance(conf_data, dict):
                    conf = str(conf_data.get("overall", "low")).upper()
                else:
                    conf = str(conf_data).upper()

                badge_color = "green" if conf == "HIGH" else "orange" if conf == "MEDIUM" else "red"
                st.markdown(f"**Confidence Level:** <span style='color:{badge_color}; font-weight:bold'>{conf}</span>", unsafe_allow_html=True)
                
                # Expandable JSON
                with st.expander("View Full Extracted JSON", expanded=False):
                    st.json(ring_data)
                
                # Metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Ring Type", ring_data.get("ring_type", "Unknown"))
                    st.metric("Prong Count", ring_data.get("prongs", {}).get("count", 0))
                with col2:
                    st.metric("Stone Shape", ring_data.get("center_stone", {}).get("shape", "Unknown"))
                    st.metric("Cathedral", str(ring_data.get("shank", {}).get("is_cathedral", False)))
                with col3:
                    st.metric("Inner Diameter", f'{ring_data.get("shank", {}).get("inner_diameter_mm", 0)}mm')
                    st.metric("Side Stones", ring_data.get("side_stones", {}).get("pattern", "None"))
                    
                status.update(label="Vision Analysis Complete", state="complete", expanded=False)

            # Stage 2 — Code Generation
            with st.status("Generating CadQuery script...", expanded=True) as status:
                code = generate_cadquery_code(ring_data)
                line_count = len(code.splitlines())
                st.markdown(f"✓ CadQuery script generated ({line_count} lines)")
                status.update(label="Code Generation Complete", state="complete", expanded=False)

            # Stage 3 — 3D Model Building
            st.markdown("### Building 3D Model...")
            
            max_retries = int(os.getenv("MAX_RETRIES", 3))
            
            for attempt in range(1, max_retries + 1):
                st.markdown(f"<div class='attempt-counter'>Attempt {attempt} / {max_retries}</div>", unsafe_allow_html=True)
                
                with st.spinner("⚙️ Running CadQuery geometry engine..."):
                    attempt_path = f"outputs/attempt_{attempt}.py"
                    with open(attempt_path, "w", encoding="utf-8") as f:
                        f.write(code)
                    
                    # Execute
                    result = subprocess.run(
                        ["python", attempt_path],
                        capture_output=True, text=True, timeout=180
                    )
                    
                    success = (
                        result.returncode == 0 and
                        os.path.exists("outputs/ring.stl") and
                        os.path.getsize("outputs/ring.stl") > 1000
                    )
                    
                    if success:
                        st.markdown(f"<div class='success-box'>✅ Attempt {attempt} — Model generated successfully!</div>", unsafe_allow_html=True)
                        
                        file_size = os.path.getsize("outputs/ring.stl")
                        st.session_state.attempts.append({"status": "success", "attempt": attempt})
                        
                        # Trigger Validation
                        st.session_state.validation_result = validate_stl("outputs/ring.stl", ring_data)
                        break
                    else:
                        st.markdown(f"<div class='fail-box'>⚠️ Attempt {attempt} failed — retrying with corrected code...</div>", unsafe_allow_html=True)
                        with st.expander("See error details"):
                            st.code(result.stderr[-2000:] if result.stderr else "Unknown error")
                        
                        st.session_state.attempts.append({"status": "failed", "attempt": attempt, "error": result.stderr})
                        
                        if attempt < max_retries:
                            repair_prompt = build_repair_prompt(attempt, result.stderr or "", code, ring_data)
                            code = call_claude_for_repair(repair_prompt)
                            
            st.session_state.pipeline_complete = True
            
        except Exception as e:
            st.error(f"Pipeline error: {str(e)}")
            
        finally:
            # Cleanup
            for p in [front_path, side_path, top_path]:
                if p and os.path.exists(p):
                    os.unlink(p)

    # Redisplay results if pipeline is complete (preserves UI across interactions)
    if st.session_state.pipeline_complete:
        if any(a["status"] == "success" for a in st.session_state.attempts):
            val_res = st.session_state.validation_result
            if val_res:
                st.markdown("### Validation Results")
                vc1, vc2, vc3 = st.columns(3)
                vc1.metric("Triangle Count", val_res.get("triangle_count", 0))
                vc2.metric("File Size (KB)", f"{val_res.get('file_size_bytes', 0)/1024:.1f}")
                
                bbox = val_res.get("bounding_box", {})
                vc3.metric("Bounding Box", f"X:{bbox.get('x',0):.1f} Y:{bbox.get('y',0):.1f} Z:{bbox.get('z',0):.1f}")
                
                passed = val_res.get("valid", False)
                if passed:
                    st.success("✅ Output meets sizing requirements!")
                else:
                    st.warning("⚠️ Constraints warning. See logs for details.")

            # Download & Viewer Links
            with open("outputs/ring.stl", "rb") as f:
                st.download_button(
                    label="⬇️ Download ring.stl",
                    data=f.read(),
                    file_name="ring.stl",
                    mime="application/octet-stream"
                )

            st.markdown("""
            <div class='viewer-link-box'>
                <a href='https://trellis3d.co/online-viewer/stl' target='_blank'>
                    🔍 View this model in 3D
                </a>
                <p style="color: #a6adc8; font-size: 0.9em; margin-top: 0.5rem;">
                   Click the link above → upload ring.stl on that page to inspect your 3D model interactively
                </p>
            </div>
            """, unsafe_allow_html=True)
            
    # Bottom Right Info Footer (Always visible after any result)
    if st.session_state.pipeline_complete:
        st.divider()
        st.info("🔍 **Want to inspect your STL model online?** \n\n Visit [trellis3d.co/online-viewer/stl](https://trellis3d.co/online-viewer/stl) — upload your downloaded `.stl` file to view, rotate and inspect it in 3D in your browser.")
