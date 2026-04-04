import os
import json
import time
import re
import anthropic
from dotenv import load_dotenv

load_dotenv()

FORBIDDEN_CODE_PATTERNS = [
    "this won't work",
    "todo",
    "keep only largest solid",
    "simple approach",
    "fallback:",
    "pass  #",
]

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


def _has_forbidden_patterns(code: str) -> bool:
    low = code.lower()
    return any(p in low for p in FORBIDDEN_CODE_PATTERNS)


def _is_transient_api_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_API_ERROR_MARKERS)


def _extract_python_code(raw_text: str) -> str:
    text = (raw_text or "").strip()

    if text.startswith("```python"):
        text = text[9:]
    elif text.startswith("```"):
        text = text[3:]

    if text.endswith("```"):
        text = text[:-3]

    text = text.strip()

    # Prefer first import location; if absent, use first plausible code token.
    import_idx = text.find("import ")
    if import_idx != -1:
        text = text[import_idx:]
    else:
        for token in ["spec =", "def ", "shank =", "ring ="]:
            idx = text.find(token)
            if idx != -1:
                text = "import cadquery as cq\nimport math\nimport numpy as np\nfrom cadquery import Vector\n\n" + text[idx:]
                break

    text = text.strip()
    if not text.startswith("import "):
        text = "import cadquery as cq\nimport math\nimport numpy as np\nfrom cadquery import Vector\n\n" + text

    return text.strip()


def _ensure_export_lines(code: str) -> str:
    lines = [line for line in code.splitlines()]
    has_stl = 'cq.exporters.export(ring, "outputs/ring.stl")' in code
    has_step = 'cq.exporters.export(ring, "outputs/ring.step")' in code

    if not has_stl:
        lines.append('cq.exporters.export(ring, "outputs/ring.stl")')
    if not has_step:
        lines.append('cq.exporters.export(ring, "outputs/ring.step")')

    return "\n".join(lines).rstrip() + "\n"


def _looks_like_cadquery_program(code: str) -> bool:
    low = code.lower()
    return (
        "import cadquery as cq" in low
        and ("cq.workplane(" in low or "cq.solid." in low)
        and ("ring =" in low or "metal =" in low)
    )


def _has_boxy_head_signature(code: str) -> bool:
    low = code.lower()
    # Reject scripts that build the head as a full rectangular box extrusion,
    # which causes the under-stone region to look like a block instead of a curved bridge.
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


def _has_sphere_scaffold_signature(code: str) -> bool:
    low = code.lower()
    if "sphere(" not in low:
        return False
    return (
        "make_arch_tube" in low
        or "make_cathedral_arch_loft" in low
        or "make_shoulder_bridge" in low
        or "for i in range" in low and "bridge" in low
    )


def _has_bad_head_height_formula(code: str) -> bool:
    # Reject formulas that lower head top by subtracting overlap.
    patterns = [
        r"head_top_z\s*=\s*shank_top_z\s*\+\s*head_height\s*-\s*head_overlap",
        r"head_top_z\s*=\s*shank_top_z\s*\+\s*head_h\s*-\s*head_overlap",
    ]
    return any(re.search(p, code, flags=re.IGNORECASE) for p in patterns)


def _has_y_axis_cathedral_signature(code: str) -> bool:
    low = code.lower()
    if "def make_cathedral_arch" not in low:
        return False
    # Cathedral supports should live on +/-X sides, not be driven on +/-Y.
    return (
        'workplane("yz")' in low
        or "y_start = side_sign" in low
        or "p0_x = 0.0" in low and "p0_y = y_start" in low
    )


def _build_generic_fallback_code(ring_data: dict) -> str:
    """Build a deterministic CadQuery script when LLM output quality is poor."""
    ring_json = json.dumps(ring_data, indent=2)
    template = """import cadquery as cq
import math
import numpy as np
from cadquery import Vector

spec = __RING_DATA_JSON__


def _get(path, default):
    cur = spec
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
        if cur is None:
            return default
    return cur


# -------------------- Core dimensions --------------------
inner_d = float(_get(["shank", "inner_diameter_mm"], 18.0))
band_width = float(_get(["shank", "band_width_mm"], 2.3))
thickness = float(_get(["shank", "thickness_mm"], 1.8))

inner_r = inner_d / 2.0
outer_r = inner_r + thickness
half_w = band_width / 2.0

# -------------------- Shank --------------------
comfort_arc = thickness * 0.7
shank_profile = (
    cq.Workplane("XY")
    .moveTo(inner_r, -half_w)
    .lineTo(outer_r, -half_w)
    .lineTo(outer_r, half_w)
    .lineTo(inner_r, half_w)
    .threePointArc((inner_r - comfort_arc, 0.0), (inner_r, -half_w))
    .close()
)
shank = shank_profile.revolve(360, (0, 0, 0), (0, 1, 0)).clean()
shank_top_z = outer_r

# -------------------- Head / center stone --------------------
head_h = float(_get(["head_basket", "height_mm"], 6.0))
head_w = float(_get(["head_basket", "width_mm"], 11.0))
head_r = head_w / 2.0

head_overlap = float(_get(["head_basket", "head_overlap_with_shank_mm"], max(0.3, thickness * 0.25)))
head_overlap = max(0.2, min(head_overlap, thickness))

head_top_z = shank_top_z + head_h
basket_base_z = shank_top_z - head_overlap
basket_h = head_h + head_overlap

girdle = float(_get(["center_stone", "girdle_diameter_mm"], 8.0))
girdle_r = girdle / 2.0
seat_depth = float(_get(["center_stone", "seat_depth_mm"], 1.6))
stone_depth = float(_get(["center_stone", "depth_mm"], 5.0))
table_pct = float(_get(["center_stone", "table_percentage"], 57.0))
table_r = max(girdle_r * table_pct / 100.0, 0.3)

seat_z = head_top_z - seat_depth
crown_h = max(girdle_r * 0.25, 0.8)
pav_h = max(stone_depth - seat_depth - crown_h, 1.0)

seat_cyl = (
    cq.Workplane("XY")
    .workplane(offset=seat_z)
    .circle(girdle_r)
    .extrude(seat_depth)
)

pavilion_void = cq.Workplane("XY").add(cq.Solid.makeCone(0.2, girdle_r, pav_h)).translate((0, 0, seat_z - pav_h))
crown_void = cq.Workplane("XY").add(cq.Solid.makeCone(girdle_r, table_r, crown_h)).translate((0, 0, head_top_z))
stone_void = seat_cyl.union(pavilion_void).union(crown_void).clean()

# Faceted center stone (preview)
sc = thickness * 0.03
facet_count = 16
gr = max(girdle_r - sc, 0.2)
tr = max(table_r - sc, 0.12)
cr = max(0.12, 0.2 - sc)

stone_crown = (
    cq.Workplane("XY")
    .workplane(offset=head_top_z)
    .polygon(facet_count, 2 * gr)
    .workplane(offset=crown_h)
    .polygon(facet_count, 2 * tr)
    .loft()
)
stone_pav = (
    cq.Workplane("XY")
    .workplane(offset=head_top_z - pav_h)
    .polygon(facet_count, 2 * cr)
    .workplane(offset=pav_h)
    .polygon(facet_count, 2 * gr)
    .loft()
)
stone_girdle = (
    cq.Workplane("XY")
    .workplane(offset=head_top_z - 0.08)
    .polygon(facet_count, 2 * gr)
    .extrude(0.16)
)
stone_solid = stone_pav.union(stone_girdle).union(stone_crown).clean()

# -------------------- Head basket --------------------
wall = max(0.9, thickness * 0.55)
head_basket = (
    cq.Workplane("XY")
    .workplane(offset=basket_base_z)
    .circle(head_r)
    .extrude(basket_h)
)
head_inner = (
    cq.Workplane("XY")
    .workplane(offset=basket_base_z + wall * 0.5)
    .circle(max(head_r - wall, 0.2))
    .extrude(max(basket_h - wall * 0.5, 0.2))
)
head_basket = head_basket.cut(head_inner).clean()

gallery_h = float(_get(["head_basket", "gallery_height_mm"], 1.8))
gallery_rail = (
    cq.Workplane("XY")
    .workplane(offset=basket_base_z + gallery_h)
    .circle(head_r + 0.1)
    .circle(max(head_r - 0.7, 0.2))
    .extrude(0.7)
)
head_basket = head_basket.union(gallery_rail).clean()

# -------------------- Shoulders (smooth slant) --------------------
shoulders = None
for side in [-1, 1]:
    x0 = side * (inner_r * 0.78)
    x1 = side * (head_r * 0.40)
    z0 = shank_top_z - thickness * 0.06
    z1 = shank_top_z + head_h * 0.52
    shoulder = (
        cq.Workplane("XY")
        .workplane(offset=z0)
        .center(x0, 0)
        .ellipse(thickness * 0.42, band_width * 0.22)
        .workplane(offset=z1 - z0)
        .center(x1 - x0, 0)
        .ellipse(thickness * 0.30, band_width * 0.16)
        .loft(ruled=False)
    )
    shoulders = shoulder if shoulders is None else shoulders.union(shoulder).clean()

# -------------------- Prongs --------------------
prong_count = int(_get(["prongs", "count"], 4))
prong_d = float(_get(["prongs", "prong_diameter_mm"], 1.0))
prong_base_d = float(_get(["prongs", "prong_base_spread_mm"], prong_d * 1.6))
prong_taper = bool(_get(["prongs", "prong_taper"], True))
prong_above = float(_get(["prongs", "height_above_girdle_mm"], 1.4))
seat_inset = float(_get(["prongs", "seat_inset_mm"], 0.2))

if _get(["center_stone", "shape"], "round_brilliant") == "round_brilliant" and prong_count == 4:
    prong_angles = [45, 135, 225, 315]
elif prong_count == 6:
    prong_angles = [0, 60, 120, 180, 240, 300]
else:
    prong_angles = np.linspace(0, 360, prong_count, endpoint=False)

prong_h = prong_above + seat_depth + (0.15 if _get(["prongs", "stone_contact_level"], "partial") == "full" else 0.05)
z_base = head_top_z - seat_depth - seat_inset * 0.5
base_center_r = girdle_r - seat_inset - prong_base_d * 0.45
tip_center_r = base_center_r - max(prong_d * 0.35, 0.25)

all_prongs = None
for a in prong_angles:
    rad = math.radians(float(a))
    bx = base_center_r * math.cos(rad)
    by = base_center_r * math.sin(rad)
    tx = tip_center_r * math.cos(rad)
    ty = tip_center_r * math.sin(rad)
    prong = (
        cq.Workplane("XY")
        .workplane(offset=z_base)
        .center(bx, by)
        .circle(prong_base_d / 2.0)
        .workplane(offset=prong_h)
        .center(tx - bx, ty - by)
        .circle((prong_d / 2.0) * (0.75 if prong_taper else 1.0))
        .loft(ruled=True)
    )
    tip = (
        cq.Workplane("XY")
        .workplane(offset=z_base + prong_h)
        .center(tx, ty)
        .sphere(prong_d * 0.28)
    )
    prong = prong.union(tip).clean()
    all_prongs = prong if all_prongs is None else all_prongs.union(prong).clean()

# -------------------- Halo stones --------------------
halo_stones = None
halo_cuts = []
if bool(_get(["halo", "present"], False)):
    halo_d = float(_get(["halo", "halo_stone_diameter_mm"], 1.2))
    halo_r_stone = halo_d / 2.0
    halo_count = int(_get(["halo", "halo_stone_count"], 12))
    halo_offset = float(_get(["halo", "halo_offset_from_center_mm"], girdle_r + halo_r_stone))
    halo_r = min(halo_offset, head_r - halo_r_stone * 0.65)
    halo_z = head_top_z + halo_r_stone * 0.12

    for a in np.linspace(0, 2 * math.pi, halo_count, endpoint=False):
        hx = halo_r * math.cos(a)
        hy = halo_r * math.sin(a)
        g = halo_r_stone * 0.90
        t = g * 0.55
        c = 0.07
        ch = halo_r_stone * 0.35
        ph = halo_r_stone * 0.55
        hs_crown = (
            cq.Workplane("XY")
            .workplane(offset=halo_z)
            .center(hx, hy)
            .polygon(8, 2 * g)
            .workplane(offset=ch)
            .polygon(8, 2 * t)
            .loft()
        )
        hs_pav = (
            cq.Workplane("XY")
            .workplane(offset=halo_z - ph)
            .center(hx, hy)
            .polygon(8, 2 * c)
            .workplane(offset=ph)
            .polygon(8, 2 * g)
            .loft()
        )
        hstone = hs_crown.union(hs_pav).clean()
        halo_stones = hstone if halo_stones is None else halo_stones.union(hstone).clean()

        seat_cut = (
            cq.Workplane("XY")
            .workplane(offset=head_top_z - halo_r_stone * 0.45)
            .center(hx, hy)
            .circle(halo_r_stone * 0.80)
            .extrude(halo_r_stone * 0.65)
        )
        halo_cuts.append(seat_cut)

# -------------------- Assembly --------------------
head_basket = head_basket.cut(stone_void).clean()
for hc in halo_cuts:
    head_basket = head_basket.cut(hc).clean()

metal = shank.union(shoulders).clean()
metal = metal.union(head_basket).clean()
if all_prongs is not None:
    metal = metal.union(all_prongs).clean()

# Reject disconnected metal instead of silently dropping parts.
if len(metal.solids().vals()) > 1:
    raise RuntimeError("Metal body disconnected: adjust overlaps for shank/head/shoulders/prongs")

ring = metal.union(stone_solid).clean()
if halo_stones is not None:
    ring = ring.union(halo_stones).clean()

if len(ring.solids().vals()) > 1:
    raise RuntimeError("Final ring has disconnected fragments")

cq.exporters.export(ring, "outputs/ring.stl")
cq.exporters.export(ring, "outputs/ring.step")
print("Exported ring.stl and ring.step")
"""
    return template.replace("__RING_DATA_JSON__", ring_json)


def _build_deterministic_fallback_code(ring_data: dict) -> str:
    """Design-agnostic deterministic fallback."""
    return _build_generic_fallback_code(ring_data)

def detect_complexity(ring_data: dict) -> list:
    """
    Returns list of hint strings to append to codegen prompt.
    Check these conditions and add the corresponding hint:
    
    If center_stone.shape in [oval, pear, marquise]:
        hint: "OVAL/NON-ROUND STONE: Use ellipse() for 2D profiles. 
        Orient long axis along X. For pavilion use workplane scaling 
        transform. Ensure long_axis != short_axis in all geometry."
    
    If shank.is_cathedral is True:
        hint: "CATHEDRAL SHANK: Model arch as sweep along bezier path.
        3 control points: shank_side → mid_rise → head_base.
        Create left arch, mirror to right, union both to base ring.
        Do NOT try to revolve the cathedral shape."
    
    If side_stones.pattern == pave:
        hint: "PAVE: Each stone is spherical cut INSIDE the metal.
        arc_radius = inner_r + thickness - stone_diameter*0.4
        Verify: arc_radius - stone_diameter/2 > inner_r + 0.3
        Mirror all cuts across XZ plane for both sides."
    
    If prongs.count > 4:
        hint: "6 PRONGS on oval: East/West at 0/180, 
        NE/NW/SE/SW at 60/120/240/300. 
        Adjust x,y so prongs grip girdle edge not table center."
    
    If halo.present is True:
        hint: "HALO: Use linspace(0, 360, count, endpoint=False) 
        for even distribution. Place stone centers at 
        girdle/2 + halo_offset above head top surface."
    """
    hints = []
    
    center_stone = ring_data.get("center_stone", {})
    if center_stone.get("shape") in ["oval", "pear", "marquise"]:
        hints.append("OVAL/NON-ROUND STONE: Use ellipse() for 2D profiles. \n"
                     "Orient long axis along X. For pavilion use workplane scaling \n"
                     "transform. Ensure long_axis != short_axis in all geometry.")
        
    shank = ring_data.get("shank", {})
    if shank.get("is_cathedral") is True:
        hints.append("CATHEDRAL SHANK: Model arch as sweep along bezier path.\n"
                     "3 control points: shank_side -> mid_rise -> head_base.\n"
                     "Create left arch, mirror to right, union both to base ring.\n"
                     "Do NOT try to revolve the cathedral shape.")
        
    side_stones = ring_data.get("side_stones", {})
    if side_stones.get("pattern") == "pave":
        hints.append("PAVE: Each stone is spherical cut INSIDE the metal.\n"
                     "arc_radius = inner_r + thickness - stone_diameter*0.4\n"
                     "Verify: arc_radius - stone_diameter/2 > inner_r + 0.3\n"
                     "Mirror all cuts across XZ plane for both sides.")
        
    prongs = ring_data.get("prongs", {})
    if prongs.get("count", 0) > 4:
        hints.append("6 PRONGS on oval: East/West at 0/180, \n"
                     "NE/NW/SE/SW at 60/120/240/300. \n"
                     "Adjust x,y so prongs grip girdle edge not table center.")
        
    halo = ring_data.get("halo", {})
    if halo.get("present") is True:
        hints.append("HALO: Use linspace(0, 360, count, endpoint=False) \n"
                     "for even distribution. Seat halo stones into head top (slight embed) and avoid floating stones.\n"
                     "Clamp halo radius inside head width so stones remain around center stone.")

    # Always enforce geometry connectivity and seating constraints.
    hints.append(
        "CONNECTIVITY: Final metal must be one connected solid with no floating fragments.\n"
        "Ensure shoulder/head/basket parts overlap before union.\n"
        "Do not rotate shank independently after creation; keep one global frame.\n"
        "Use correct coordinates: head and shoulder X positions should be near 0 (based on band_width/head_width), not +/-inner_r.\n"
        "Prongs must start inside basket metal and touch center stone slightly.\n"
        "Use seat_inset_mm and inward_tilt_degrees when present.\n"
        "Halo stones must be seated (no floating stones).\n"
        "Never resolve connectivity by keeping only largest solid; preserve shank component."
    )
                     
    return hints

def generate_cadquery_code(ring_data: dict) -> str:
    """
    1. Load api_key from env
    2. Create genai.Client
    3. Get complexity hints from detect_complexity(ring_data)
    4. Read prompts/codegen_prompt.txt
    5. Build full prompt:
       system_context = codegen_prompt_text
       if hints: system_context += "\n\nSPECIAL NOTES FOR THIS RING:\n" + "\n".join(hints)
       user_message = f"Generate CadQuery code for this ring:\n{json.dumps(ring_data, indent=2)}"
    6. Call client.models.generate_content(...)
    7. Clean response:
       - Strip ```python or ``` fences
       - Strip any leading explanation text before "import"
       - Ensure response starts with import statement
       - Ensure last non-empty line contains exporters.export
    8. Return clean Python code string
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is missing. Please set it in the .env file.")
        
    client = anthropic.Anthropic(api_key=api_key)
    
    hints = detect_complexity(ring_data)
    
    with open("prompts/codegen_prompt.txt", "r", encoding="utf-8") as f:
        codegen_prompt_text = f.read()
        
    system_context = codegen_prompt_text
    if hints:
        system_context += "\n\nSPECIAL NOTES FOR THIS RING:\n" + "\n".join(hints)
        
    user_message = f"Generate CadQuery code for this ring:\n{json.dumps(ring_data, indent=2)}"
    
    model_name = os.getenv("MODEL_NAME", "claude-opus-4-6")
    global_api_retries = max(1, int(os.getenv("ANTHROPIC_API_RETRIES", "4")))
    global_backoff_seconds = max(0.5, float(os.getenv("ANTHROPIC_RETRY_BACKOFF_SECONDS", "2.0")))

    # Fidelity-first codegen knobs; defaults wait longer than global values.
    api_retries = max(1, int(os.getenv("CODEGEN_API_RETRIES", str(max(global_api_retries, 6)))))
    backoff_seconds = max(
        0.5,
        float(os.getenv("CODEGEN_RETRY_BACKOFF_SECONDS", str(max(global_backoff_seconds, 3.0))))
    )
    generation_attempts = max(2, int(os.getenv("CODEGEN_GENERATION_ATTEMPTS", "4")))
    
    last_code = ""
    best_effort_model_code = ""
    last_exception = None
    for gen_attempt in range(generation_attempts):
        response = None
        for api_attempt in range(1, api_retries + 1):
            try:
                response = client.messages.create(
                    model=model_name,
                    system=system_context,
                    messages=[{"role": "user", "content": user_message}],
                    max_tokens=8192,
                    temperature=0.05,
                )
                break
            except Exception as exc:
                last_exception = exc
                is_transient = _is_transient_api_error(exc)
                if is_transient and api_attempt < api_retries:
                    sleep_s = min(backoff_seconds * (2 ** (api_attempt - 1)), 20.0)
                    print(
                        f"Codegen API transient error on attempt {api_attempt}/{api_retries}: {exc}. "
                        f"Retrying in {sleep_s:.1f}s..."
                    )
                    time.sleep(sleep_s)
                    continue
                break

        if response is None:
            # Try one more full generation pass, then drop to deterministic fallback.
            continue

        raw_text = response.content[0].text
        code = _extract_python_code(raw_text)
        last_code = code

        is_structurally_ok = (
            _looks_like_cadquery_program(code)
            and not _has_forbidden_patterns(code)
            and not _has_boxy_head_signature(code)
            and not _has_shell_inner_cut_signature(code)
            and not _has_sphere_scaffold_signature(code)
            and not _has_bad_head_height_formula(code)
            and not _has_y_axis_cathedral_signature(code)
        )
        if is_structurally_ok:
            best_effort_model_code = _ensure_export_lines(code)

        # Minimal quality gate to avoid placeholder/hallucinated scaffolding code.
        has_exports = (
            'cq.exporters.export(ring, "outputs/ring.stl")' in code
            and 'cq.exporters.export(ring, "outputs/ring.step")' in code
        )
        if has_exports and is_structurally_ok:
            return code

        user_message = (
            f"Generate CadQuery code for this ring:\n{json.dumps(ring_data, indent=2)}\n\n"
            "Previous output failed quality checks. Regenerate complete production-ready code with these constraints:\n"
            "- No placeholder comments like 'this won't work'\n"
            "- No fallback scaffolding blocks\n"
            "- No 'keep only largest solid' connectivity hack\n"
            "- No pass statements in geometry logic\n"
            "- Must include final STL and STEP export lines exactly\n"
            "- Do NOT build head_basket as a full rectangular box extrusion; use open basket rails/posts and curved under-gallery bridge\n"
            "- Do NOT build head basket as outer shell + inner_cut subtraction block\n"
            "- Do NOT build cathedral arches or shoulders as many spheres; use sweep/loft solid sections\n"
            "- Must compute head_top_z as shank_top_z + head_height (do not subtract head_overlap)\n"
            "- Cathedral arches and shoulders must be on +/-X sides (Y near 0), not on +/-Y sides\n"
            "- Shoulder-head transition under center stone must be curved/spline-based and visually seamless\n"
            "- Claw tips may press slightly into center stone surface (about 0.08-0.18 mm overlap) to look seated\n"
            "- Keep gemstone/head/prong detail high; do not simplify to primitive-only fallback style"
        )

    if best_effort_model_code:
        print("Using best-effort model-generated code for higher visual fidelity.")
        return best_effort_model_code

    if (
        last_code
        and _looks_like_cadquery_program(last_code)
        and not _has_boxy_head_signature(last_code)
        and not _has_shell_inner_cut_signature(last_code)
        and not _has_sphere_scaffold_signature(last_code)
        and not _has_bad_head_height_formula(last_code)
        and not _has_y_axis_cathedral_signature(last_code)
    ):
        print("Using last model-generated code with enforced export lines.")
        return _ensure_export_lines(last_code)

    if last_exception:
        print(f"Using deterministic fallback code after codegen API failures: {last_exception}")
    else:
        print("Using deterministic fallback code after low-quality model outputs.")

    return _build_deterministic_fallback_code(ring_data)
def call_claude_for_repair(prompt: str) -> str:
    """Call the Claude model to repair broken CadQuery code."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is missing. Please set it in the .env file.")
        
    client = anthropic.Anthropic(api_key=api_key)
    model_name = os.getenv("MODEL_NAME", "claude-opus-4-6")
    
    api_retries = max(1, int(os.getenv("ANTHROPIC_API_RETRIES", "4")))
    backoff_seconds = max(0.5, float(os.getenv("ANTHROPIC_RETRY_BACKOFF_SECONDS", "2.0")))

    for api_attempt in range(1, api_retries + 1):
        try:
            response = client.messages.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=8192,
                temperature=0.1
            )
            return _extract_python_code(response.content[0].text)
        except Exception as exc:
            if _is_transient_api_error(exc) and api_attempt < api_retries:
                sleep_s = min(backoff_seconds * (2 ** (api_attempt - 1)), 20.0)
                print(f"Repair API transient error on attempt {api_attempt}/{api_retries}: {exc}. Retrying in {sleep_s:.1f}s...")
                time.sleep(sleep_s)
                continue
            raise RuntimeError(f"Repair failed after {api_retries} attempts: {exc}")
