# Jewelry 3D Ring Generator

## What this project does
Pipeline: 3 orthographic ring photos → Claude Vision extracts 
dimensions as structured JSON → Claude generates CadQuery Python 
code → execute that code → output ring.stl + ring.step

## Module responsibilities
- vision.py     → preprocess images + call Claude vision → return dict
- codegen.py    → receive dict + call Claude codegen → return Python string
- executor.py   → run generated code string, auto-retry 3x on failure
- validator.py  → verify STL output is valid
- main.py       → CLI orchestrator using rich for progress display

## Critical rules
- Use anthropic SDK
- Auth: client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
- All dimensions in millimeters
- ANTHROPIC_API_KEY comes from .env file only, never hardcoded
- Use one model setting for all scripts: MODEL_NAME=claude-opus-4-6
- Generated CadQuery code must handle complex rings:
  oval/round/emerald stones, cathedral shanks, pave side stones,
  4-prong and 6-prong settings, halo settings
- executor.py retry loop must send error + failed code back to 
  Claude for repair on each retry

## Interfaces between modules
vision.py returns a dict with these top level keys:
ring_type, shank, center_stone, prongs, side_stones, 
halo, head_basket, symmetry, proportions, metal, confidence

codegen.py receives that exact dict and returns a raw Python 
string (no markdown fences) that is valid CadQuery 2.x code

executor.py receives that Python string, writes it to 
outputs/attempt_N.py, runs it with subprocess, captures 
stderr on failure

## Status
[x] requirements.txt
[x] .env.example  
[x] prompts/vision_prompt.txt
[x] prompts/codegen_prompt.txt
[x] vision.py
[x] codegen.py
[x] executor.py
[x] validator.py
[x] main.py
[x] README.md