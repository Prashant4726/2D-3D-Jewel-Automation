# Jewellry 3D Ring Generator

Pipeline to convert 3 orthographic ring photos into 3D CAD models (STL/STEP) using Anthropic Claude and CadQuery.

## Quick Start

1. **Clone the repository**

   ```bash
   git clone https://github.com/yourusername/jewel-3d-automation.git
   cd jewel-3d-automation
   ```

2. **Install dependencies**
   Note: CadQuery is best installed via conda to ensure OpenCASCADE dependencies are correctly configured.

   ```bash
   conda create -n jewel3d python=3.10
   conda activate jewel3d
   conda install -c conda-forge cadquery
   pip install -r requirements.txt
   ```

3. **Get API Key**
   Get your Anthropic API key.

4. **Configure Environment**
   Copy the example environment file and add your key:

   ```bash
   cp .env.example .env
   # Edit .env and set ANTHROPIC_API_KEY=your_key_here
   # MODEL_NAME should remain claude-opus-4-6 for all pipeline steps
   ```

5. **Run**

   ```bash
   python main.py --front samples/ring_front.jpg --side samples/ring_side.jpg --top samples/ring_top.jpg --output outputs
   ```

## Runtime Resilience

- Vision and codegen API calls automatically retry on transient Anthropic errors (timeouts, overloaded, temporary network drops).
- Codegen is fidelity-first: it will perform multiple generation attempts and prefer best-effort model-generated CAD code before using deterministic fallback.
- If codegen still fails after retries (or returns unusable code), a deterministic CadQuery fallback script is used so the pipeline keeps moving.
- The latest successful vision extraction is cached at `outputs/last_vision.json` and auto-reused when vision retries are exhausted.
- Tune behavior via `.env`:
  - `ANTHROPIC_API_RETRIES` (default `4`)
  - `ANTHROPIC_RETRY_BACKOFF_SECONDS` (default `2.0`)
  - `CODEGEN_API_RETRIES` (default `6`)
  - `CODEGEN_RETRY_BACKOFF_SECONDS` (default `3.0`)
  - `CODEGEN_GENERATION_ATTEMPTS` (default `4`)

## Supported Ring Types

- Solitaire
- Halo
- Three Stone
- Eternity
- Bypass

## Troubleshooting

- **CadQuery Install Issues**: If you get BRep or OpenCASCADE errors during installation, ensure you are using `conda install -c conda-forge cadquery`. Do not use pip for CadQuery.
- **BRep Errors executing code**: The generated code may create invalid geometry. The auto-retry mechanism will attempt to repair it automatically.
- **Anthropic Timeout/Overload**: The pipeline now retries automatically and then falls back to deterministic codegen when needed.
- **API Key Issues**: Ensure `ANTHROPIC_API_KEY` is present in your `.env` file and it is valid.
- **Image Requirements**: Provide clear, high-contrast orthographic front, top, and side photos of the ring.
