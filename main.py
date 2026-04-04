import argparse
import os
import sys
import json
import time

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.panel import Panel

import vision
import codegen
import executor
import validator

console = Console()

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


def _is_transient_api_error_message(message: str) -> bool:
    msg = message.lower()
    return any(marker in msg for marker in TRANSIENT_API_ERROR_MARKERS)

def main():
    parser = argparse.ArgumentParser(description="Jewelry 3D Ring Generator")
    parser.add_argument("--front", type=str, required=True, help="Front view image path")
    parser.add_argument("--side", type=str, required=True, help="Side view image path")
    parser.add_argument("--top", type=str, required=True, help="Top view image path")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    parser.add_argument("--verbose", action="store_true", help="Print full extracted JSON and generated code")
    parser.add_argument("--save-code", action="store_true", help="Save generated code to outputs/ring_model.py")
    parser.add_argument("--skip-vision", type=str, help="Optional path to existing JSON file to skip vision step")
    
    # Check if we're running as a script with arguments
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)
        
    args = parser.parse_args()
    
    start_time = time.time()
    
    try:
        # Step 1: Validate inputs
        os.makedirs(args.output, exist_ok=True)
        
        if not args.skip_vision:
            for path in [args.front, args.side, args.top]:
                if not os.path.exists(path):
                    console.print(f"[bold red]✗ Error: Check image path: {path}[/bold red]")
                    sys.exit(1)
        
        # Step 2: Vision (or load JSON)
        vision_cache_path = os.path.join(args.output, "last_vision.json")
        ring_data = None
        if args.skip_vision:
            if not os.path.exists(args.skip_vision):
                console.print(f"[bold red]✗ Error: Check JSON path: {args.skip_vision}[/bold red]")
                sys.exit(1)
            console.print(f"[bold blue]Loading JSON from {args.skip_vision}...[/bold blue]")
            with open(args.skip_vision, "r", encoding="utf-8") as f:
                ring_data = json.load(f)
        else:
            with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
                task = progress.add_task("[cyan]Extracting dimensions with Claude Vision...", total=None)
                try:
                    ring_data = vision.extract_dimensions(args.front, args.side, args.top)
                    with open(vision_cache_path, "w", encoding="utf-8") as f:
                        json.dump(ring_data, f, indent=2)
                except Exception as vision_exc:
                    if _is_transient_api_error_message(str(vision_exc)) and os.path.exists(vision_cache_path):
                        console.print(
                            f"[yellow]Vision request timed out after retries. "
                            f"Using cached extraction: {vision_cache_path}[/yellow]"
                        )
                        with open(vision_cache_path, "r", encoding="utf-8") as f:
                            ring_data = json.load(f)
                    else:
                        raise
                
        if args.verbose:
            clean_ring_data = {k: v for k, v in ring_data.items() if k != "raw_response"}
            console.print(json.dumps(clean_ring_data, indent=2))
            
        table = Table(title="Extracted Ring Dimensions")
        table.add_column("Component", style="cyan")
        table.add_column("Property", style="magenta")
        table.add_column("Value", style="green")
        
        table.add_row("Ring", "Type", str(ring_data.get("ring_type", "N/A")))
        cs = ring_data.get("center_stone", {})
        table.add_row("Center Stone", "Shape", str(cs.get("shape", "N/A")))
        
        shank = ring_data.get("shank", {})
        table.add_row("Shank", "Inner Dia", str(shank.get("inner_diameter_mm", "N/A")))
        table.add_row("Shank", "Cathedral", str(shank.get("is_cathedral", False)))
        
        prongs = ring_data.get("prongs", {})
        table.add_row("Prongs", "Count", str(prongs.get("count", 0)))
        
        side_stones = ring_data.get("side_stones", {})
        table.add_row("Side Stones", "Pattern", str(side_stones.get("pattern", "none")))
        
        console.print(table)
        
        conf = ring_data.get("confidence", {}).get("overall", "low")
        color = "green" if conf == "high" else ("yellow" if conf == "medium" else "red")
        console.print(f"Confidence Level: [bold {color}]{conf.upper()}[/bold {color}]\n")
        
        # Step 3: Code generation
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("[cyan]Generating CadQuery code...", total=None)
            code = codegen.generate_cadquery_code(ring_data)
            
        if args.save_code:
            code_path = os.path.join(args.output, "ring_model.py")
            with open(code_path, "w", encoding="utf-8") as f:
                f.write(code)
            console.print(f"[green]✓[/green] Saved generated code to {code_path}")
            
        if args.verbose:
            console.print("First 50 lines of code:\n" + "\n".join(code.splitlines()[:50]))
            
        # Step 4: Execute with retry
        console.print("\n[cyan]Executing generated code with auto-retry...[/cyan]")
        executor.execute_with_retry(code, ring_data)
        console.print("[green]✓ Execution successful![/green]\n")
        
        # Step 5: Validate output
        stl_path = os.path.join(args.output, "ring.stl")
        console.print(f"[cyan]Validating {stl_path}...[/cyan]")
        val_results = validator.validate_stl(stl_path, ring_data)
        
        if val_results["valid"]:
            console.print("[green]✓ Validation passed![/green]")
        else:
            console.print("[red]✗ Validation failed:[/red]")
            for warn in val_results.get("warnings", []):
                console.print(f"  - {warn}")
                
        # Step 6: Final summary
        elapsed = time.time() - start_time
        bbox = val_results.get("bounding_box", {})
        
        summary_text = (
            f"Output Path:   {stl_path}\n"
            f"File Size:     {val_results.get('file_size_bytes', 0)} bytes\n"
            f"Triangles:     {val_results.get('triangle_count', 0)}\n"
            f"Bounding Box:  X:{bbox.get('x',0):.2f} Y:{bbox.get('y',0):.2f} Z:{bbox.get('z',0):.2f} mm\n"
            f"Elapsed Time:  {elapsed:.2f} seconds"
        )
        
        border_col = "green" if val_results["valid"] else "red"
        console.print("\n", Panel(summary_text, title="Final Summary", border_style=border_col))
        
    except Exception as e:
        err_str = str(e)
        console.print(f"\n[bold red]✗ Fatal Error: {err_str}[/bold red]")
        
        lower_err = err_str.lower()
        if _is_transient_api_error_message(lower_err):
            console.print(
                "[yellow]Suggest: Anthropic endpoint timed out after retries. "
                "Re-run after a short wait; vision will auto-reuse outputs/last_vision.json when available.[/yellow]"
            )
        elif "api_key" in lower_err or "anthropic" in lower_err:
            console.print("[yellow]Suggest: Add ANTHROPIC_API_KEY to your .env file[/yellow]")
        elif "no such file" in lower_err or "check image path" in lower_err:
            # We already print the path directly in Step 1, but just in case:
            console.print(f"[yellow]Suggest: Check image path: {err_str}[/yellow]")
        elif "cadquery" in lower_err:
            console.print("[yellow]Suggest: Run: conda install -c conda-forge cadquery[/yellow]")
        elif "failed after" in lower_err:
            console.print("[yellow]Suggest: Check outputs/error_report.json for details[/yellow]")
        elif "rich" in lower_err:
            console.print("[yellow]Suggest: Install the rich package[/yellow]")
            
        sys.exit(1)

if __name__ == "__main__":
    main()
