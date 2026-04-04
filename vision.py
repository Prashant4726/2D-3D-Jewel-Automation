import os
import json
import base64
import time
import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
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

def preprocess_image(image_path: str) -> str:
    """
    Load image, resize longest side to 1024px preserving aspect ratio,
    convert to RGB.
    If mean pixel value < 80 (dark image): apply CLAHE contrast enhancement
    using cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    If std of pixel values < 30 (low variance = sketch/line drawing):
    enhance contrast by factor 1.4 using PIL ImageEnhance.Contrast
    Encode final image as base64 JPEG at quality=90.
    Return base64 string.
    """
    image = Image.open(image_path).convert('RGB')
    width, height = image.size
    max_dim = max(width, height)
    
    if max_dim > 1024:
        ratio = 1024 / max_dim
        new_size = (int(width * ratio), int(height * ratio))
        # Use simple LANCZOS resampling mapping
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        
    img_arr = np.array(image)
    mean_val = np.mean(img_arr)
    std_val = np.std(img_arr)
    
    if mean_val < 80:
        lab = cv2.cvtColor(img_arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        img_arr = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        image = Image.fromarray(img_arr)
        
    if std_val < 30:
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.4)
        
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def extract_dimensions(front_path: str, side_path: str, top_path: str) -> dict:
    """
     1. Load api_key from env: os.getenv("ANTHROPIC_API_KEY")
         If missing, raise ValueError with clear setup message
     2. Create client: anthropic.Anthropic(api_key=api_key)
    3. Preprocess all 3 images using preprocess_image()
    4. Read prompts/vision_prompt.txt as the user prompt text
    5. Build message with all 3 images as inline_data parts plus the prompt text
       Use: types.Part.from_bytes(data=base64.b64decode(img_b64), 
                                  mime_type="image/jpeg")
    6. Call client.models.generate_content(...)
    7. Parse response:
       - Strip any ```json or ``` wrappers from response.text
       - json.loads() the cleaned text
       - If parse fails, try to extract JSON between first { and last }
    8. Validate and fill defaults:
       - Ensure all top-level keys exist
       - If center_stone.shape is oval/pear/marquise: 
         ensure long_axis_mm != short_axis_mm
       - If any required numeric field is None, fill with jewelry defaults:
         inner_diameter_mm=18.0, band_width_mm=2.5, thickness_mm=1.8
    9. Add raw_response key to dict for debugging
    10. Return final dict
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is missing. Please set it in the .env file.")
        
    client = anthropic.Anthropic(api_key=api_key)
    
    front_b64 = preprocess_image(front_path)
    side_b64 = preprocess_image(side_path)
    top_b64 = preprocess_image(top_path)
    
    with open("prompts/vision_prompt.txt", "r", encoding="utf-8") as f:
        prompt_text = f.read()
        
    model_name = os.getenv("MODEL_NAME", "claude-opus-4-6")
    
    api_retries = max(1, int(os.getenv("ANTHROPIC_API_RETRIES", "4")))
    backoff_seconds = max(0.5, float(os.getenv("ANTHROPIC_RETRY_BACKOFF_SECONDS", "2.0")))

    response = None
    last_exception = None
    for api_attempt in range(1, api_retries + 1):
        try:
            response = client.messages.create(
                model=model_name,
                max_tokens=8192,
                temperature=0.1,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": front_b64}},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": side_b64}},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": top_b64}},
                            {"type": "text", "text": prompt_text}
                        ]
                    }
                ]
            )
            break
        except Exception as exc:
            last_exception = exc
            is_transient = _is_transient_api_error(exc)
            if is_transient and api_attempt < api_retries:
                sleep_s = min(backoff_seconds * (2 ** (api_attempt - 1)), 20.0)
                print(
                    f"Vision API transient error on attempt {api_attempt}/{api_retries}: {exc}. "
                    f"Retrying in {sleep_s:.1f}s..."
                )
                time.sleep(sleep_s)
                continue
            break

    if response is None:
        raise RuntimeError(f"Vision extraction failed after {api_retries} attempts: {last_exception}")
    
    raw_text = response.content[0].text
    if raw_text is None:
        print("DEBUG: Response text is None. Full response object:", response)
        raw_text = ""
        
    cleaned_text = raw_text.strip()
    if cleaned_text.startswith('```json'):
        cleaned_text = cleaned_text[7:]
    if cleaned_text.endswith('```'):
        cleaned_text = cleaned_text[:-3]
    cleaned_text = cleaned_text.strip()
    
    result_dict = None
    try:
        result_dict = json.loads(cleaned_text)
    except json.JSONDecodeError:
        start_idx = cleaned_text.find('{')
        end_idx = cleaned_text.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                result_dict = json.loads(cleaned_text[start_idx:end_idx+1])
            except:
                pass
                
    if not result_dict:
        result_dict = {}
        
    result_dict["raw_response"] = cleaned_text
        
    # Ensure all top-level keys exist
    req_keys = [
        "ring_type", "shank", "center_stone", "prongs", "side_stones", 
        "halo", "head_basket", "symmetry", "proportions", "metal", "confidence"
    ]
    for k in req_keys:
        if k not in result_dict:
            result_dict[k] = {} if k not in ["ring_type", "confidence"] else None
            
    # Validate center_stone shape
    if "center_stone" in result_dict and isinstance(result_dict["center_stone"], dict):
        cs = result_dict["center_stone"]
        shape = cs.get("shape", "")
        if shape in ["oval", "pear", "marquise"]:
            l_axis = cs.get("long_axis_mm")
            s_axis = cs.get("short_axis_mm")
            if l_axis is not None and s_axis is not None and l_axis == s_axis:
                cs["long_axis_mm"] = float(l_axis) + 1.0
                
    # Numeric field defaults
    if "shank" in result_dict and isinstance(result_dict["shank"], dict):
        shank = result_dict["shank"]
        if shank.get("inner_diameter_mm") is None:
            shank["inner_diameter_mm"] = 18.0
        if shank.get("band_width_mm") is None:
            shank["band_width_mm"] = 2.5
        if shank.get("thickness_mm") is None:
            shank["thickness_mm"] = 1.8

    # Keep intricate structure fields present so codegen can use them consistently.
    if "prongs" in result_dict and isinstance(result_dict["prongs"], dict):
        prongs = result_dict["prongs"]
        prongs.setdefault("inward_tilt_degrees", None)
        prongs.setdefault("seat_inset_mm", None)
        prongs.setdefault("stone_contact_level", None)

    if "head_basket" in result_dict and isinstance(result_dict["head_basket"], dict):
        head_basket = result_dict["head_basket"]
        head_basket.setdefault("under_gallery_style", None)
        head_basket.setdefault("under_gallery_depth_mm", None)
        head_basket.setdefault("shoulder_blend", None)
        head_basket.setdefault("head_overlap_with_shank_mm", None)
        head_basket.setdefault("seat_alignment", None)
        head_basket.setdefault("holder_to_shank_joint_type", None)
        head_basket.setdefault("holder_to_shank_gap_mm", None)

    if "center_stone" in result_dict and isinstance(result_dict["center_stone"], dict):
        center_stone = result_dict["center_stone"]
        center_stone.setdefault("facet_definition", None)
        center_stone.setdefault("culet_visibility", None)
        center_stone.setdefault("crown_top_profile", None)
        center_stone.setdefault("table_edge_definition", None)
            
    result_dict["raw_response"] = cleaned_text
    return result_dict
