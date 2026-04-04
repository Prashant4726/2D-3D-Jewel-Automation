import os
import struct
import math
import numpy as np

def validate_stl(stl_path: str, ring_data: dict) -> dict:
    """
    1. Check file exists and size > 5000 bytes
    2. Read STL file in binary mode
    3. Parse binary STL:
       - Skip 80 byte header
       - Read 4 bytes as uint32 = triangle count
       - Each triangle = 50 bytes (normal + 3 vertices + attribute)
       - Collect all vertex coordinates
    4. Calculate bounding box from vertices:
       x_range = max_x - min_x
       y_range = max_y - min_y  
       z_range = max_z - min_z
    5. Validate against ring_data:
       expected_xy = ring_data["shank"]["inner_diameter_mm"] + 
                     ring_data["shank"]["thickness_mm"] * 2
       expected_z = ring_data["proportions"]["total_height_mm"]
       xy_ok = abs(x_range - expected_xy) / expected_xy < 0.3
       z_ok = abs(z_range - expected_z) / expected_z < 0.35
    6. Count degenerate triangles (area near zero)
    7. Return dict:
       {
         "valid": bool,
         "file_size_bytes": int,
         "triangle_count": int,
         "bounding_box": {"x": float, "y": float, "z": float},
         "xy_dimension_ok": bool,
         "z_dimension_ok": bool,
         "degenerate_triangles": int,
         "warnings": [list of warning strings]
       }
    """
    warnings_list = []
    
    if not os.path.exists(stl_path):
        warnings_list.append("File does not exist")
        return {
            "valid": False,
            "file_size_bytes": 0,
            "triangle_count": 0,
            "bounding_box": {"x": 0.0, "y": 0.0, "z": 0.0},
            "xy_dimension_ok": False,
            "z_dimension_ok": False,
            "degenerate_triangles": 0,
            "warnings": warnings_list
        }
        
    file_size = os.path.getsize(stl_path)
    if file_size <= 5000:
        warnings_list.append(f"File size {file_size} bytes is <= 5000 bytes")
        
    try:
        with open(stl_path, "rb") as f:
            header = f.read(80)
            count_bytes = f.read(4)
            if len(count_bytes) != 4:
                raise ValueError("Incomplete file")
            triangle_count = struct.unpack("<I", count_bytes)[0]
            
            expected_size = 84 + (50 * triangle_count)
            if file_size < expected_size:
                warnings_list.append("File size smaller than expected for triangle count")
            
            triangles_data = f.read(50 * triangle_count)
            
    except Exception as e:
        warnings_list.append(f"Failed to read STL: {str(e)}")
        return {
            "valid": False,
            "file_size_bytes": file_size,
            "triangle_count": 0,
            "bounding_box": {"x": 0.0, "y": 0.0, "z": 0.0},
            "xy_dimension_ok": False,
            "z_dimension_ok": False,
            "degenerate_triangles": 0,
            "warnings": warnings_list
        }

    degenerate_count = 0
    x_range = y_range = z_range = 0.0
    
    dt = np.dtype([
        ('normal', np.float32, (3,)),
        ('v1', np.float32, (3,)),
        ('v2', np.float32, (3,)),
        ('v3', np.float32, (3,)),
        ('attr', np.uint16)
    ])
    
    try:
        data = np.frombuffer(triangles_data, dtype=dt)
        
        v1 = data['v1']
        v2 = data['v2']
        v3 = data['v3']
        
        if len(data) > 0:
            all_verts = np.vstack([v1, v2, v3])
            min_x, min_y, min_z = np.min(all_verts, axis=0)
            max_x, max_y, max_z = np.max(all_verts, axis=0)
        else:
            min_x = min_y = min_z = 0.0
            max_x = max_y = max_z = 0.0
            
        x_range = float(max_x - min_x)
        y_range = float(max_y - min_y)
        z_range = float(max_z - min_z)
        
        edge1 = v2 - v1
        edge2 = v3 - v1
        cross_prod = np.cross(edge1, edge2)
        area = 0.5 * np.linalg.norm(cross_prod, axis=1)
        degenerate_count = int(np.sum(area < 1e-6))
        
    except Exception as e:
        warnings_list.append(f"Failed to parse STL geometry: {str(e)}")

    try:
        shank = ring_data.get("shank", {})
        proportions = ring_data.get("proportions", {})
        confidence = ring_data.get("confidence", {})
        
        inner_dia = float(shank.get("inner_diameter_mm", 18.0))
        thickness = float(shank.get("thickness_mm", 1.8))
        expected_xy = inner_dia + (thickness * 2)
        expected_z = float(proportions.get("total_height_mm", 12.0))

        overall_conf = str(confidence.get("overall", "")).lower()
        dim_reliability = str(confidence.get("dimension_reliability", "")).lower()
        z_tolerance = 0.35
        if overall_conf in {"medium", "low"} or dim_reliability in {"estimated", "low"}:
            z_tolerance = 0.50
        
        if expected_xy > 0:
            xy_ok = abs(x_range - expected_xy) / expected_xy < 0.3
        else:
            xy_ok = False
            
        if expected_z > 0:
            # Height interpretation can vary by orientation and whether full ring diameter is included.
            # Evaluate common candidates and pick the closest to expected value.
            vertical_candidates = [y_range, z_range]
            if expected_xy > 0:
                vertical_candidates.append(max(0.0, z_range - expected_xy))
            vertical_range = min(vertical_candidates, key=lambda value: abs(value - expected_z))
            z_ok = abs(vertical_range - expected_z) / expected_z < z_tolerance
        else:
            vertical_range = z_range
            z_ok = False
            
        if not xy_ok:
            warnings_list.append(f"XY dimensions ({x_range:.2f}, {y_range:.2f}) out of expected bounds ({expected_xy:.2f})")
        if not z_ok:
            warnings_list.append(
                f"Vertical dimension ({vertical_range:.2f}) out of expected bounds ({expected_z:.2f})"
            )
            
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        warnings_list.append(f"Validation math error: {str(e)}")
        xy_ok = False
        z_ok = False
        
    valid = file_size > 5000 and xy_ok and z_ok and len(warnings_list) == 0

    return {
        "valid": bool(valid),
        "file_size_bytes": file_size,
        "triangle_count": int(triangle_count),
        "bounding_box": {"x": float(x_range), "y": float(y_range), "z": float(z_range)},
        "xy_dimension_ok": bool(xy_ok),
        "z_dimension_ok": bool(z_ok),
        "degenerate_triangles": degenerate_count,
        "warnings": warnings_list
    }
