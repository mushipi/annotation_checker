import sys
import os
from pathlib import Path
import cv2
import numpy as np
from unittest.mock import MagicMock

# Mock dependencies
sys.modules['fastapi'] = MagicMock()
sys.modules['fastapi.responses'] = MagicMock()
sys.modules['fastapi.staticfiles'] = MagicMock()
sys.modules['fastapi.templating'] = MagicMock()
sys.modules['uvicorn'] = MagicMock()
sys.modules['jinja2'] = MagicMock()

# Add path
sys.path.append(r"c:\Users\lovet\sauce\annotation_checker")
from checker import _generate_overlay_image_cached

def test_overlay_logic():
    print("Testing overlay logic with masks...")
    
    output_dir = Path("debug_output")
    if output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
    output_dir.mkdir(exist_ok=True)
    (output_dir / "annotations").mkdir(exist_ok=True)
    (output_dir / "images").mkdir(exist_ok=True)
    (output_dir / "masks").mkdir(exist_ok=True)
    
    image_id = "debug_img"
    
    # Create dummy image (100x100)
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(output_dir / "images" / f"{image_id}.jpg"), img)
    
    # Create dummy mask (100x100)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 255
    cv2.imwrite(str(output_dir / "masks" / f"{image_id}_mask_0.png"), mask)
    
    # Create dummy json
    import json
    data = {
        "image_id": image_id,
        "image_path": f"images/{image_id}.jpg",
        "objects": [
            {
                "mask_path": f"masks/{image_id}_mask_0.png",
                "bbox": [20, 20, 60, 60]
            }
        ]
    }
    with open(output_dir / "annotations" / f"{image_id}.json", 'w') as f:
        json.dump(data, f)
        
    try:
        res = _generate_overlay_image_cached(
            image_id=image_id,
            output_dir_str=str(output_dir.absolute()),
            show_mask=True,
            show_bbox=True,
            thumbnail=False,
            max_display_size=1280,
            mask_color=(0, 255, 0),
            mask_alpha=0.5,
            bbox_color=(0, 0, 255),
            bbox_thickness=2,
            thumbnail_size=300
        )
        
        if res is None:
            print("Error: Result is None")
        else:
            print("Success: Image generated.")
            decoded = cv2.imdecode(np.frombuffer(res, np.uint8), cv2.IMREAD_COLOR)
            print(f"Output shape: {decoded.shape}")
            
    except Exception as e:
        print(f"Exception occurred: {e}")
        import traceback
        traceback.print_exc()

    # Cleanup
    import shutil
    shutil.rmtree(output_dir)

if __name__ == "__main__":
    test_overlay_logic()
