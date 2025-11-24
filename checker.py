from fastapi import FastAPI, Request, HTTPException, Body
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import json
import os
from pathlib import Path
import cv2
import numpy as np
from datetime import datetime
import yaml
import glob
import csv
import io
import httpx  # For HTTP client


app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# 設定読み込み
CONFIG_PATH = "checker_config.yaml"
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, encoding='utf-8') as f:
        config = yaml.safe_load(f)
else:
    # Fallback default config if file is missing
    config = {
        'paths': {
            'output_dir': '../output',
            'check_results_file': './check_results/check_results.json'
        },
        'display': {
            'mask_color': [0, 255, 0],
            'mask_alpha': 0.5,
            'bbox_color': [0, 0, 255],
            'bbox_thickness': 2
        }
    }

# Ensure check results directory exists
os.makedirs(os.path.dirname(config['paths']['check_results_file']), exist_ok=True)

# Global annotator instance (Lazy loaded)
annotator_instance = None


def get_check_results():
    results_path = config['paths']['check_results_file']
    if os.path.exists(results_path):
        try:
            with open(results_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}

def save_check_results(results):
    results_path = config['paths']['check_results_file']
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

# メインページ
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """メインページを返す"""
    return templates.TemplateResponse("index.html", {"request": request})

def resolve_status(image_id, confidence, check_results):
    """
    Determine status based on confidence if not explicitly checked.
    """
    check_info = check_results.get(image_id, {})
    status = check_info.get('status', 'unchecked')
    
    if status == 'unchecked':
        if confidence == 0.0:
            return "ng"
        elif confidence > 0.0:
            return "ok"
            
    return status

# アノテーション一覧取得
@app.get("/api/annotations")
async def get_annotations(
    confidence_min: float = 0.0,
    status_filter: str = "all",  # "all", "unchecked", "ok", "ng", "uncertain"
    sort_by: str = "timestamp",  # "timestamp", "confidence"
    sort_order: str = "desc"     # "asc", "desc"
):
    """
    output/annotations/からJSONを読み込み、フィルタリングして返す
    チェック結果もマージして返す
    """
    output_dir = Path(config['paths']['output_dir'])
    annotations_dir = output_dir / "annotations"
    
    if not annotations_dir.exists():
        return []

    check_results = get_check_results()
    annotations = []

    for json_file in annotations_dir.glob("*.json"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            image_id = data.get("image_id")
            if not image_id:
                continue

            # Calculate max confidence if multiple objects, or use the single one
            # Assuming objects list. If not present, 0.
            objects = data.get("objects", [])
            max_conf = 0.0
            if objects:
                max_conf = max([obj.get("confidence", 0.0) for obj in objects])
            data['confidence'] = max_conf # Use max confidence for sorting/filtering at image level

            # Merge check result with auto-status logic
            check_info = check_results.get(image_id, {})
            data['check_status'] = resolve_status(image_id, max_conf, check_results)
            data['comment'] = check_info.get('comment', '')
            
            # Filtering
            if max_conf < confidence_min:
                continue
            
            if status_filter != "all" and data['check_status'] != status_filter:
                continue
                
            annotations.append(data)
        except Exception as e:
            print(f"Error loading {json_file}: {e}")
            continue

    # Sorting
    reverse = (sort_order == "desc")
    if sort_by == "timestamp":
        annotations.sort(key=lambda x: x.get("timestamp", ""), reverse=reverse)
    elif sort_by == "confidence":
        annotations.sort(key=lambda x: x.get("confidence", 0.0), reverse=reverse)

    return annotations

from functools import lru_cache

# 画像処理ユーティリティ (Cached)
# @lru_cache(maxsize=128) # Disable cache for debugging
def _generate_overlay_image_cached(
    image_id: str,
    output_dir_str: str,
    show_mask: bool,
    show_bbox: bool,
    thumbnail: bool,
    max_display_size: int,
    mask_color: tuple,
    mask_alpha: float,
    bbox_color: tuple,
    bbox_thickness: int,
    thumbnail_size: int
):
    try:
        output_dir = Path(output_dir_str)
        json_path = output_dir / "annotations" / f"{image_id}.json"
        
        if not json_path.exists():
            return None

        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            return None
            
        image_path = output_dir / data.get("image_path", "")
        objects = data.get("objects", [])
        
        if not os.path.exists(image_path):
            # Return placeholder
            img = np.zeros((300, 300, 3), dtype=np.uint8)
            cv2.putText(img, "Image Not Found", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            _, buffer = cv2.imencode('.jpg', img)
            return buffer.tobytes()

        img = cv2.imread(str(image_path))
        if img is None:
            img = np.zeros((300, 300, 3), dtype=np.uint8)
            cv2.putText(img, "Image Load Error", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            _, buffer = cv2.imencode('.jpg', img)
            return buffer.tobytes()

        # Overlay Logic
        if show_mask:
            combined_mask_color = np.zeros_like(img)
            has_mask = False
            
            for obj in objects:
                mask_rel_path = obj.get("mask_path")
                if mask_rel_path:
                    mask_full_path = output_dir / mask_rel_path
                    if mask_full_path.exists():
                        m = cv2.imread(str(mask_full_path), cv2.IMREAD_GRAYSCALE)
                        if m is not None:
                            if m.shape != img.shape[:2]:
                                m = cv2.resize(m, (img.shape[1], img.shape[0]))
                            combined_mask_color[m > 0] = mask_color
                            has_mask = True
            
            if has_mask:
                mask_indices = np.any(combined_mask_color > 0, axis=2)
                roi = img[mask_indices]
                overlay = combined_mask_color[mask_indices]
                blended = cv2.addWeighted(roi, 1.0 - mask_alpha, overlay, mask_alpha, 0)
                img[mask_indices] = blended

        if show_bbox:
            for obj in objects:
                bbox = obj.get("bbox")
                if bbox:
                    x, y, w, h = bbox
                    cv2.rectangle(img, (int(x), int(y)), (int(x+w), int(y+h)), 
                                 bbox_color, bbox_thickness)

        # Resizing
        h, w = img.shape[:2]
        
        if thumbnail:
            scale = thumbnail_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h))
        elif max_display_size > 0 and max(h, w) > max_display_size:
            # Resize for display if too large
            scale = max_display_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h))

        _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buffer.tobytes()
        
    except Exception as e:
        print(f"Error generating overlay for {image_id}: {e}")
        import traceback
        traceback.print_exc()
        return None

# 重畳画像を返す
@app.get("/api/overlay/{image_id}")
async def get_overlay_image(
    image_id: str, 
    show_mask: bool = True, 
    show_bbox: bool = True,
    thumbnail: bool = False
):
    """
    元画像にマスク（緑色半透明）とbbox（赤色矩形）を重畳した画像を返す
    """
    output_dir_str = str(Path(config['paths']['output_dir']))
    
    # Config values (convert lists to tuples for hashing)
    mask_color = tuple(config['display']['mask_color'])
    mask_alpha = float(config['display']['mask_alpha'])
    bbox_color = tuple(config['display']['bbox_color'])
    bbox_thickness = int(config['display']['bbox_thickness'])
    thumbnail_size = int(config['display']['thumbnail_size'])
    max_display_size = int(config['display'].get('max_display_size', 1280))

    print(f"Generating overlay for {image_id}")
    image_bytes = _generate_overlay_image_cached(
        image_id,
        output_dir_str,
        show_mask,
        show_bbox,
        thumbnail,
        max_display_size,
        mask_color,
        mask_alpha,
        bbox_color,
        bbox_thickness,
        thumbnail_size
    )
    
    if image_bytes is None:
        print(f"Overlay generation failed for {image_id} (returned None)")
        raise HTTPException(status_code=404, detail="Annotation not found")

    print(f"Overlay generated for {image_id}, size: {len(image_bytes)}")
    return StreamingResponse(io.BytesIO(image_bytes), media_type="image/jpeg")

# チェック結果の保存
@app.post("/api/check")
async def save_check_result(data: dict = Body(...)):
    """
    チェック結果を保存
    """
    image_id = data.get("image_id")
    status = data.get("status")
    comment = data.get("comment", "")
    
    if not image_id or not status:
        raise HTTPException(status_code=400, detail="Missing image_id or status")
        
    results = get_check_results()
    
    results[image_id] = {
        "status": status,
        "comment": comment,
        "checked_at": datetime.now().isoformat(),
        "checker": "user" # Fixed for now
    }
    
    save_check_results(results)
    return {"success": True}

# 統計情報取得
@app.get("/api/statistics")
async def get_statistics():
    """
    チェック状況の統計を返す
    """
    output_dir = Path(config['paths']['output_dir'])
    annotations_dir = output_dir / "annotations"
    
    if not annotations_dir.exists():
        return {
            "total": 0, "unchecked": 0, "ok": 0, "ng": 0, "uncertain": 0,
            "progress": 0.0, "avg_confidence": 0.0, "std_confidence": 0.0
        }

    check_results = get_check_results()
    
    total = 0
    stats = {"unchecked": 0, "ok": 0, "ng": 0, "uncertain": 0}
    confidences = []
    
    for json_file in annotations_dir.glob("*.json"):
        total += 1
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            image_id = data.get("image_id")
            
            objects = data.get("objects", [])
            conf = 0.0
            if objects:
                # Use max confidence of the image
                conf = max([obj.get("confidence", 0.0) for obj in objects])
                confidences.append(conf)
            
            status = resolve_status(image_id, conf, check_results)
            stats[status] = stats.get(status, 0) + 1
                
        except Exception:
            continue
            
    # Count "unchecked" as those that are truly unchecked AND not auto-resolved (though resolve_status covers all now)
    # Actually with resolve_status, "unchecked" will only happen if confidence is somehow None or logic changes.
    # But based on current logic: 0.0 -> ng, >0.0 -> ok. So "unchecked" should be 0 unless logic fails.
    # Wait, if confidence is exactly 0.0 it is NG. If > 0 it is OK.
    # So effectively nothing stays "unchecked" unless we want to preserve that state for some reason?
    # The user said: "0.00 -> NG, others -> OK".
    
    checked_count = stats["ok"] + stats["ng"] + stats["uncertain"]
    # If we consider auto-resolved as "checked", then progress might be 100%.
    # Let's assume auto-resolved counts as checked for progress.
    
    progress = checked_count / total if total > 0 else 0
    
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    std_conf = float(np.std(confidences)) if confidences else 0.0
    
    return {
        "total": total,
        "unchecked": stats["unchecked"],
        "ok": stats["ok"],
        "ng": stats["ng"],
        "uncertain": stats["uncertain"],
        "progress": progress,
        "avg_confidence": avg_conf,
        "std_confidence": std_conf
    }

# チェック結果のエクスポート
@app.get("/api/export")
async def export_results():
    """CSV形式でチェック結果をダウンロード"""
    output_dir = Path(config['paths']['output_dir'])
    annotations_dir = output_dir / "annotations"
    check_results = get_check_results()
    
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["image_id", "timestamp", "confidence", "check_status", "comment", "checked_at"])
    
    for json_file in annotations_dir.glob("*.json"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            image_id = data.get("image_id")
            timestamp = data.get("timestamp", "")
            
            objects = data.get("objects", [])
            confidence = max([obj.get("confidence", 0.0) for obj in objects]) if objects else 0.0
            
            status = resolve_status(image_id, confidence, check_results)
            check_info = check_results.get(image_id, {})
            comment = check_info.get("comment", "")
            checked_at = check_info.get("checked_at", "")
            
            writer.writerow([image_id, timestamp, f"{confidence:.4f}", status, comment, checked_at])
            
        except Exception:
            continue
            
    response = StreamingResponse(iter([stream.getvalue()]), media_type="text/csv")
    response.headers["Content-Disposition"] = "attachment; filename=check_results.csv"
    return response

# 再アノテーション実行 (HTTP Client)
@app.post("/api/reannotate")
async def reannotate_image(data: dict = Body(...)):
    """
    Call auto_annotation API to re-annotate an image
    """
    image_id = data.get("image_id")
    prompt = data.get("prompt")  # Optional prompt override
    
    if not image_id:
        raise HTTPException(status_code=400, detail="image_id is required")

    # Get auto_annotation API URL from config
    api_url = config.get('auto_annotation_api_url', 'http://127.0.0.1:8000')
    
    # Load image path from existing JSON
    output_dir = Path(config['paths']['output_dir'])
    json_path = output_dir / "annotations" / f"{image_id}.json"
    
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Annotation not found")
        
    with open(json_path, 'r', encoding='utf-8') as f:
        current_data = json.load(f)
        
    image_path_rel = current_data.get("image_path", "")
    image_path = output_dir / image_path_rel
    
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Image file not found")
    
    # Call auto_annotation API
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{api_url}/api/reannotate",
                json={
                    "image_path": str(image_path.absolute()),
                    "prompt": prompt
                }
            )
            
            if response.status_code != 200:
                error_detail = response.json().get("detail", "Unknown error")
                raise HTTPException(status_code=response.status_code, detail=f"API error: {error_detail}")
            
            api_result = response.json()
            
            if not api_result.get("success"):
                # No objects detected
                return {
                    "success": False,
                    "message": api_result.get("message", "No objects detected"),
                    "data": current_data
                }
            
            # Save the results locally
            results = api_result["results"]
            new_data = save_api_results(image_id, results, output_dir, image_path_rel)
            
            # Clear image cache
            _generate_overlay_image_cached.cache_clear()
            
            return {
                "success": True,
                "message": api_result.get("message", "Success"),
                "data": new_data
            }
            
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503, 
            detail="Cannot connect to auto_annotation API. Please ensure api_server.py is running."
        )
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="API request timed out")
    except Exception as e:
        print(f"Error calling API: {e}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

def save_api_results(image_id, results, output_dir, image_path_str):
    """
    Save API results (masks and JSON) to local files
    """
    base_dir = Path(output_dir)
    masks_dir = base_dir / "masks"
    annotations_dir = base_dir / "annotations"
    
    filename_base = image_id
    objects_data = []
    
    # Convert and save masks
    for i, mask_list in enumerate(results['masks']):
        mask_filename = f"{filename_base}_mask_{i}.png"
        mask_path = masks_dir / mask_filename
        
        # Convert list back to numpy array
        mask = np.array(mask_list, dtype=np.uint8)
        cv2.imwrite(str(mask_path), mask)
        
        obj = {
            "id": i,
            "label": results['labels'][i],
            "confidence": float(results['scores'][i]),
            "bbox": results['boxes'][i],
            "mask_path": str(mask_path.relative_to(base_dir)).replace("\\", "/")
        }
        objects_data.append(obj)
    
    # Save JSON
    json_data = {
        "image_id": filename_base,
        "timestamp": datetime.now().isoformat(),
        "image_path": image_path_str,
        "prompt": results['labels'][0] if results['labels'] else "unknown",
        "objects": objects_data,
        "confidence": max([obj["confidence"] for obj in objects_data]) if objects_data else 0.0
    }
    
    json_path = annotations_dir / f"{filename_base}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
        
    return json_data

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "checker:app", 
        host=config['server']['host'], 
        port=config['server']['port'],
        reload=config['server']['debug']
    )
