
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

def test_resolve_status():
    print("Testing resolve_status logic...")
    
    # Case 1: Explicitly checked
    check_results = {"img1": {"status": "ng"}}
    assert resolve_status("img1", 0.9, check_results) == "ng", "Should respect explicit status"
    
    # Case 2: Unchecked, Confidence 0.0
    check_results = {}
    assert resolve_status("img2", 0.0, check_results) == "ng", "Should be ng if confidence is 0.0"
    
    # Case 3: Unchecked, Confidence > 0.0
    assert resolve_status("img3", 0.5, check_results) == "ok", "Should be ok if confidence > 0.0"
    
    # Case 4: Unchecked, Confidence 0.0 (explicit unchecked in dict)
    check_results = {"img4": {"status": "unchecked"}}
    assert resolve_status("img4", 0.0, check_results) == "ng", "Should be ng if explicitly unchecked and confidence 0.0"

    print("All tests passed!")

if __name__ == "__main__":
    try:
        test_resolve_status()
    except AssertionError as e:
        print(f"Test failed: {e}")
        exit(1)
    except Exception as e:
        print(f"An error occurred: {e}")
        exit(1)
