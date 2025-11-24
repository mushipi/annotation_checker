import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

from checker import resolve_status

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
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)
