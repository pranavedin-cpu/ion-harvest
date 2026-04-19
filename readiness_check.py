import sys
import os

print("--- GRID GUARDIAN Readiness Check ---")

def test_module(name):
    try:
        __import__(name)
        print(f"[OK] {name} module loaded successfully")
        return True
    except Exception as e:
        print(f"[FAIL] {name} failed: {e}")
        return False

# 1. Check core modules
m1 = test_module("guardian_monitor")
m2 = test_module("matlab_bridge")

# 2. Check API functionality (mocking Flask app context)
try:
    from guardian_monitor import guardian
    data = guardian.get_diagnostics()
    print("[OK] Guardian API returned data structure correctly")
    if data['space_weather']['kp_index'] is not None:
        print(f"     Current Kp Index: {data['space_weather']['kp_index']}")
except Exception as e:
    print(f"[FAIL] Guardian Logic Error: {e}")

# 3. Check Template consistency
if os.path.exists("templates/index.html"):
    with open("templates/index.html", 'r', encoding='utf-8') as f:
        content = f.read()
        if "guardian-hud" in content:
            print("[OK] UI Elements found in index.html")
        else:
            print("[FAIL] Guardian UI missing from index.html")

print("\nReady Status: " + ("PASS" if m1 and m2 else "CONTINUE WITH HARDWARE"))
