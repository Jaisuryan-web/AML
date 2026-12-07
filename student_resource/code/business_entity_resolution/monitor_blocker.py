import os
import time

tmp_path = 'blocker_test.pkl.tmp'
final_path = 'blocker_test.pkl'

print("Monitoring blocker save progress...")
print("Press Ctrl+C to stop\n")

last_size = 0
while True:
    if os.path.exists(tmp_path):
        size = os.path.getsize(tmp_path)
        size_gb = size / (1024**3)
        
        if size != last_size:
            print(f"TMP size: {size_gb:.3f} GB ({size:,} bytes)")
            last_size = size
    
    if os.path.exists(final_path):
        size = os.path.getsize(final_path)
        size_gb = size / (1024**3)
        print(f"\n✓ Final file created: {size_gb:.3f} GB")
        break
    
    time.sleep(5)
