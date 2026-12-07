import os

tmp_path = 'blocker_test.pkl.tmp'
final_path = 'blocker_test.pkl'

print(f"TMP exists: {os.path.exists(tmp_path)}")
print(f"Final exists: {os.path.exists(final_path)}")

if os.path.exists(tmp_path):
    size = os.path.getsize(tmp_path)
    print(f"TMP size: {size / (1024**3):.2f} GB")

if os.path.exists(final_path):
    size = os.path.getsize(final_path)
    print(f"Final size: {size / (1024**3):.2f} GB")
