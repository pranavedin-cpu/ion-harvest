import time
import subprocess
import datetime

START   = datetime.datetime.now()
HOURS   = 6
SECONDS = HOURS * 60 * 60
ROUNDS  = 0
best_acc = 0

print("=" * 55)
print("   ION HARVEST - Overnight AI Training")
print(f"   Started: {START.strftime('%H:%M:%S')}")
print(f"   Running for {HOURS} hours")
print("=" * 55)

while True:
    elapsed = (datetime.datetime.now() - START).total_seconds()

    if elapsed >= SECONDS:
        print(f"\nTraining complete after {HOURS} hours!")
        print(f"Total rounds completed: {ROUNDS}")
        break

    ROUNDS += 1
    remaining = SECONDS - elapsed
    hrs  = int(remaining // 3600)
    mins = int((remaining % 3600) // 60)
    secs = int(remaining % 60)

    print(f"\nRound {ROUNDS} | Time remaining: {hrs}h {mins}m {secs}s")
    print("-" * 55)

    result = subprocess.run(
        ['python', 'classifier.py'],
        capture_output=False
    )

    print(f"Round {ROUNDS} complete")
    print(f"Model saved to models/classifier.pkl")
    time.sleep(3)

print("\nOvernight training finished!")
print(f"Total rounds: {ROUNDS}")
print("Your model is ready at models/classifier.pkl")