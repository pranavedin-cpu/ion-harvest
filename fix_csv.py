import csv
import os

input_file  = 'scan_results.csv'
output_file = 'scan_results_new.csv'

print("Reading old CSV...")

rows = []
with open(input_file, 'r') as f:
    reader = csv.DictReader(f)
    old_columns = reader.fieldnames
    print(f"Old columns: {old_columns}")
    for row in reader:
        rows.append(row)

print(f"Total rows: {len(rows)}")

print("Writing updated CSV...")
with open(output_file, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=[
        'scan', 'time', 'band', 'frequency',
        'power_dbm', 'status', 'ai_label', 'ai_confidence'
    ])
    writer.writeheader()
    for row in rows:
        writer.writerow({
            'scan':          row.get('scan', ''),
            'time':          row.get('time', ''),
            'band':          row.get('band', ''),
            'frequency':     row.get('frequency', ''),
            'power_dbm':     row.get('power_dbm', ''),
            'status':        row.get('status', ''),
            'ai_label':      row.get('ai_label', 'N/A'),
            'ai_confidence': row.get('ai_confidence', '0.0'),
        })

os.remove(input_file)
os.rename(output_file, input_file)
print("Done! CSV updated with ai_label and ai_confidence columns")
print(f"Total rows preserved: {len(rows)}")