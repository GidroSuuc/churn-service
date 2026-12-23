# convert.py
with open("data/telco.arff", "r", encoding="utf-8") as f:
    lines = f.readlines()

attrs = []
data_start = None
for i, line in enumerate(lines):
    s = line.strip()
    if s.upper().startswith("@ATTRIBUTE"):
        # @ATTRIBUTE customerID STRING -> customerID
        parts = s.split()
        attrs.append(parts[1].strip("'\""))
    elif s.upper().startswith("@DATA"):
        data_start = i + 1
        break

data_lines = [l.strip() for l in lines[data_start:] if l.strip()]

with open("data/churn.csv", "w", encoding="utf-8") as f:
    f.write(",".join(attrs) + "\n")
    for row in data_lines:
        f.write(row + "\n")

print("OK", len(attrs), "columns,", len(data_lines), "rows")
print("Columns:", attrs)