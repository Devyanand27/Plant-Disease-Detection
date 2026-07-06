import json
import sys

with open(sys.argv[1], 'r', encoding='utf-8') as f:
    nb = json.load(f)

with open('model_code.py', 'w', encoding='utf-8') as out_f:
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code':
            source = cell.get('source', [])
            if isinstance(source, list):
                out_f.write("".join(source) + "\n")
            else:
                out_f.write(source + "\n")
            out_f.write("\n# ---\n")
