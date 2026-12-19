"""Build the offline comparison page from aggregate scores only."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
data=json.loads((root/'exports/comparisons.json').read_text())
assert set(data)=={'valid','test'}
payload=json.dumps(data,separators=(',',':')).replace('</','<\\/')
(root/'results.html').write_text((root/'results_template.html').read_text().replace('__COMPARISONS__',payload))
