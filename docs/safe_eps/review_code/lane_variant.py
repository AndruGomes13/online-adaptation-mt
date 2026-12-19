"""Replace the snapshot lane with a variant layout (`variant`) or restore the original (`original`)."""
import re, sys
from pathlib import Path
p = Path("src/oamt/safe_eps/lane.py")
s = p.read_text()
orig = '''REGIMES: list[Segment] = [
    ("rigid", 10.0, 0.0, 0.0, 0.8, 0.0),
    ("soft", 8.0, 5.0e3, 150.0, 0.8, 0.0),
    ("slippery", 8.0, 0.0, 0.0, 0.25, 0.0),
    ("rigid2", 6.0, 0.0, 0.0, 0.8, 0.0),
    ("ramp", 6.0, 0.0, 0.0, 0.8, 0.9),  # 15% grade
    ("plateau", 12.0, 0.0, 0.0, 0.8, 0.0),
]'''
var = '''REGIMES: list[Segment] = [
    ("rigid", 8.0, 0.0, 0.0, 0.8, 0.0),
    ("slippery", 5.0, 0.0, 0.0, 0.2, 0.0),
    ("rigid2", 4.0, 0.0, 0.0, 0.8, 0.0),
    ("soft", 6.0, 1.0e4, 212.0, 0.8, 0.0),
    ("ramp", 5.0, 0.0, 0.0, 0.3, 0.0),  # VARIANT: a flat mu 0.3 patch under the ramp's name
    ("plateau", 12.0, 0.0, 0.0, 0.8, 0.0),
]'''
start = s.index("REGIMES: list[Segment] = [")
end = s.index("]", s.index("(\"plateau\"", start)) + 1
s = s[:start] + (var if sys.argv[1] == "variant" else orig) + s[end:]
p.write_text(s)
print(s[start:start + 420])
