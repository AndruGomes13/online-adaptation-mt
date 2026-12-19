"""Fifth peer-check patch: the family's down-switch can reach the lowest member (its threshold clamped at eps_min)."""

from pathlib import Path

sc = Path("experiments/safe_eps/scenarios.py")
s = sc.read_text()
old = "                down = (target < fam_k) & (term.eps <= lower - 0.05)\n"
assert s.count(old) == 1
new = "                down = (target < fam_k) & (term.eps <= (lower - 0.05).clamp(min=0.0))  # CHECK PATCH: member 0 reachable\n"
s = s.replace(old, new, 1)
sc.write_text(s)
print("patched 5")
