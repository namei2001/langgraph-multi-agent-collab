"""把一个 thread 的产物落盘并跑 pytest。

用法：python _verify_thread.py <thread_id> <out_file>
验收完可删除。
"""

import json
import pathlib
import re
import subprocess
import sys
import urllib.request

thread = sys.argv[1]
out_file = pathlib.Path(sys.argv[2])

raw = urllib.request.urlopen(f"http://127.0.0.1:8000/state/{thread}", timeout=30).read()
values = json.loads(raw.decode("utf-8"))["values"]

plan = values.get("plan") or {}
review = values.get("review") or {}
execution = values.get("execution") or {}
fix = values.get("fix") or {}

print(f"thread={thread}")
print(f"  plan.version       = {plan.get('version')}")
print(f"  plan.step_ids      = {[s.get('step_id') for s in plan.get('steps') or []]}")
print(f"  plan.revision_notes= {(plan.get('revision_notes') or '')[:100]}")
print(f"  review.approved    = {review.get('approved')} scope={review.get('revision_scope')}")
print(f"  human_action       = {values.get('human_action')}")
print(f"  plan_iterations    = {values.get('plan_iterations')}")
print(f"  iterations         = {values.get('iterations')}")
print(f"  execution.errors   = {[execution.get('errors')]!r}")
print(f"  fix                = {'present' if fix else 'absent'}")

art = (fix or execution).get("final_artifact") or execution.get("artifact") or ""
print(f"  artifact chars     = {len(art)}")

blocks = re.findall(r"```python\n(.*?)```", art, re.S)
print(f"  python blocks      = {len(blocks)}")
if not blocks:
    print("  (no python block, skip pytest)")
    sys.exit(0)

out_file.parent.mkdir(parents=True, exist_ok=True)


def choose_names(codes):
    """给每个代码块起一个能互相 import 的文件名。

    多块产物通常是"模块 + 测试"两段，测试块里写着 ``from chunk_utils import ...``。
    这里收集测试块真正 import 的模块名，按顺序分给非测试块；未被引用的块补 modN.py。
    """
    test_idx = [i for i, c in enumerate(codes) if re.search(r"\bdef test_", c)]
    wanted = []
    for i in test_idx:
        for mod in re.findall(r"^\s*from\s+([A-Za-z_]\w*)\s+import", codes[i], re.M):
            if mod not in wanted:
                wanted.append(mod)

    names = [None] * len(codes)
    rest = [i for i in range(len(codes)) if i not in test_idx]
    for idx, mod in zip(rest, wanted):
        names[idx] = f"{mod}.py"
    for i in rest:
        if names[i] is None:
            names[i] = f"mod{i}.py"
    for i in test_idx:
        mods = re.findall(r"^\s*from\s+([A-Za-z_]\w*)\s+import", codes[i], re.M)
        names[i] = f"test_{mods[0]}.py" if mods else f"test_block{i}.py"
    return names


names = choose_names(blocks) if len(blocks) > 1 else [out_file.name]
for code, name in zip(blocks, names):
    p = out_file.parent / name
    p.write_text(code, encoding="utf-8")
    print(f"  wrote {p.name} ({len(code)} chars)")

r = subprocess.run(
    [sys.executable, "-m", "pytest", str(out_file.parent), "-q"],
    capture_output=True, text=True, encoding="utf-8", errors="replace",
)
print("  pytest exit:", r.returncode)
print("  " + r.stdout.strip().replace("\n", "\n  ")[-800:])
