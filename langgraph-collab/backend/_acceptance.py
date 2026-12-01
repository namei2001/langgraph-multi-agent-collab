"""协作后端验收脚本：逐个打 6 个端点，输出可核对的结果。

用法：python _acceptance.py
前提：后端已在 127.0.0.1:8000 运行。
验收完可删除。
"""

import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"

# 每次运行用独立 thread_id：复用旧 id 会命中上一次留下的 checkpoint，
# 测出来的是"历史状态"而不是本次行为（第 4 条整改要求"每个新任务唯一 thread_id"）。
RUN = time.strftime("%Y%m%d-%H%M%S")
TID_SUBMIT = f"acc-submit-{RUN}"
TID_SSE = f"acc-sse-{RUN}"


def call(path, payload=None, stream=False):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json"},
            method="POST",
        )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, body
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def parse_sse(text):
    events = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        name, data = None, None
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:].strip()
            elif line.startswith("data: "):
                data = line[6:]
        events.append({"event": name, "data": data})
    return events


results = []


def check(label, ok, detail=""):
    results.append((label, ok, detail))
    print(("PASS  " if ok else "FAIL  ") + label + (f"  :: {detail}" if detail else ""))


# 1. health
status, body = call("/health")
h = json.loads(body)
check("GET /health 200 且 models_ready", status == 200 and h.get("models_ready") is True,
      f"status={status} models_unavailable={h.get('models_unavailable')}")

# 2. submit 到断点
status, body = call("/submit", {"thread_id": TID_SUBMIT, "message": "写一段 50 字说明：什么是幂等设计。"})
s = json.loads(body)
check("POST /submit 停在 pending_approval",
      status == 200 and s.get("status") == "pending_approval" and bool(s.get("payload", {}).get("plan")),
      f"stage={s.get('stage')} recommended={s.get('payload', {}).get('recommended_action')}")

# 3. state 显示断点
status, body = call(f"/state/{TID_SUBMIT}")
st = json.loads(body)
check("GET /state 显示待恢复节点", status == 200 and "human_approval" in (st.get("next") or []),
      f"next={st.get('next')}")

# 4. 未知 thread 的 resume 冲突 -> 404
status, body = call("/resume-workflow", {"thread_id": "no-such-thread", "resume": {"action": "approve"}})
check("POST /resume-workflow 未知 thread -> 404", status == 404, f"status={status}")

# 5. approve 走完
status, body = call("/approve", {"thread_id": TID_SUBMIT, "action": "approve", "comment": "按计划执行"})
a = json.loads(body)
check("POST /approve 收敛为 done",
      status == 200 and a.get("status") == "done" and bool(a.get("result")),
      f"artifact_chars={len(a.get('result') or '')}")

# 6. 已结束的 thread 再 approve -> 409（防假成功）
status, body = call("/approve", {"thread_id": TID_SUBMIT, "action": "approve"})
check("POST /approve 已结束 thread -> 409", status == 409, f"status={status}")

# 7. 参数校验 -> 422
status, body = call("/submit", {"thread_id": "", "message": ""})
check("POST /submit 空参数 -> 422", status == 422, f"status={status}")

# 8. SSE 全链路：stream-workflow -> interrupt -> resume-workflow -> done
status, body = call("/stream-workflow", {"thread_id": TID_SSE, "message": "写两句话说明什么是灰度发布。"})
ev = parse_sse(body) if status == 200 else []
names = [e["event"] for e in ev]
check("POST /stream-workflow 推送 progress 与 interrupt",
      status == 200 and names.count("progress") >= 3 and "interrupt" in names and "done" not in names,
      f"events={names[:8]}… total={len(names)}")

status, body = call("/resume-workflow", {"thread_id": TID_SSE, "resume": {"action": "approve", "comment": ""}})
ev2 = parse_sse(body) if status == 200 else []
names2 = [e["event"] for e in ev2]
check("POST /resume-workflow 续跑到 done",
      status == 200 and names2 and names2[-1] == "done",
      f"events={names2}")

failed = [r for r in results if not r[1]]
print()
print(f"{len(results) - len(failed)}/{len(results)} 通过")
sys.exit(1 if failed else 0)
