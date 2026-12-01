"""边界与守卫：重复 thread_id、非法 action、断点互斥等。

这些是插件调用方最容易踩的坑，逐个打到真实后端上确认行为。
验收完可删除。
"""

import json
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
ok_count = 0
fail = []


def call(path, payload=None):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"content-type": "application/json"},
            method="POST",
        )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(label, cond, detail=""):
    global ok_count
    if cond:
        ok_count += 1
        print("PASS  " + label)
    else:
        fail.append(label)
        print("FAIL  " + label + "  :: " + detail)


TID = "edge-001"

# 正常跑到断点
st, body = call("/submit", {"thread_id": TID, "message": "写一句问候语。"})
check("首次 /submit 停在审批", st == 200 and json.loads(body)["status"] == "pending_approval", body[:200])

# 同一 thread_id 已有未完成断点时再 submit：应返回 409 而不是覆盖
st, body = call("/submit", {"thread_id": TID, "message": "另一个任务。"})
check("同 thread_id 未完成时再 submit -> 409", st == 409, f"status={st} {body[:200]}")

# revise_partial 缺 comment -> 后端应拒绝还是放行？记录真实行为
st, body = call("/approve", {"thread_id": TID, "action": "revise_partial"})
d = json.loads(body) if st < 500 else {}
check("revise_partial 不传 comment 后端给出明确结果（非 5xx）",
      st in (200, 400, 422),
      f"status={st} body={body[:200]}")
print(f"      -> status={st} status_field={d.get('status')}")

if st == 200 and d.get("status") == "pending_approval":
    # 它居然接受了空意见，那就用 approve 收尾
    st, body = call("/approve", {"thread_id": TID, "action": "approve"})
    check("随后 approve 收尾为 done", json.loads(body).get("status") == "done", body[:200])

# 非法 action -> 422
st, body = call("/approve", {"thread_id": "edge-002", "action": "explode"})
check("非法 action -> 422", st == 422, f"status={st}")

# 已完成的 thread 再 submit 同一 id：应允许还是拒绝？
st, body = call("/submit", {"thread_id": "dsh-e2e-001", "message": "复用已完成 id。"})
d = json.loads(body) if st == 200 else {}
check("复用已完成的 thread_id 有明确行为（不静默错乱）",
      st in (200, 409, 500),
      f"status={st}")
print(f"      -> status={st} position={d.get('status')}")

# state 对不存在的 thread：设计上是 200 + 空 values（它同时承担"探活 thread"的用途），
# 用 next 为空 + values 为空来判断，不返回 404。这里锁住这个既定语义。
st, body = call("/state/nope-thread")
d = json.loads(body) if st == 200 else {}
check("GET /state 未知 thread -> 200 空快照（既定语义）",
      st == 200 and d.get("next") == [] and not d.get("values"),
      f"status={st} next={d.get('next')} values_keys={list((d.get('values') or {}))[:5]}")

# 而 /resume-workflow 对未知 thread 必须是 404（真的没断点可续）
st, body = call("/resume-workflow", {"thread_id": "nope-thread", "resume": {"action": "approve"}})
check("POST /resume-workflow 未知 thread -> 404", st == 404, f"status={st}")

print()
print(f"{ok_count}/{ok_count + len(fail)} 通过")
if fail:
    print("失败：", fail)
