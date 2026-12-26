"""``config.yaml`` 的可写访问层：读取、按角色局部改写、原子落盘。

为什么不做 ``yaml.safe_load`` → 改字典 → ``yaml.safe_dump`` 整份重写：这份配置
承担文档职责，字段上方的注释解释了"为什么这么配"（推理模型为什么给 32768 的
max_tokens、为什么不关 thinking）。整份重写会把这些注释抹掉，是实打实的信息损失，
而注释恰恰是后来者判断"能不能改这里"的唯一依据。

因此这里走行级局部改写，并配一条安全网：改写结果必须能被 YAML 解析，且解析出的
字典与"预期字典"完全相等（预期字典 = 原配置 + 本次改动）。对不上就抛错、不落盘——
宁可让调用方看到一次明确的失败，也不静默写下一份变形的配置。
"""

from __future__ import annotations

import copy
import os
import re
import tempfile
from pathlib import Path

import yaml


class ConfigPatchError(RuntimeError):
    """配置文本改写失败（结构定位不到，或改写后校验不通过）。"""


def config_path(path: str | Path | None = None) -> Path:
    """配置文件路径：显式参数 → ``WORKFLOW_CONFIG_PATH`` → 同目录 ``config.yaml``。"""
    if path is not None:
        return Path(path)
    env_path = os.getenv("WORKFLOW_CONFIG_PATH")
    if env_path:
        return Path(env_path)
    return Path(__file__).parent / "config.yaml"


def load_config_file(path: str | Path | None = None) -> dict:
    """读取配置；文件不存在时返回空字典（调用方按默认值兜底）。"""
    cfg_path = config_path(path)
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ---------------------------------------------------------------- 文本改写


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_ignorable(line: str) -> bool:
    """空行与纯注释行不参与块边界判断。"""
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _block_end(lines: list[str], start: int, limit: int, indent: int) -> int:
    """从 ``start`` 起找首个"同级或更外层"的有效行，返回其下标（不含）。"""
    for i in range(start, limit):
        line = lines[i]
        if _is_ignorable(line):
            continue
        if _indent_of(line) <= indent:
            return i
    return limit


def _find_key_line(lines: list[str], start: int, end: int, key: str, indent: int) -> int | None:
    for i in range(start, end):
        line = lines[i]
        if _is_ignorable(line) or _indent_of(line) != indent:
            continue
        if line.split(":", 1)[0].strip() == key:
            return i
    return None


def _format_scalar(value) -> str:
    """把标量写成 YAML 行内形式。

    字符串统一用双引号：模型名/URL 里出现 ``:`` ``#`` 时裸写会被解析成别的东西，
    加引号是唯一不需要逐字符判断的安全做法。
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def _entry_lines(indent: int, key: str, value, comment: str = "") -> list[str]:
    """把一个字段渲染成若干行（字典/列表走缩进块，标量走单行）。

    单行拼接嵌套结构会得到 ``extra_body: "{'thinking': ...}"`` 这种字符串，
    YAML 重新解析时它只是个字符串而不是映射——那会静默改变配置的语义。
    """
    if isinstance(value, dict) and not value:
        # 空映射必须渲染成 ``{}``：走 yaml.safe_dump 会得到 ``key: {}`` 之外的
        # 多行形态，走 _format_scalar 又会变成字符串 "{}"，两种都不是映射。
        return [" " * indent + f"{key}: {{}}{comment}"]
    if isinstance(value, list) and not value:
        return [" " * indent + f"{key}: []{comment}"]
    if isinstance(value, (dict, list)) and value:
        dumped = yaml.safe_dump(
            {key: value}, allow_unicode=True, sort_keys=False, default_flow_style=False
        ).rstrip("\n")
        rendered = [" " * indent + line for line in dumped.split("\n")]
        rendered[-1] = rendered[-1] + comment
        return rendered
    return [" " * indent + f"{key}: {_format_scalar(value)}{comment}"]


def _remove_field(lines: list[str], idx: int) -> int:
    """删除一个字段及其附属行（嵌套块、块标量、紧邻的空行），返回删掉的行数。"""
    field_indent = _indent_of(lines[idx])
    end = idx + 1
    while end < len(lines):
        line = lines[end]
        if not line.strip():
            # 空行只有在后面还有更深的续行时才属于本字段
            nxt = end + 1
            while nxt < len(lines) and not lines[nxt].strip():
                nxt += 1
            if nxt < len(lines) and _indent_of(lines[nxt]) > field_indent:
                end = nxt
                continue
            break
        if _indent_of(line) <= field_indent:
            break
        end += 1
    removed = end - idx
    del lines[idx:end]
    return removed


_INLINE_COMMENT_RE = re.compile(r"^(?P<body>.*?)(?P<comment>\s+#.*)$")


def _split_inline_comment(line: str) -> tuple[str, str]:
    """拆出字段行尾的 ``# 注释``，改写时原样保留。

    只对"值里没有引号包裹的 #"这种常见形态负责：本项目配置的字段值要么是数字，
    要么是双引号字符串，行尾注释因此能被可靠识别。
    """
    match = _INLINE_COMMENT_RE.match(line)
    if not match:
        return line, ""
    body = match.group("body")
    # 值内部出现 # 但被引号包住时，不当作注释
    if body.count('"') % 2 == 1:
        return line, ""
    return body.rstrip(), match.group("comment")


def patch_role_config_text(text: str, role: str, changes: dict) -> str:
    """在配置文本里改写 ``models.<role>`` 下的指定字段，返回新文本。

    ``changes`` 里值为 ``None`` 表示删除该字段（回落默认值）。其余字段、
    注释与缩进一律保持原样。
    """
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(newline)

    models_idx = None
    for i, line in enumerate(lines):
        if _indent_of(line) != 0:
            continue
        # 允许 ``models:  # 注释`` 这种行尾注释；严格等值会把整份带注释的
        # 配置判成"找不到 models 段"。
        body, _comment = _split_inline_comment(line)
        if body.strip() == "models:":
            models_idx = i
            break
    if models_idx is None:
        raise ConfigPatchError("配置文件里找不到顶层的 models: 段，无法定位要改写的角色")

    models_end = _block_end(lines, models_idx + 1, len(lines), 0)

    # 角色名的缩进 = models 段内首个有效子字段的缩进；空段则按两空格。
    role_key_indent = 2
    for i in range(models_idx + 1, models_end):
        if not _is_ignorable(lines[i]):
            role_key_indent = _indent_of(lines[i])
            break

    role_idx = _find_key_line(lines, models_idx + 1, models_end, role, role_key_indent)
    if role_idx is None:
        # 角色段不一定存在（例如新加角色），此时按 models 段末尾补一个。
        child_indent = role_key_indent
        insert_at = models_end
        while insert_at - 1 > models_idx and _is_ignorable(lines[insert_at - 1]):
            insert_at -= 1
        lines.insert(insert_at, " " * child_indent + f"{role}:")
        role_idx = insert_at
        models_end += 1

    role_indent = _indent_of(lines[role_idx])
    role_end = _block_end(lines, role_idx + 1, models_end, role_indent)

    # 子字段缩进取角色块里已有字段的缩进，缺省按两空格缩进。
    child_indent = role_indent + 2
    for i in range(role_idx + 1, role_end):
        if not _is_ignorable(lines[i]):
            child_indent = _indent_of(lines[i])
            break

    for key, value in changes.items():
        idx = _find_key_line(lines, role_idx + 1, role_end, key, child_indent)
        if value is None:
            if idx is not None:
                removed = _remove_field(lines, idx)
                role_end -= removed
                models_end -= removed
            continue
        if idx is not None:
            _, comment = _split_inline_comment(lines[idx])
            rendered = _entry_lines(child_indent, key, value, comment)
            removed = _remove_field(lines, idx)
            lines[idx:idx] = rendered
            delta = len(rendered) - removed
            role_end += delta
            models_end += delta
            continue

        insert_at = role_end
        # 插在角色块末尾的注释之前，避免新字段被"描述别的字段"的注释盖住。
        while insert_at - 1 > role_idx and _is_ignorable(lines[insert_at - 1]):
            insert_at -= 1
        rendered = _entry_lines(child_indent, key, value)
        lines[insert_at:insert_at] = rendered
        role_end += len(rendered)
        models_end += len(rendered)

    return newline.join(lines)


# ---------------------------------------------------------------- 预期状态与落盘


def merged_config(cfg: dict, role: str, changes: dict) -> dict:
    """返回"改写后应该得到的配置字典"，用于校验文本改写没有波及别处。"""
    expected = copy.deepcopy(cfg or {})
    models = expected.setdefault("models", {})
    conf = models.setdefault(role, {})
    for key, value in changes.items():
        if value is None:
            conf.pop(key, None)
        else:
            conf[key] = value
    return expected


def write_config_atomic(path: str | Path, text: str) -> None:
    """原子写盘：同目录临时文件 + ``os.replace``。

    直接覆盖目标文件的话，写到一半崩溃会留下半份配置；同目录临时文件保证了
    ``os.replace`` 在同一个文件系统内完成（跨盘 rename 会退化成复制+删除，
    不再是原子的）。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f"{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def apply_model_patch(path: str | Path | None, role: str, changes: dict) -> dict:
    """改写配置文件的指定角色字段并落盘，返回改写后的配置字典。

    校验点：改写后的文本必须能被 YAML 解析，且解析结果与分析式合并的预期值
    完全一致。任何一处对不上都抛 :class:`ConfigPatchError`，此时磁盘上的文件
    仍是旧内容。
    """
    cfg_path = config_path(path)
    if not cfg_path.exists():
        raise ConfigPatchError(f"配置文件不存在：{cfg_path}")

    text = cfg_path.read_text(encoding="utf-8")
    current = yaml.safe_load(text) or {}
    expected = merged_config(current, role, changes)
    new_text = patch_role_config_text(text, role, changes)

    try:
        reparsed = yaml.safe_load(new_text) or {}
    except yaml.YAMLError as exc:
        raise ConfigPatchError(f"改写后的配置无法解析：{exc}") from exc
    if reparsed != expected:
        raise ConfigPatchError(
            "改写结果与预期不一致，已放弃写入（配置文件保持原样）。"
            f"预期：{expected!r}；实际：{reparsed!r}"
        )

    write_config_atomic(cfg_path, new_text)
    return reparsed
