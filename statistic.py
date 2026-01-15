import argparse
import json
import re
import difflib
import sys
from typing import Tuple

# ANSI / HTML colors
ANSI_RED = "\x1b[31m"
ANSI_RESET = "\x1b[0m"
HTML_RED_START = '<span style="color: red; font-weight: bold;">'
HTML_SPAN_END = '</span>'

def is_chinese(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"

def is_letter(ch: str) -> bool:
    return ch.isalpha() and ord(ch) < 128

def is_digit(ch: str) -> bool:
    return ch.isdigit()

def categorize(ch: str) -> str:
    if is_chinese(ch):
        return "chinese"
    if is_digit(ch):
        return "digit"
    if is_letter(ch):
        return "letter"
    return "other"

def _extract_from_json_obj(obj) -> str:
    """
    尝试从解析后的 JSON（dict/list/str）中提取车牌/文本字段。
    """
    if obj is None:
        return ""
    # 如果是字符串，直接返回
    if isinstance(obj, str):
        return obj
    # 如果是字典，优先取常用字段
    if isinstance(obj, dict):
        for k in ("text_content", "text", "textContent", "plate", "license"):
            if k in obj and isinstance(obj[k], str) and obj[k]:
                return obj[k]
        # 兜底：取第一个可用的字符串值
        for v in obj.values():
            if isinstance(v, str) and v:
                if any(is_chinese(ch) or is_letter(ch) or is_digit(ch) for ch in v):
                    return v
        return ""
    # 如果是列表，遍历其中元素
    if isinstance(obj, list):
        for item in obj:
            candidate = _extract_from_json_obj(item)
            if candidate:
                return candidate
    return ""

def extract_text_content_from_output(output_text: str) -> str:
    # 优先尝试直接解析整个字符串为 JSON（支持 dict/list）
    try:
        direct_obj = json.loads(output_text)
        direct_val = _extract_from_json_obj(direct_obj)
        if direct_val:
            return direct_val
    except Exception:
        pass

    # 解析 ```json ... ``` 代码块内的任意 JSON（对象/数组）
    m = re.search(r"```json\s*([\s\S]*?)\s*```", output_text, flags=re.IGNORECASE)
    if m:
        try:
            obj = json.loads(m.group(1))
            val = _extract_from_json_obj(obj)
            if val:
                return val
        except Exception:
            pass

    # 原有逻辑：提取首个 [...] 内的 JSON 数组
    m = re.search(r"(\[[\s\S]*?\])", output_text)
    if m:
        try:
            arr = json.loads(m.group(1))
            val = _extract_from_json_obj(arr)
            if val:
                return val
        except Exception:
            pass

    # 新增：提取首个 {...} 内的 JSON 对象
    m = re.search(r"(\{[\s\S]*?\})", output_text)
    if m:
        try:
            obj = json.loads(m.group(1))
            val = _extract_from_json_obj(obj)
            if val:
                return val
        except Exception:
            pass

    return ""

def filter_relevant(s: str) -> str:
    # 只保留汉字、ASCII 字母、数字（忽略中点、空格、标点等）
    if not s:
        return ""
    return "".join(ch for ch in s if is_chinese(ch) or is_letter(ch) or is_digit(ch))

def highlight_pair_ansi(ref: str, pred: str) -> Tuple[str, bool]:
    ref_f = filter_relevant(ref)
    pred_f = filter_relevant(pred)
    sm = difflib.SequenceMatcher(a=list(ref_f), b=list(pred_f))
    parts = []
    equal = True
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        a_seg = ref_f[i1:i2]
        b_seg = pred_f[j1:j2]
        if tag == "equal":
            parts.append(b_seg)
        elif tag == "replace":
            equal = False
            parts.append(f"{ANSI_RED}{b_seg}{ANSI_RESET}")
        elif tag == "delete":
            equal = False
            parts.append(f"{ANSI_RED}[missing:{a_seg}]{ANSI_RESET}")
        elif tag == "insert":
            equal = False
            parts.append(f"{ANSI_RED}{b_seg}{ANSI_RESET}")
    return "".join(parts), equal

def highlight_pair_html(ref: str, pred: str) -> Tuple[str, bool]:
    ref_f = filter_relevant(ref)
    pred_f = filter_relevant(pred)
    sm = difflib.SequenceMatcher(a=list(ref_f), b=list(pred_f))
    parts = []
    equal = True
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        a_seg = ref_f[i1:i2]
        b_seg = pred_f[j1:j2]
        if tag == "equal":
            # HTML 需要对 <>& 等做转义
            parts.append(escape_html(b_seg))
        elif tag == "replace":
            equal = False
            parts.append(HTML_RED_START + escape_html(b_seg) + HTML_SPAN_END)
        elif tag == "delete":
            equal = False
            parts.append(HTML_RED_START + escape_html(f"[missing:{a_seg}]") + HTML_SPAN_END)
        elif tag == "insert":
            equal = False
            parts.append(HTML_RED_START + escape_html(b_seg) + HTML_SPAN_END)
    return "".join(parts), equal

def escape_html(s: str) -> str:
    return (s.replace("&", "&amp;")
             .replace("<", "&lt;")
             .replace(">", "&gt;")
             .replace('"', "&quot;")
             .replace("'", "&#39;"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default="results", help="输出文件基名（生成 .ansi 和 .md）")
    ap.add_argument("--show-all", action="store_true")
    args = ap.parse_args()

    preds = []
    with open(args.jsonl, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            out_text = obj.get("output_text", "") or obj.get("output", "") or ""
            txt = extract_text_content_from_output(out_text)
            preds.append({"id": obj.get("id"), "pred_raw": txt})

    refs = []
    with open(args.ref, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            refs.append({"line": ln, "ref_plate": parts[0] if parts else ""})

    n = min(len(preds), len(refs))
    if len(preds) != len(refs):
        print(f"警告: JSONL 条目数 {len(preds)} 与参考行数 {len(refs)} 不相等，按最小值 {n} 比较。", file=sys.stderr)

    total_entries = n
    wrong_entries = 0

    denom = {"chinese": 0, "letter": 0, "digit": 0}
    for i in range(n):
        for ch in filter_relevant(refs[i]["ref_plate"]):
            cat = categorize(ch)
            if cat in denom:
                denom[cat] += 1

    numer = {"chinese": 0, "letter": 0, "digit": 0}
    incorrects = []

    for i in range(n):
        ref_plate = refs[i]["ref_plate"]
        pred_plate = preds[i]["pred_raw"]
        _, equal_ansi = highlight_pair_ansi(ref_plate, pred_plate)
        pred_html_highlight, equal_html = highlight_pair_html(ref_plate, pred_plate)
        pred_ansi_highlight, _ = highlight_pair_ansi(ref_plate, pred_plate)
        if not equal_ansi:
            wrong_entries += 1
            incorrects.append({
                "idx": i + 1,
                "id": preds[i].get("id"),
                "ref_filtered": filter_relevant(ref_plate),
                "pred_filtered": filter_relevant(pred_plate),
                "pred_ansi": pred_ansi_highlight,
                "pred_html": pred_html_highlight,
            })
        # 统计按参考中被替换或删除的字符数量
        ref_f = filter_relevant(ref_plate)
        pred_f = filter_relevant(pred_plate)
        sm = difflib.SequenceMatcher(a=list(ref_f), b=list(pred_f))
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag in ("replace", "delete"):
                for ch in ref_f[i1:i2]:
                    cat = categorize(ch)
                    if cat in numer:
                        numer[cat] += 1

    # 写 ANSI 文件
    out_ansi = args.out + ".ansi"
    with open(out_ansi, "w", encoding="utf-8") as f:
        if args.show_all:
            f.write(f"Total compared: {total_entries}\n\n")
        f.write("错误项列表（过滤后字符串中错误字符以红色标注，ANSI）：\n\n")
        if not incorrects:
            f.write("全部匹配。\n")
        else:
            for it in incorrects:
                f.write(f"[{it['idx']}] id={it['id']}\n")
                f.write(f"  ref_filtered: {it['ref_filtered']}\n")
                f.write(f"  pred_filtered: {it['pred_ansi']}\n\n")
        # 统计
        f.write("统计：\n")
        entry_err_rate = wrong_entries / total_entries if total_entries else 0.0
        f.write(f"  条目错误数: {wrong_entries}/{total_entries}  错误率: {entry_err_rate:.4%}\n")
        for k in ("chinese", "letter", "digit"):
            total_k = denom.get(k, 0)
            err_k = numer.get(k, 0)
            rate = err_k / total_k if total_k else 0.0
            f.write(f"  {k} 错误: {err_k}/{total_k}  错误率: {rate:.4%}\n")

    # 写 Markdown（带 HTML 高亮，VS Code 打开后使用 Markdown Preview 可见颜色）
    out_md = args.out + ".md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# 识别对比结果\n\n")
        if args.show_all:
            f.write(f"**Total compared:** {total_entries}\n\n")
        f.write("**错误项列表（过滤后字符串中错误字符以红色标注）：**\n\n")
        if not incorrects:
            f.write("全部匹配。\n\n")
        else:
            for it in incorrects:
                f.write(f"### [{it['idx']}] id={it['id']}\n\n")
                f.write(f"- ref_filtered: `{escape_html(it['ref_filtered'])}`\n")
                f.write(f"- pred_filtered: {it['pred_html']}\n\n")
        f.write("## 统计\n\n")
        f.write("```\n")
        entry_err_rate = wrong_entries / total_entries if total_entries else 0.0
        f.write(f"条目错误数: {wrong_entries}/{total_entries}  错误率: {entry_err_rate:.4%}\n")
        for k in ("chinese", "letter", "digit"):
            total_k = denom.get(k, 0)
            err_k = numer.get(k, 0)
            rate = err_k / total_k if total_k else 0.0
            f.write(f"{k} 错误: {err_k}/{total_k}  错误率: {rate:.4%}\n")
        f.write("```\n")
    print(f"Wrote: {out_ansi}  (ANSI text)\nWrote: {out_md}   (open in VS Code and press Ctrl+Shift+V to preview with colors)")

if __name__ == "__main__":
    main()