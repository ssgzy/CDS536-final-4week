"""
FinQA 蒸馏项目 · GPT-4o Teacher 数据生成 + V0 评测
版本：V4.0

每条数据一次 API 调用生成完整结构化输出，同时拆分写入 V1 / V2 / V3 三个文件。

输出格式（每条统一结构）：
{
  "id":       "ETR/2016/page_23.pdf-2",
  "question": "...",
  "evidence": ["原文句子1", "原文句子2"],   ← V3 用
  "program":  "subtract(...), divide(...)",  ← V3 用
  "cot":      "先找到A和B，再计算...",       ← V2 用
  "answer":   "11.11"                        ← V1 / V2 / V3 共用
}

输出文件：
  teacher_v1_answer_only.jsonl   id / question / answer
  teacher_v2_cot.jsonl           id / question / cot / answer
  teacher_v3_structured.jsonl    id / question / evidence / program / cot / answer
  v0_predictions.json            对齐官方 evaluate.py 格式（id + predicted tokens）
  v0_ceiling_results.jsonl       每条详细记录
  v0_ceiling_summary.json        汇总准确率

运行方式：
    python v0_ceiling_eval.py
"""

from openai import OpenAI
import json, os, re, time
from typing import Dict, List

# =====================================================================
# 配置区（仅需修改这里）
# =====================================================================
API_KEY           = "sk-g6ap6J7aqLdY2DNZ2Q5KHTcv7mLvaGzzSV0uViMyko3N5rCg"
MODEL_NAME        = "gpt-4o"
DEV_DATA_PATH  = "D:/FinQa/train.json"

OUTPUT_PATH       = "teacher_data.jsonl"
PREDICTIONS_PATH  = "v0_predictions.json"
RESULT_PATH       = "v0_ceiling_results.jsonl"
SUMMARY_PATH      = "v0_ceiling_summary.json"

EVAL_SAMPLE_N     = 2500      # -1 = 全量（dev 883 条）；建议先用 5 快速验证
MAX_CONTEXT_CHARS = 3000
RETRY_LIMIT       = 3
RETRY_WAIT        = 5
# =====================================================================

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.bianxie.ai/v1"
)


# =====================================================================
# 第一层：数据读取（直接用官方字段，不重新发明）
# =====================================================================

def render_context(item: Dict) -> str:
    """官方 pre_text / table / post_text → 可读 prompt 文本"""
    parts = []
    pre_str = " ".join(item.get("pre_text", []))
    if pre_str:
        parts.append(pre_str)
    table = item.get("table", [])
    if table:
        md = "\n".join(
            "| " + " | ".join(str(c).strip() for c in row) + " |"
            for row in table
        )
        parts.append("[Table Start]\n" + md + "\n[Table End]")
    post_str = " ".join(item.get("post_text", []))
    if post_str:
        parts.append(post_str)
    context = "\n\n".join(parts).strip()
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n...[truncated]"
    return context


def get_gold(item: Dict) -> str:
    return str(item.get("qa", {}).get("exe_ans", "")).strip()

def get_question(item: Dict) -> str:
    return str(item.get("qa", {}).get("question", "")).strip()

def get_program(item: Dict) -> str:
    return str(item.get("qa", {}).get("program", "")).strip()

def count_steps(program: str) -> int:
    return len(re.findall(r'\b\w+\s*\(', program)) if program else 0


# =====================================================================
# 第二层：GPT-4o 调用
# =====================================================================

def call_gpt4o(prompt: str, max_tokens: int = 1024) -> str:
    for attempt in range(RETRY_LIMIT):
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"    [API ERROR] attempt {attempt+1}/{RETRY_LIMIT}: {e}")
            if attempt < RETRY_LIMIT - 1:
                time.sleep(RETRY_WAIT)
    return ""


def build_unified_prompt(question: str, context: str) -> str:
    """
    统一 prompt：一次调用同时生成 V1 / V2 / V3 所需的全部内容。
    要求 GPT-4o 严格按 JSON 格式输出，便于解析。
    """
    return f"""You are an expert financial analyst. Read the financial report and answer the question.

Financial Report:
{context}

Question: {question}

Respond ONLY with a JSON object in this exact format (no markdown, no extra text):
{{
  "evidence": ["quote sentence 1 from report", "quote sentence 2 from report"],
  "program": "subtract(a, b), divide(#0, b)",
  "cot": "Step-by-step reasoning in one paragraph",
  "answer": "final numeric answer"
}}

Rules:
- evidence: 1-3 exact sentences/table rows copied from the report that support the calculation
- program: arithmetic operations like subtract(a,b), divide(#0,b), multiply(a,b), add(a,b)
- cot: natural language explanation of the reasoning steps
- answer: just the number or percentage, e.g. 11.11 or 11.11%"""


# =====================================================================
# 解析 GPT-4o 输出
# =====================================================================

def parse_output(raw: str) -> Dict:
    """
    解析 GPT-4o 返回的 JSON。
    解析失败时做兜底，保证不丢数据。
    """
    clean = re.sub(r"```json|```", "", raw).strip()
    try:
        parsed = json.loads(clean)
        return {
            "evidence": parsed.get("evidence", []),
            "program":  str(parsed.get("program", "")).strip(),
            "cot":      str(parsed.get("cot", "")).strip(),
            "answer":   str(parsed.get("answer", "")).strip(),
        }
    except json.JSONDecodeError:
        ans_match = re.search(r'"answer"\s*:\s*"([^"]+)"', clean)
        cot_match = re.search(r'"cot"\s*:\s*"([^"]+)"', clean)
        return {
            "evidence": [],
            "program":  "",
            "cot":      cot_match.group(1).strip() if cot_match else "",
            "answer":   ans_match.group(1).strip() if ans_match else "",
        }


def answer_to_program_tokens(answer: str) -> List[str]:
    """答案 → 官方 evaluate.py token list 格式"""
    clean = answer.replace(",", "").replace("%", "").strip()
    nums = re.findall(r"-?\d+\.?\d*", clean)
    if nums:
        return ["const(", nums[-1], ")", "EOF"]
    return [clean, "EOF"]


# =====================================================================
# 答案比对
# =====================================================================

def extract_number(text: str) -> str:
    clean = text.replace(",", "").replace("%", "").strip()
    nums = re.findall(r"-?\d+\.?\d*", clean)
    return nums[-1] if nums else clean


def answers_match(pred: str, gold: str, tol: float = 0.01) -> bool:
    if pred.strip().lower() == gold.strip().lower():
        return True
    try:
        pv = float(extract_number(pred))
        gv = float(extract_number(gold))
        if gv == 0:
            return abs(pv) < tol
        if abs(pv - gv) / abs(gv) < tol:
            return True
    except (ValueError, ZeroDivisionError):
        pass
    if "%" in gold:
        try:
            pv = float(extract_number(pred))
            gv = float(extract_number(gold.replace("%", "")))
            if gv != 0 and abs(pv * 100 - gv) / abs(gv) < tol:
                return True
            if gv != 0 and abs(pv - gv) / abs(gv) < tol:
                return True
        except (ValueError, ZeroDivisionError):
            pass
    return False


# =====================================================================
# 主流程
# =====================================================================

def run_ceiling_eval():
    print(f"\n{'='*60}")
    print("  FinQA GPT-4o Teacher 数据生成 + V0 评测")
    print(f"  模型：{MODEL_NAME}")
    print(f"  数据：{DEV_DATA_PATH}")
    print(f"  采样：{'全量' if EVAL_SAMPLE_N < 0 else EVAL_SAMPLE_N} 条")
    print(f"{'='*60}\n")

    with open(DEV_DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if EVAL_SAMPLE_N > 0:
        dataset = dataset[:EVAL_SAMPLE_N]
    print(f"  数据加载：{len(dataset)} 条\n")

    # ── 断点续跑：读取已完成的 id ─────────────────────────────────────
    done_ids = set()
    if os.path.exists(RESULT_PATH):
        with open(RESULT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass
    if done_ids:
        print(f"  [续跑] 检测到已完成 {len(done_ids)} 条，自动跳过，从断点继续\n")
    else:
        # 全新开始才清空文件
        for p in (OUTPUT_PATH, PREDICTIONS_PATH, RESULT_PATH):
            if os.path.exists(p):
                os.remove(p)

    # 从已有 predictions 恢复 all_preds
    all_preds = []
    if os.path.exists(PREDICTIONS_PATH):
        with open(PREDICTIONS_PATH, "r", encoding="utf-8") as f:
            try:
                all_preds = json.load(f)
            except Exception:
                all_preds = []

    buckets   = {"1-step": [], "2-step": [], "3+-step": []}
    total, correct, skipped = 0, 0, 0

    for idx, item in enumerate(dataset):
        did     = item.get("id", str(idx))
        q       = get_question(item)
        gold    = get_gold(item)
        steps   = count_steps(get_program(item))

        # 已完成的条目直接跳过
        if did in done_ids:
            print(f"  [已完成] {did}，跳过")
            continue

        if not q or not gold:
            print(f"  [SKIP] {did}：缺少 question 或 exe_ans")
            skipped += 1
            continue

        context = render_context(item)
        raw_out = call_gpt4o(build_unified_prompt(q, context), max_tokens=1024)
        parsed  = parse_output(raw_out)

        evidence = parsed["evidence"]
        prog_out = parsed["program"]
        cot      = parsed["cot"]
        answer   = parsed["answer"]
        tokens   = answer_to_program_tokens(answer)
        ok       = answers_match(answer, gold)

        if ok:
            correct += 1
        total += 1

        bk = "1-step" if steps <= 1 else ("2-step" if steps == 2 else "3+-step")
        buckets[bk].append(ok)

        status = "✅" if ok else "❌"
        print(f"  {status} [{idx+1}/{len(dataset)}] {did}")
        print(f"       steps={steps}  gold={gold!r}  pred={answer!r}")

        # ── 单文件输出，跳过空字段 ────────────────────────────────────
        record = {"id": did, "question": q}
        if evidence: record["evidence"] = evidence
        if prog_out: record["program"]  = prog_out
        if cot:      record["cot"]      = cot
        if answer:   record["answer"]   = answer

        with open(OUTPUT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # ── 官方 evaluate.py 格式 ─────────────────────────────────────
        all_preds.append({"id": did, "predicted": tokens})

        # ── 详细记录 ──────────────────────────────────────────────────
        with open(RESULT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "id": did, "question": q, "gold": gold,
                "answer": answer, "evidence": evidence,
                "program": prog_out, "cot": cot,
                "predicted_tokens": tokens,
                "raw_output": raw_out,
                "correct": ok, "steps": steps
            }, ensure_ascii=False) + "\n")

    with open(PREDICTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_preds, f, indent=2, ensure_ascii=False)

    overall_acc = correct / total if total > 0 else 0
    breakdown   = {}
    for k, res in buckets.items():
        if res:
            acc = sum(res) / len(res)
            breakdown[k] = {
                "total": len(res), "correct": sum(res),
                "accuracy": round(acc, 4),
                "accuracy_pct": f"{acc*100:.2f}%"
            }

    summary = {
        "model": MODEL_NAME,
        "eval_file": DEV_DATA_PATH,
        "total": total, "correct": correct, "skipped": skipped,
        "overall_accuracy": round(overall_acc, 4),
        "overall_accuracy_pct": f"{overall_acc*100:.2f}%",
        "breakdown_by_steps": breakdown,
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"  评测完成  总条数：{total}  正确：{correct}  跳过：{skipped}")
    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │  V0 Teacher 上限：{overall_acc*100:6.2f}%                │")
    print(f"  └─────────────────────────────────────────┘")
    print(f"\n  按难度拆分：")
    for k, v in breakdown.items():
        print(f"    {k:12s}  {v['correct']:4d}/{v['total']:4d}  →  {v['accuracy_pct']}")
    print(f"\n  输出文件：")
    print(f"    教师数据 → {OUTPUT_PATH}")
    print(f"             格式：id / question / evidence / program / cot / answer（空字段自动跳过）")
    print(f"    官方评测 → {PREDICTIONS_PATH}")
    print(f"{'='*60}\n")

    return summary


if __name__ == "__main__":
    run_ceiling_eval()
