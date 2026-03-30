#!/usr/bin/env python3
"""
HW1 ARTIST CLASSIFICATION 自動評分腳本
======================================
自動評分項目：
  1. Validation Accuracy (30 分) — 含穩定性公式
  2. Test Accuracy (30 分)
  3. predict_author 是否有實作 (10 分)

使用方式：
  python3 grade_hw1.py <資料夾路徑>
  
  資料夾內應放置學生的 .ipynb 檔案，檔名格式：HW1_ARTCNN_學號.ipynb
  
輸出：
  - 終端顯示每位學生的評分結果
  - 產生 grades.csv 評分總表
"""

import json
import re
import os
import sys
import csv
import ast
import textwrap
from pathlib import Path
from typing import List, Optional, Tuple


# ═══════════════════════════════════════════════════════════
# 級距對照表
# ═══════════════════════════════════════════════════════════
def acc_to_score(acc_percent: float) -> int:
    """將 accuracy (%) 轉換為級距分數 (滿分 30)"""
    if acc_percent >= 50:
        return 30
    elif acc_percent >= 40:
        return 25
    elif acc_percent >= 30:
        return 20
    elif acc_percent >= 20:
        return 15
    elif acc_percent >= 10:
        return 10
    else:
        return 5


# ═══════════════════════════════════════════════════════════
# 解析 notebook 的核心函式
# ═══════════════════════════════════════════════════════════
def get_all_text_outputs(cell: dict) -> str:
    """從一個 code cell 中提取所有純文字 output"""
    texts = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream" and "text" in out:
            texts.append("".join(out["text"]))
        elif out.get("output_type") in ("execute_result", "display_data"):
            if "text/plain" in out.get("data", {}):
                texts.append("".join(out["data"]["text/plain"]))
    return "\n".join(texts)


def strip_ansi(text: str) -> str:
    """移除 ANSI escape codes (Colab 的彩色輸出)"""
    return re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text)


def extract_val_accuracies_from_training(nb: dict) -> List[float]:
    """
    從 model.fit 的 training log 中提取每個 epoch 的 val_accuracy。
    支援多次 model.fit 的情況 — 取最後一次有 output 的訓練。
    """
    all_runs = []  # list of list[float]

    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        output = strip_ansi(get_all_text_outputs(cell))

        # 判斷是否為 model.fit cell
        if "model.fit" not in source and ".fit(" not in source:
            continue
        if not output.strip():
            continue  # 模板 cell，沒有 output

        # 提取 val_accuracy
        vals = re.findall(r"val_accuracy:\s*([0-9.]+)", output)
        if vals:
            all_runs.append([float(v) for v in vals])

    if not all_runs:
        return []

    # 取最後一次有 output 的訓練 run
    return all_runs[-1]


def extract_test_accuracy(nb: dict) -> Optional[float]:
    """
    從 model.evaluate 的 output 中提取 Test accuracy。
    支援格式：
      - "Test accuracy: 0.18682634830474854"
      - "Test Accuracy: 0.186"
    """
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        output = strip_ansi(get_all_text_outputs(cell))
        if not output:
            continue

        # 嘗試匹配 "Test accuracy: X.XXX" 或 "test_accuracy: X.XXX"
        match = re.search(
            r"[Tt]est[\s_]*[Aa]ccuracy[\s:：]+([0-9.]+)", output
        )
        if match:
            return float(match.group(1))

    return None


def check_predict_author(nb: dict) -> Tuple[bool, str]:
    """
    檢查學生是否有實作 predict_author 函式。
    
    判定邏輯：
      - 尋找所有定義 predict_author 的 code cell
      - 排除「模板 cell」(僅含 author_name = "" + return author_name)
      - 若有任一 cell 的函式內含 model.predict / np.argmax 等實質推論邏輯 → 通過
    
    Returns:
        (是否通過, 說明訊息)
    """
    template_indicators = [
        "# todo",
        "##########",
    ]
    implementation_indicators = [
        "model.predict",
        "predict(",
        "np.argmax",
        "argmax",
        "expand_dims",
    ]

    found_any_def = False
    found_implementation = False
    detail = ""

    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])

        # 檢查是否定義了 predict_author
        if "def predict_author" not in source:
            continue

        found_any_def = True

        # 取得函式 body (def 之後的內容)
        lines = source.split("\n")
        func_body = ""
        in_func = False
        for line in lines:
            if "def predict_author" in line:
                in_func = True
                continue
            if in_func:
                # 遇到非縮排行或新的 def 就停止
                if line.strip() and not line.startswith((" ", "\t")):
                    break
                func_body += line + "\n"

        # 移除註解和空行後的有效程式碼
        effective_lines = []
        for line in func_body.split("\n"):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            effective_lines.append(stripped)

        # 判斷是否為模板 (只有 author_name = "" 和 return)
        is_template = all(
            any(ind in source.lower() for ind in template_indicators)
            for _ in [1]
        ) and len(effective_lines) <= 2

        # 判斷是否有實質推論邏輯
        has_impl = any(
            ind in func_body for ind in implementation_indicators
        )

        if has_impl and not is_template:
            found_implementation = True
            detail = f"Cell {i}: 有實作推論邏輯"
            break

    if found_implementation:
        return True, detail
    elif found_any_def:
        return False, "找到 predict_author 定義，但僅為模板或未實作推論邏輯"
    else:
        return False, "未找到 predict_author 函式定義"


# ═══════════════════════════════════════════════════════════
# 單份作業的完整評分
# ═══════════════════════════════════════════════════════════
def grade_notebook(filepath: str) -> dict:
    """評分一份 .ipynb 檔案，回傳評分結果 dict"""
    result = {
        "file": os.path.basename(filepath),
        "student_id": "",
        "best_val_acc": None,
        "last_val_acc": None,
        "val_acc_formula": None,  # (Best - 0.5*|Best-Last|) * 100%
        "val_score": 0,
        "test_acc": None,
        "test_score": 0,
        "predict_author": False,
        "predict_score": 0,
        "subtotal": 0,  # 三項加總 (滿分 70)
        "notes": [],
    }

    # 提取學號
    filename = os.path.basename(filepath)
    id_match = re.search(r"(\d{9})", filename)
    if id_match:
        result["student_id"] = id_match.group(1)
    else:
        # 嘗試更寬鬆的匹配
        id_match = re.search(r"(\d+)", filename)
        result["student_id"] = id_match.group(1) if id_match else filename

    # 讀取 notebook
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            nb = json.load(f)
    except Exception as e:
        result["notes"].append(f"無法讀取檔案: {e}")
        return result

    # ── 1. Validation Accuracy ──
    val_accs = extract_val_accuracies_from_training(nb)
    if val_accs:
        best_val = max(val_accs)
        last_val = val_accs[-1]
        # 公式：Val_Acc = (Best_Val_Acc - 0.5 * |Best_Val_Acc - Last_Val_Acc|) * 100%
        val_acc_formula = (best_val - 0.5 * abs(best_val - last_val)) * 100
        val_acc_formula = max(val_acc_formula, 0)  # 避免負值

        result["best_val_acc"] = round(best_val * 100, 2)
        result["last_val_acc"] = round(last_val * 100, 2)
        result["val_acc_formula"] = round(val_acc_formula, 2)
        result["val_score"] = acc_to_score(val_acc_formula)
    else:
        result["notes"].append("未找到 training log 中的 val_accuracy")

    # ── 2. Test Accuracy ──
    test_acc = extract_test_accuracy(nb)
    if test_acc is not None:
        # 如果值 <= 1，視為比例；否則視為已經是百分比
        test_pct = test_acc * 100 if test_acc <= 1 else test_acc
        result["test_acc"] = round(test_pct, 2)
        result["test_score"] = acc_to_score(test_pct)
    else:
        result["notes"].append("未找到 Test accuracy 輸出")

    # ── 3. predict_author ──
    has_impl, detail = check_predict_author(nb)
    result["predict_author"] = has_impl
    result["predict_score"] = 10 if has_impl else 0
    if not has_impl:
        result["notes"].append(f"predict_author: {detail}")

    # 小計
    result["subtotal"] = (
        result["val_score"] + result["test_score"] + result["predict_score"]
    )

    return result


# ═══════════════════════════════════════════════════════════
# 批次評分 + 輸出
# ═══════════════════════════════════════════════════════════
def print_result(r: dict):
    """漂亮地印出單份評分結果"""
    print(f"┌{'─' * 58}┐")
    print(f"│ 學號: {r['student_id']:<51}│")
    print(f"│ 檔案: {r['file']:<51}│")
    print(f"├{'─' * 58}┤")

    # Val Acc
    if r["best_val_acc"] is not None:
        print(f"│  Best Val Acc:    {r['best_val_acc']:>6.2f}%{' ' * 34}│")
        print(f"│  Last Val Acc:    {r['last_val_acc']:>6.2f}%{' ' * 34}│")
        print(f"│  公式結果:        {r['val_acc_formula']:>6.2f}%{' ' * 34}│")
    else:
        print(f"│  Val Acc:         {'N/A':<40}│")
    print(f"│  ➜ Val 得分:      {r['val_score']:>2} / 30{' ' * 34}│")

    # Test Acc
    if r["test_acc"] is not None:
        print(f"│  Test Acc:        {r['test_acc']:>6.2f}%{' ' * 34}│")
    else:
        print(f"│  Test Acc:        {'N/A':<40}│")
    print(f"│  ➜ Test 得分:     {r['test_score']:>2} / 30{' ' * 34}│")

    # predict_author
    status = "✔ 有實作" if r["predict_author"] else "✘ 未實作"
    print(f"│  predict_author:  {status:<40}│")
    print(f"│  ➜ 函式得分:     {r['predict_score']:>2} / 10{' ' * 34}│")

    print(f"├{'─' * 58}┤")
    print(f"│  三項小計:        {r['subtotal']:>2} / 70{' ' * 34}│")

    if r["notes"]:
        print(f"├{'─' * 58}┤")
        for note in r["notes"]:
            # 將長訊息換行
            wrapped = textwrap.wrap(note, width=54)
            for line in wrapped:
                print(f"│  ⚠ {line:<54}│")

    print(f"└{'─' * 58}┘")
    print()


def main():
    if len(sys.argv) < 2:
        print("使用方式: python3 grade_hw1.py <資料夾路徑>")
        print("範例:     python3 grade_hw1.py ./submissions/")
        sys.exit(1)

    folder = sys.argv[1]
    if not os.path.isdir(folder):
        # 如果傳入的是單一檔案
        if os.path.isfile(folder) and folder.endswith(".ipynb"):
            files = [folder]
            folder = os.getcwd()  # CSV 輸出到當前工作目錄
        else:
            print(f"錯誤：找不到資料夾 {folder}")
            sys.exit(1)
    else:
        files = sorted(
            [
                os.path.join(folder, f)
                for f in os.listdir(folder)
                if f.endswith(".ipynb")
            ]
        )

    if not files:
        print(f"在 {folder} 中沒有找到任何 .ipynb 檔案")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f" HW1 ARTIST CLASSIFICATION 自動評分")
    print(f" 共找到 {len(files)} 份作業")
    print(f"{'=' * 60}\n")

    results = []
    for filepath in files:
        r = grade_notebook(filepath)
        results.append(r)
        print_result(r)

    # 輸出 CSV
    csv_path = os.path.join(folder, "grades.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "學號",
            "檔案名稱",
            "Best_Val_Acc(%)",
            "Last_Val_Acc(%)",
            "Val_Acc_公式(%)",
            "Val_得分(/30)",
            "Test_Acc(%)",
            "Test_得分(/30)",
            "predict_author",
            "函式得分(/10)",
            "三項小計(/70)",
            "備註",
        ])
        for r in results:
            writer.writerow([
                r["student_id"],
                r["file"],
                r["best_val_acc"] if r["best_val_acc"] is not None else "",
                r["last_val_acc"] if r["last_val_acc"] is not None else "",
                r["val_acc_formula"] if r["val_acc_formula"] is not None else "",
                r["val_score"],
                r["test_acc"] if r["test_acc"] is not None else "",
                r["test_score"],
                "是" if r["predict_author"] else "否",
                r["predict_score"],
                r["subtotal"],
                "; ".join(r["notes"]),
            ])

    print(f"{'=' * 60}")
    print(f" 評分完成！CSV 已儲存至: {csv_path}")
    print(f"{'=' * 60}")

    # 統計摘要
    if len(results) > 1:
        subtotals = [r["subtotal"] for r in results]
        print(f"\n 統計摘要:")
        print(f"   平均分: {sum(subtotals) / len(subtotals):.1f} / 70")
        print(f"   最高分: {max(subtotals)} / 70")
        print(f"   最低分: {min(subtotals)} / 70")
        print()


if __name__ == "__main__":
    main()
