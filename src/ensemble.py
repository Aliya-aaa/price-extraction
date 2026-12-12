import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.metrics import VERTICALS, eval_stepik_macro_f1


def clean_span(text: str) -> str:
    """Удаляет обрамляющие кавычки и висячую пунктуацию на конце фрагмента."""
    if text == "NONE":
        return "NONE"
    s = text.strip().strip('"').strip("'").strip()
    while s and s[-1] in "?,!);:":
        s = s[:-1].strip()
    return s if s else "NONE"


def choose_span_3m(
    qa_sp: str,
    q2_sp: str,
    q3_sp: str,
    p_qa: float,
    p_q2: float,
    p_q3: float,
    w_qa: float,
    w_q2: float,
    w_q3: float,
    vote_min_p: float = 0.35,
) -> str:
    """
    Выбирает итоговый текстовый фрагмент цены среди трёх моделей:
    1. Защищает словесные числительные энкодера от переформулировки LLM в цифры.
    2. Применяет голосование большинства ('2 против 1') среди активных моделей (P > vote_min_p).
    3. Очищает граничные артефакты (лишняя точка в конце, мусорный предлог в начале).
    4. При полном расхождении берёт вариант модели с наибольшей откалиброванной вероятностью.
    """
    cands = []
    if w_qa > 0 and qa_sp != "NONE" and p_qa > vote_min_p:
        cands.append((qa_sp, p_qa, "qa"))
    if w_q2 > 0 and q2_sp != "NONE" and p_q2 > vote_min_p:
        cands.append((q2_sp, p_q2, "q2"))
    if w_q3 > 0 and q3_sp != "NONE" and p_q3 > vote_min_p:
        cands.append((q3_sp, p_q3, "q3"))

    if not cands:
        for sp, pr, wt, src in [
            (qa_sp, p_qa, w_qa, "qa"),
            (q2_sp, p_q2, w_q2, "q2"),
            (q3_sp, p_q3, w_q3, "q3"),
        ]:
            if wt > 0 and sp != "NONE":
                cands.append((sp, pr, src))

    if not cands:
        return "NONE"
    if len(cands) == 1:
        return cands[0][0]

    # 1. Защита словесных цен ("тысяч 5", "триста сорок тысяч") от переформулировки в цифры
    if w_qa > 0 and qa_sp != "NONE" and p_qa > vote_min_p and re.search(r"[а-яА-ЯёЁ]{3,}", qa_sp):
        other_digits = [s for s, _, src in cands if src != "qa" and re.fullmatch(r"[\d\s\.,]+", s)]
        if other_digits:
            return qa_sp

    # 2. Голосование большинства ("2 против 1")
    spans_only = [c[0] for c in cands]
    for sp in spans_only:
        if spans_only.count(sp) >= 2:
            return sp

    # 3. Чистка граничных артефактов
    for s, _, _ in cands:
        if s.endswith(".") and s[:-1] in spans_only:
            return s[:-1]
    for s_long, _, _ in cands:
        for s_short, _, _ in cands:
            if s_short != s_long and s_short in s_long and re.match(r"^(руб|за|до|от)\w*\s+", s_long, re.I):
                return s_short

    # 4. Побеждает модель с максимальной откалиброванной вероятностью
    return max(cands, key=lambda x: x[1])[0]


def run_ensemble(
    preds_dir: Path,
    output_path: Path,
    w_qa: float = 0.30,
    w_q2: float = 0.30,
    w_q3: float = 0.40,
    thr: float = 0.50,
    vote_min_p: float = 0.35,
) -> None:
    if abs((w_qa + w_q2 + w_q3) - 1.0) > 1e-6:
        raise ValueError("Сумма весов w_qa + w_q2 + w_q3 должна быть равна 1.0")

    val_qa = pd.read_csv(preds_dir / "val_oof_qa.csv", dtype=str, keep_default_na=False)
    val_q2 = pd.read_csv(preds_dir / "val_oof_qwen.csv", dtype=str, keep_default_na=False)
    val_q3 = pd.read_csv(preds_dir / "val_oof_qwen3.csv", dtype=str, keep_default_na=False)

    test_qa = pd.read_csv(preds_dir / "test_preds_qa.csv", dtype=str, keep_default_na=False)
    test_q2 = pd.read_csv(preds_dir / "test_preds_qwen.csv", dtype=str, keep_default_na=False)
    test_q3 = pd.read_csv(preds_dir / "test_preds_qwen3.csv", dtype=str, keep_default_na=False)

    for df in (val_qa, test_qa):
        df["qa_score"] = df["qa_score"].astype(float)
    for df in (val_q2, test_q2):
        df["llm_score"] = df["llm_score"].astype(float)
    for df in (val_q3, test_q3):
        df["qwen3_score"] = df["qwen3_score"].astype(float)

    val = (
        val_qa.merge(val_q2[["chat_id", "llm_span", "llm_score"]], on="chat_id")
        .merge(val_q3[["chat_id", "qwen3_span", "qwen3_score"]], on="chat_id")
    )
    test = (
        test_qa.merge(test_q2[["chat_id", "llm_span", "llm_score"]], on="chat_id")
        .merge(test_q3[["chat_id", "qwen3_span", "qwen3_score"]], on="chat_id")
    )

    for df in (val, test):
        df["qa_span"] = df["qa_span"].apply(clean_span)
        df["llm_span"] = df["llm_span"].apply(clean_span)
        df["qwen3_span"] = df["qwen3_span"].apply(clean_span)
        df["qa_sc_clip"] = df["qa_score"].clip(-30.0, 25.0)
        df["q2_sc_clip"] = df["llm_score"].clip(-10.0, 10.0)
        df["q3_sc_clip"] = df["qwen3_score"].clip(-10.0, 10.0)

    # Platt scaling: калибровка сырых логитов в общую шкалу вероятностей [0, 1]
    y_val = (val["target"] != "NONE").astype(int)
    cal_qa = LogisticRegression().fit(val[["qa_sc_clip"]], y_val)
    cal_q2 = LogisticRegression().fit(val[["q2_sc_clip"]], y_val)
    cal_q3 = LogisticRegression().fit(val[["q3_sc_clip"]], y_val)

    def predict_df(df: pd.DataFrame) -> list[str]:
        p_qa = cal_qa.predict_proba(df[["qa_sc_clip"]])[:, 1]
        p_q2 = cal_q2.predict_proba(df[["q2_sc_clip"]])[:, 1]
        p_q3 = cal_q3.predict_proba(df[["q3_sc_clip"]])[:, 1]
        p_ens = w_qa * p_qa + w_q2 * p_q2 + w_q3 * p_q3

        preds = []
        for q_sp, q2_sp, q3_sp, pq, p2, p3, pe in zip(
            df["qa_span"], df["llm_span"], df["qwen3_span"], p_qa, p_q2, p_q3, p_ens
        ):
            span = choose_span_3m(q_sp, q2_sp, q3_sp, pq, p2, p3, w_qa, w_q2, w_q3, vote_min_p)
            preds.append(span if (pe > thr and span != "NONE") else "NONE")
        return preds

    print("=== Validation Performance (Platt-calibrated 3-Model Ensemble) ===")
    val_preds = predict_df(val)
    eval_stepik_macro_f1(val, val_preds, verbose=True)

    test["target_price"] = predict_df(test)
    print("\n=== Predicted Price Share on Test (%) ===")
    print((test.assign(has=test["target_price"] != "NONE").groupby("vertical")["has"].mean() * 100).round(2))

    test[["chat_id", "target_price"]].to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nSaved submission to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3-Model Ensemble for Buyer Price Extraction")
    parser.add_argument("--preds-dir", type=Path, default=Path("data/predictions"))
    parser.add_argument("--output", type=Path, default=Path("submission_ensemble_3m.csv"))
    parser.add_argument("--w-qa", type=float, default=0.30)
    parser.add_argument("--w-q2", type=float, default=0.30)
    parser.add_argument("--w-q3", type=float, default=0.40)
    parser.add_argument("--thr", type=float, default=0.50)
    args = parser.parse_args()

    run_ensemble(args.preds_dir, args.output, args.w_qa, args.w_q2, args.w_q3, args.thr)