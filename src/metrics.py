import pandas as pd

VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def eval_stepik_macro_f1(
    df_true: pd.DataFrame,
    preds,
    target_col: str = "target",
    verbose: bool = True,
) -> tuple[float, dict[str, float]]:
    """
    Вычисляет Macro-F1 по четырём вертикалям с точным совпадением строки цены (exact match).
    """
    df = df_true[["chat_id", "vertical", target_col]].copy()
    df["pred"] = list(preds)

    f1_scores: dict[str, float] = {}
    for v in VERTICALS:
        sub = df[df["vertical"] == v]
        is_t = sub[target_col] != "NONE"
        is_p = sub["pred"] != "NONE"

        t_cnt = int(is_t.sum())
        p_cnt = int(is_p.sum())
        c_cnt = int((is_t & is_p & (sub[target_col] == sub["pred"])).sum())

        f1 = (2 * c_cnt / (p_cnt + t_cnt)) if (p_cnt + t_cnt) > 0 else 0.0
        f1_scores[v] = f1

        if verbose:
            prec = c_cnt / p_cnt if p_cnt > 0 else 0.0
            rec = c_cnt / t_cnt if t_cnt > 0 else 0.0
            print(
                f"{v:10s} | F1={f1:.4f} | P={p_cnt:4d} T={t_cnt:4d} C={c_cnt:4d} | "
                f"Prec={prec:.3f} Rec={rec:.3f}"
            )

    macro = sum(f1_scores.values()) / len(VERTICALS)
    if verbose:
        print(f">>> MACRO-F1: {macro:.4f}")
    return macro, f1_scores