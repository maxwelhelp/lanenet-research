"""Refresh the measured tables in REPORT.md while keeping the interpretation intact."""

import argparse
import json
from pathlib import Path

from series_model import CONFIGS
from tasks import NAMES


ROOT = Path(__file__).resolve().parent
START = "<!-- series-tables-start -->"
STOP = "<!-- series-tables-end -->"
TABLES = {
    "series_t3": ("Защита от утечки, длинная строка", 2),
    "h2_width": ("H2. Цикл при той же ширине, длинная строка", 3),
    "h2_params": ("H2. Цикл при 132 тыс. параметров, короткая строка", 6),
    "h2_same_start": ("H2. Общие или раздельные веса при одинаковом старте", 2),
    "h1_route": ("H1. Выбор адреса", 6),
    "h5_mix": ("H5. Обмен между полосами", 7),
    "h5_ffn_light": ("H5. Контроль без FFN", 1),
    "h4_branches": ("H4. Ветви", 5),
    "h6_zoo": ("H6. Больше полос и их отключение", 9),
    "h6_palette": ("H6. Контроль числа полос при том же наборе операторов", 3),
    "h6_sparse_follow": ("H6. Проверка усиленного штрафа за активную полосу", 1),
    "h7_params": ("H7. Перезапись при 132 тыс. параметров", 4),
    "h7_width": ("H7. Перезапись при одинаковом FFN", 4),
}


def percent(values):
    return " / ".join(f"{100 * value:.1f}" for value in values)


def scores(point):
    return percent(point[key] for key in NAMES)


def table(rows):
    lines = [
        "| Вариант | Параметры | MAC/токен | Шаг под лимитом | Под лимитом, % | Финал, % | Обучение, с | Пик CUDA, МиБ |",
        "|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for row in rows:
        point = next(point for point in row["curve"] if point["step"] == row["budget_step"])
        final = row["curve"][-1]
        peak = f"{row['peak_mib']:.0f}" if row.get("peak_mib") is not None else "—"
        lines.append(
            f"| {row['variant']} | {row['params']} | {row['macs_per_token']:.0f} | {point['step']}"
            f" | {scores(point)} | {scores(final)} | {final['train_seconds']:.1f} | {peak} |")
    return lines


def diagnostics(rows):
    lines = []
    variants = [row for row in rows if row["diagnostics"]]
    if not variants:
        return lines
    lines += [
        "| Вариант | Оба ответа после подмены, % | Игнорирует чужое значение, % | Косинус между полосами |",
        "|---|---:|---:|---:|",
    ]
    for row in variants:
        effect = row["interventions"]
        lines.append(f"| {row['variant']} | {100*effect['pair_both_correct']:.1f} "
                     f"| {100*effect['pair_ignores_unselected']:.1f} | {row['diagnostics']['lane_similarity']:.3f} |")
    for row in variants:
        detail = row["diagnostics"]
        if len(detail["accuracy_by_exit"]) > 1:
            first, second = [percent(exit_scores) for exit_scores in detail["accuracy_by_exit"]]
            lost = percent(detail["overshoot_fraction_all"][-1])
            lines += ["", f"- {row['variant']} по проходам {first} → {second}%. "
                           f"Испорченные вторым проходом ответы составили {lost}%."]

        if "overwrite" in detail:
            overwrite = detail["overwrite"]
            lines += ["", f"- {row['variant']} после обновления значения дал "
                      f"{100 * overwrite['accuracy_revised']:.1f}% на {overwrite['revised']} примерах. "
                      f"Среди примеров без обновления — {100 * overwrite['accuracy_no_revision']:.1f}%. "
                      f"После подмены старого значения оба ответа верны в "
                      f"{100 * overwrite['both_correct_after_stale_change']:.1f}% обновлённых примеров."]

        if "routing_frequency_first_batch" in detail:
            per_layer = [sum(x > 0 for x in layer) for layer in detail["routing_frequency_first_batch"]]
            lines += ["", f"- {row['variant']} выбрал хотя бы один раз полос по слоям: "
                           f"{' / '.join(map(str, per_layer))} из {len(detail['routing_frequency_first_batch'][0])}."]

        if "knockouts" in detail:
            lines += ["", f"**{row['variant']} с выключенными обновлениями**", "",
                      "| Вариант маски | Включено полос | Точность, % |",
                      "|---|---:|---|"]
            for key, mask in detail["knockouts"].items():
                if not key.startswith("pruning"):
                    lines.append(f"| {key} | {mask['active']} | {scores(mask)} |")
            for key, timing in detail["knockouts"].items():
                if key.startswith("pruning"):
                    lines += ["", f"Маска {key}, активно {timing['active']} полос. "
                                  f"Расчёт всех операторов занял {timing['dense_ms']:.2f} мс, "
                                  f"с удалением отключённых операторов — {timing['pruned_ms']:.2f} мс на батч. "
                                  f"Максимальная разница логитов {timing['max_logit_error']:.2g}."]

    return lines


def report():
    content = [START,
               "### Таблицы всей серии", "",
               "Порядок чисел в ячейках **локальная / дальняя пара / RC / счёт**. "
               "Лимит MAC общий внутри каждой таблицы. У каждой модели одна тренировка, сид 0.", ""]
    pending = []
    observed = set()
    for filename, (title, count) in TABLES.items():
        path = ROOT / "results" / f"{filename}.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        if len(rows) != count:
            pending.append(filename)
        if not rows:
            continue
        assert len(rows) <= count
        expected_length = 72 if filename in {"series_t3", "h2_width"} else 48
        assert all(row["seed"] == 0 and row["length"] == expected_length for row in rows)
        assert len({row["variant"] for row in rows}) == len(rows)
        assert all(row["curve"][-1]["step"] == row["steps"] for row in rows)
        if filename.startswith("h7_"):
            assert all(row["diagnostics"]["overwrite"]["revised"] > 0 for row in rows)
        observed.update(row["variant"] for row in rows)
        if filename == "series_t3":
            assert all(row["control_pass"] for row in rows)
        status = " (идёт)" if len(rows) < count else ""
        content += [f"#### {title}{status}", "", *table(rows), "", *diagnostics(rows), ""]
    if not pending:
        assert observed == set(CONFIGS)
    if pending:
        content.extend(["Ожидаются результаты " + ", ".join(pending) + ".", ""])
    return "\n".join([*content, STOP]), pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-complete", action="store_true")
    args = parser.parse_args()
    updated, pending = report()
    if args.check_complete and pending:
        raise SystemExit("incomplete measurements: " + ", ".join(pending))
    path = ROOT / "REPORT.md"
    text = path.read_text()
    if START in text:
        prefix, rest = text.split(START, 1)
        _, suffix = rest.split(STOP, 1)
        text = prefix + updated + suffix
    else:
        text = text.rstrip() + "\n\n" + updated + "\n"
    path.write_text(text)


if __name__ == "__main__":
    main()
