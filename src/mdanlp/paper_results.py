"""Published results of Berkin, Aerts & Van Caneghem (2023), Tables 5 and 6.

``PAPER[task][model] = (accuracy intra, F1 intra, accuracy inter, F1 inter)`` on the 15% test
set; used by ``scripts/compare_with_paper.py`` and the notebooks to put re-runs next to the
published numbers.
"""

# Berkin, Aerts & Van Caneghem (2023), Tables 5 and 6: (accuracy, F1) intra, (accuracy, F1) inter.
PAPER = {
    "Level 1": {"nb": (.80, .80, .92, .92), "lr": (.82, .82, .92, .92), "svm": (.84, .84, .92, .92),
                "rf": (.83, .83, .89, .89), "dt": (.76, .75, .75, .75)},
    "Level 2": {"nb": (.73, .73, .86, .86), "lr": (.81, .81, .83, .83), "svm": (.80, .80, .85, .85),
                "rf": (.83, .83, .78, .79), "dt": (.68, .68, .63, .63)},
    "A1": {"nb": (.88, .88, .91, .91), "lr": (.91, .91, .92, .92), "svm": (.93, .93, .94, .94),
           "rf": (.91, .91, .94, .94), "dt": (.77, .77, .77, .77)},
    "A2": {"nb": (.87, .87, .90, .90), "lr": (.85, .85, .87, .87), "svm": (.89, .89, .92, .92),
           "rf": (.85, .85, .89, .89), "dt": (.68, .67, .73, .72)},
    "A3": {"nb": (.84, .84, .92, .92), "lr": (.84, .83, .93, .92), "svm": (.88, .88, .91, .91),
           "rf": (.85, .84, .92, .93), "dt": (.73, .72, .82, .82)},
    "A4": {"nb": (.88, .88, .89, .89), "lr": (.85, .84, .90, .90), "svm": (.89, .89, .93, .93),
           "rf": (.84, .84, .88, .88), "dt": (.64, .62, .69, .67)},
    "B1": {"nb": (.86, .86, .82, .81), "lr": (.94, .94, .85, .83), "svm": (.94, .94, .85, .84),
           "rf": (.93, .92, .88, .85), "dt": (.92, .92, .81, .80)},
    "B2": {"nb": (.88, .87, .82, .79), "lr": (.89, .89, .79, .72), "svm": (.88, .87, .85, .83),
           "rf": (.90, .89, .81, .75), "dt": (.73, .76, .81, .78)},
    "B3": {"nb": (.79, .79, .74, .74), "lr": (.81, .80, .74, .74), "svm": (.82, .82, .76, .76),
           "rf": (.80, .79, .74, .74), "dt": (.71, .67, .59, .58)},
    "B4": {"nb": (.84, .83, .81, .79), "lr": (.83, .80, .83, .79), "svm": (.85, .83, .85, .83),
           "rf": (.83, .82, .83, .81), "dt": (.78, .72, .78, .68)},
}
NAMES = {"Level 1": "Performance vs non-performance", "Level 2": "With vs without attribution",
         "A1": "Nature of effect", "A2": "Valence of effect", "A3": "Effect quantitative/qualitative",
         "A4": "Level of effect", "B1": "Direction of cause-effect", "B2": "Cause quantitative/qualitative",
         "B3": "Nature of cause", "B4": "Locus of causality"}


def paper_table():
    """The published results as a long table: task, model, setting, accuracy, f1."""
    import pandas as pd

    rows = [{"task": task, "model": model, "setting": setting, "accuracy": v[i], "f1": v[i + 1]}
            for task, models in PAPER.items() for model, v in models.items()
            for i, setting in ((0, "intra"), (2, "inter"))]
    return pd.DataFrame(rows)
