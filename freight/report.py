import argparse
import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt


def money(value):
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def write_report(summary, chart, output):
    report = Document()
    for section in report.sections:
        section.top_margin = Inches(0.6)
        section.bottom_margin = Inches(0.6)
        section.left_margin = Inches(0.72)
        section.right_margin = Inches(0.72)
    normal = report.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    report.styles["Heading 1"].font.size = Pt(15)
    report.core_properties.title = "Freight rate prediction"
    report.core_properties.subject = "Model evaluation and fixed December shipment forecast"

    development = summary["training"]
    validation = summary["submission"]
    audit = summary["october_audit"]
    correlation = list(summary["quote_correlations"].values())
    report.add_heading("Freight rate prediction", 0)
    report.add_paragraph(
        f"{summary['selected']} gave the best result in the model comparison and was used for the "
        f"{validation['rows']:,} November and December predictions. On the October holdout, its mean "
        f"absolute error was {money(audit['selected']['mae'])} per load. The equipment-based baseline "
        f"had an error of {money(audit['baseline']['mae'])}."
    )

    report.add_heading("Preparing the data", 1)
    report.add_paragraph(
        f"Of {development['rows']:,} labeled loads, {development['missing_weight']:,} had missing weight "
        f"and {development['nonpositive_weight']:,} had nonpositive weight. Both were treated as missing. "
        "Weights were filled with the median for that equipment type, calculated from the training "
        "portion of each split. An extra feature marks rows where weight was filled. "
        f"Market index was missing in {development['missing_market']:,} development rows and "
        f"{validation['missing_market']:,} validation rows. The selected model works without this field."
    )
    report.add_paragraph(
        "The regressors were trained on log price per mile. Predictions were converted back to a "
        "total price using shipment distance. Features include distance, equipment, pickup and delivery "
        "cities, coordinates, weight, and day of week. "
        f"Monthly quote-signal correlations with price per mile ranged from {min(correlation):.2f} to "
        f"{max(correlation):.2f}. This change in direction was the reason for excluding quote_signal. "
        "Median market index moved from "
        f"{development['median_market']:.3f} in development to {validation['median_market']:.3f} in validation."
    )

    report.add_heading("Choosing the model", 1)
    report.add_paragraph(
        "The split follows the prediction task. Training ends in October, while the submission covers "
        "November and December. For model selection, July, August, and September were each predicted "
        "using only earlier months. The table combines errors across those three months. "
        "Selection used MAE in dollars, preferring the simpler model when results were within 1%. "
        "The chosen model was checked once on October before being refit on January through October."
    )
    table = report.add_table(rows=1, cols=4)
    table.style = "Light Shading Accent 1"
    for cell, label in zip(table.rows[0].cells, ("Candidate", "MAE", "RMSE", "Signed bias")):
        cell.text = label
    for name, values in summary["pooled_comparison"].items():
        for cell, label in zip(table.add_row().cells, (
            name, money(values["mae"]), money(values["rmse"]), money(values["bias"]),
        )):
            cell.text = label
    if not summary["catboost_compared"]:
        report.add_paragraph("The tree model in this comparison was scikit-learn histogram boosting. CatBoost was not tested.")
    report.add_paragraph(
        f"On October's {audit['selected']['rows']:,} loads, RMSE was "
        f"{money(audit['selected']['rmse'])} and mean prediction error was "
        f"{money(audit['selected']['bias'])}. The negative error indicates underprediction on average. "
        "Expensive loads remain a weakness. "
        f"The {audit['tail']['rows']} loads above the earlier training 99th percentile "
        f"({money(audit['tail_threshold'])}) had MAE of {money(audit['tail']['mae'])}, "
        f"compared with {money(audit['other']['mae'])} for the remaining loads."
    )

    report.add_page_break()
    report.add_heading("New cities and the December shipment", 0)
    holdout = summary["city_holdout"]
    report.add_paragraph(
        f"There are {len(validation['unseen_cities'])} cities in validation that never appear in training, "
        f"affecting {validation['unseen_city_loads']:,} loads. To check this case, eight development cities "
        "were excluded from training. The model was then tested on "
        f"{holdout['rows']:,} October loads involving those cities, giving MAE of {money(holdout['mae'])}. "
        "Coordinates allow the model to use location information when the city name is unfamiliar."
    )
    report.add_paragraph(
        "The fixed shipment is Lexington to Fort Wayne, 360 miles, Dry Van, and 32,000 lb. "
        f"The December file has no market index or quote signal. Its predictions use "
        f"{summary['december_model']} and coordinates looked up from the training data. "
        f"Predicted prices range from {money(summary['december_range']['min'])} to "
        f"{money(summary['december_range']['max'])}. The calendar feature is day of week, "
        "so the same weekday gives the same price for this fixed shipment."
    )
    report.add_picture(str(chart), width=Inches(7.0))
    if summary["official_chart"]:
        report.add_paragraph("The supplied score.py validated both CSVs and generated candidate_december.png.")
    else:
        report.add_paragraph(
            "Local preview. The supplied scorer could not run in this environment. Regenerate this report "
            "with the official scorer chart before submission."
        )
    report.add_paragraph(
        "All accuracy figures use labeled development data. Spotter scores the unlabeled validation "
        "predictions after submission."
    )
    report.save(output)


def main():
    parser = argparse.ArgumentParser(description="Create the DOCX assessment report.")
    parser.add_argument("summary", type=Path)
    parser.add_argument("chart", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_report(json.loads(args.summary.read_text(encoding="utf-8")), args.chart, args.output)


if __name__ == "__main__":
    main()
