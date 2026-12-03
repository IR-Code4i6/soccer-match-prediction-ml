import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

import main
from src import baseline, data_pipeline, error_analysis, experiments
from src import final_evaluation, neural_network, random_forest, section46_experiments
from src import tuning


def make_matches(count=12):
    rows = []
    for index in range(count):
        home_goals = index % 4
        away_goals = (index + 1) % 3
        result = (
            "H" if home_goals > away_goals
            else "A" if home_goals < away_goals
            else "D"
        )
        rows.append({
            "Date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=index),
            "Time": "15:00",
            "HomeTeam": "Home",
            "AwayTeam": "Away",
            "FTHG": home_goals,
            "FTAG": away_goals,
            "FTR": result,
            "HST": index + 2,
            "AST": index + 1,
        })
    return pd.DataFrame(rows)


class FixedPredictions:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def fit(self, _features, _labels):
        return self

    def predict(self, _features):
        return self.predictions


def test_load_matches_validates_cleans_sorts_and_fills_time(tmp_path):
    matches = make_matches(3).iloc[[2, 0, 1]].drop(columns="Time")
    matches["FTHG"] = matches["FTHG"].astype(object)
    matches.loc[matches.index[1], "FTHG"] = "not-a-score"
    source = tmp_path / "matches.csv"
    matches.to_csv(source, index=False)

    loaded = data_pipeline.load_matches(source)

    assert len(loaded) == 2
    assert loaded["Date"].is_monotonic_increasing
    assert loaded["Time"].eq("00:00").all()
    assert pd.api.types.is_numeric_dtype(loaded["FTHG"])


def test_load_matches_reports_missing_required_columns(tmp_path):
    source = tmp_path / "incomplete.csv"
    pd.DataFrame({"Date": ["01/01/2026"]}).to_csv(source, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        data_pipeline.load_matches(source)


def test_load_matches_discards_malformed_rows_and_trims_headers(tmp_path):
    valid = make_matches(1).iloc[0].to_dict()
    invalid_date = {**valid, "Date": "not-a-date"}
    invalid_score = {**valid, "FTHG": "unknown"}
    invalid_result = {**valid, "FTR": "X"}
    missing_team = {**valid, "HomeTeam": None}
    rows = pd.DataFrame([
        valid, invalid_date, invalid_score, invalid_result, missing_team,
    ]).rename(columns={"Date": " Date ", "FTR": " FTR "})
    source = tmp_path / "messy_matches.csv"
    rows.to_csv(source, index=False)

    loaded = data_pipeline.load_matches(source)

    assert len(loaded) == 1
    assert loaded.iloc[0]["FTR"] == valid["FTR"]
    assert loaded.iloc[0]["HomeTeam"] == valid["HomeTeam"]


def test_team_record_converts_away_result_to_team_perspective():
    row = pd.Series({
        "FTR": "H", "FTHG": 2, "FTAG": 1, "HST": 5, "AST": 3,
    })

    assert data_pipeline.team_record(row, is_home=True) == {
        "goals_for": 2.0, "goals_against": 1.0,
        "points": 3.0, "shots_on_target": 5.0,
    }
    assert data_pipeline.team_record(row, is_home=False) == {
        "goals_for": 1.0, "goals_against": 2.0,
        "points": 0.0, "shots_on_target": 3.0,
    }


def test_add_history_features_requires_ten_prior_matches_and_avoids_leakage():
    matches = make_matches(12)

    featured = data_pipeline.add_history_features(matches)

    assert len(featured) == 2
    expected_last_ten = matches.iloc[:10]["FTHG"].mean()
    assert featured.iloc[0]["home_goals_for_10"] == expected_last_ten
    assert featured.iloc[0]["home_goals_for_3"] == matches.iloc[7:10]["FTHG"].mean()
    assert featured.iloc[0]["home_recent5_goals_for"] == matches.iloc[5:10]["FTHG"].mean()


def test_add_history_features_errors_when_there_are_no_eligible_matches():
    with pytest.raises(ValueError, match="No eligible matches"):
        data_pipeline.add_history_features(make_matches(10))


def test_add_history_features_handles_extreme_but_finite_match_statistics():
    matches = make_matches(12)
    matches.loc[:9, "FTHG"] = 1_000_000_000
    matches.loc[:9, "FTAG"] = 0
    matches.loc[:9, "FTR"] = "H"
    matches.loc[:9, "HST"] = 2_000_000_000

    featured = data_pipeline.add_history_features(matches)

    first_eligible = featured.iloc[0]
    assert first_eligible["home_goals_for_10"] == 1_000_000_000
    assert first_eligible["away_goals_against_10"] == 1_000_000_000
    assert first_eligible["home_shots_on_target_10"] == 2_000_000_000
    feature_values = first_eligible[
        data_pipeline.get_feature_columns(featured)
    ].to_numpy(dtype=float)
    assert np.isfinite(feature_values).all()


@pytest.mark.parametrize(
    ("group", "expected_count"),
    [("A", 4), ("B", 6), ("C", 8)],
)
def test_get_feature_columns_returns_requested_group(group, expected_count):
    columns = data_pipeline.get_feature_columns(pd.DataFrame(), group=group, window=5)

    assert len(columns) == expected_count
    assert all(column.endswith("_5") for column in columns)


def test_feature_columns_reject_unknown_group():
    with pytest.raises(ValueError, match="Feature group must be"):
        data_pipeline.get_feature_columns(pd.DataFrame(), group="D")


def test_recency_columns_cover_both_teams_and_periods():
    columns = data_pipeline.get_recency_columns()

    assert len(columns) == 16
    assert "home_recent5_points" in columns
    assert "away_older5_shots_on_target" in columns


def test_chronological_split_preserves_order_and_70_15_15_sizes():
    frame = pd.DataFrame({"row": range(20)})

    train, validation, test = data_pipeline.chronological_split(frame)

    assert [len(train), len(validation), len(test)] == [14, 3, 3]
    assert train["row"].tolist() == list(range(14))
    assert validation["row"].tolist() == list(range(14, 17))
    assert test["row"].tolist() == list(range(17, 20))


def test_chronological_split_rejects_too_few_rows():
    with pytest.raises(ValueError, match="Not enough eligible matches"):
        data_pipeline.chronological_split(pd.DataFrame({"row": [1, 2]}))


def test_baseline_evaluate_returns_metrics_and_predictions():
    result = baseline.evaluate(
        "majority",
        FixedPredictions(["H", "H", "A"]),
        pd.DataFrame({"x": [0, 1, 2]}),
        ["H", "D", "A"],
        pd.DataFrame({"x": [3, 4, 5]}),
        ["H", "D", "A"],
    )

    assert result["model"] == "majority"
    assert result["train_samples"] == 3
    assert result["test_samples"] == 3
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["confusion_matrix"] == "[[1, 0, 0], [1, 0, 0], [0, 0, 1]]"
    assert result["predictions"].tolist() == ["H", "H", "A"]


def test_baseline_evaluate_handles_single_class_test_data():
    result = baseline.evaluate(
        "single-class",
        FixedPredictions(["H", "H"]),
        pd.DataFrame({"x": [0, 1]}),
        ["H", "H"],
        pd.DataFrame({"x": [2, 3]}),
        ["H", "H"],
    )

    assert result["accuracy"] == 1.0
    assert result["macro_precision"] == pytest.approx(1 / 3)
    assert result["macro_recall"] == pytest.approx(1 / 3)
    assert result["macro_f1"] == pytest.approx(1 / 3)
    assert result["confusion_matrix"] == "[[2, 0, 0], [0, 0, 0], [0, 0, 0]]"


def test_save_dataset_summary_writes_all_split_class_combinations(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "RESULTS_DIR", tmp_path)
    frame = pd.DataFrame({
        "FTR": ["H", "D"], "Date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
    })

    baseline.save_dataset_summary(frame, frame.iloc[:0], frame.iloc[1:])

    summary = pd.read_csv(tmp_path / "baseline_data_summary.csv")
    assert len(summary) == 9
    assert set(summary["split"]) == {"Train", "Validation", "Test"}
    assert summary.loc[summary["split"] == "Validation", "class_percentage"].eq(0).all()


def test_model_builders_return_expected_pipelines():
    forest = random_forest.build_random_forest(n_estimators=7, max_depth=2)
    network = neural_network.build_neural_network((4, 2), use_pca=True)

    assert isinstance(forest, Pipeline)
    assert isinstance(forest.named_steps["imputer"], SimpleImputer)
    assert forest.named_steps["model"].n_estimators == 7
    assert forest.named_steps["model"].max_depth == 2
    assert isinstance(network.named_steps["model"], MLPClassifier)
    assert network.named_steps["model"].hidden_layer_sizes == (4, 2)
    assert "pca" in network.named_steps


@pytest.mark.parametrize(
    "name",
    ["Majority", "Logistic Regression", "Random Forest", "MLP (32)",
     "MLP (64,32)", "MLP (32) + PCA", "MLP (64,32) + PCA"],
)
def test_create_model_supports_configured_models(name):
    assert experiments.create_model(name) is not None


def test_create_model_rejects_unknown_model_name():
    with pytest.raises(ValueError, match="Unknown model"):
        experiments.create_model("not a model")


def test_experiment_evaluate_returns_hda_metrics():
    result = experiments.evaluate(
        FixedPredictions(["H", "H", "A"]),
        pd.DataFrame({"x": [3, 4, 5]}),
        ["H", "D", "A"],
    )

    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["confusion_matrix"] == [[1, 0, 0], [1, 0, 0], [0, 0, 1]]


def test_experiment_configurations_include_nine_windows_and_recency():
    configurations = list(experiments.experiment_configurations(pd.DataFrame()))

    assert len(configurations) == 10
    assert [(item["group"], item["window"]) for item in configurations[:3]] == [
        ("A", 3), ("A", 5), ("A", 10),
    ]
    assert configurations[-1]["experiment"] == "recency"
    assert len(configurations[-1]["features"]) == 16


def test_tuning_factories_capture_each_setting_and_seed():
    configurations = list(tuning.tuning_configurations())

    assert len(configurations) == 19
    first_depth_model = configurations[0][3](7)
    last_depth_model = configurations[4][3](7)
    first_leaf_model = configurations[5][3](7)

    assert first_depth_model.named_steps["model"].max_depth == 2
    assert last_depth_model.named_steps["model"].max_depth is None
    assert first_depth_model.named_steps["model"].random_state == 7
    assert first_leaf_model.named_steps["model"].min_samples_leaf == 1


def test_final_evaluation_mean_sd_ci_returns_expected_statistics():
    mean, standard_deviation, lower, upper = final_evaluation.mean_sd_ci(
        pd.Series([1.0, 2.0, 3.0])
    )

    assert mean == pytest.approx(2.0)
    assert standard_deviation == pytest.approx(1.0)
    assert lower < mean < upper


def test_error_analysis_evaluate_split_returns_metrics_records_and_matrix():
    frame = pd.DataFrame({
        "Date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
        "HomeTeam": ["A", "B", "C"],
        "AwayTeam": ["B", "C", "A"],
        "FTR": ["H", "D", "A"],
        "feature": [0, 1, 2],
    })

    summary, class_rows, records, matrix = error_analysis.evaluate_split(
        FixedPredictions(["H", "H", "A"]),
        frame,
        ["feature"],
        "test model",
        "validation",
    )

    assert summary["samples"] == 3
    assert summary["accuracy"] == pytest.approx(2 / 3)
    assert len(class_rows) == 3
    assert records["correct"].tolist() == [True, False, True]
    assert matrix.tolist() == [[1, 0, 0], [1, 0, 0], [0, 0, 1]]


def test_error_analysis_plot_writes_confusion_matrix(tmp_path):
    error_analysis.plot_confusion_matrix(
        np.array([[2, 0, 0], [0, 1, 0], [0, 0, 3]]),
        "Validation",
        tmp_path / "matrix.png",
    )

    assert (tmp_path / "matrix.png").is_file()


def test_section46_configurations_and_helpers():
    configs = section46_experiments.configurations()
    actual = ["H"] * 15 + ["D"] * 6 + ["A"] * 7
    metrics = section46_experiments._metrics(actual, actual)
    interval = section46_experiments._mean_sd_ci([0, 1, 2, 3, 4])

    assert len(configs) == 10
    assert configs[0].config_id == section46_experiments.BASELINE_ID
    assert metrics["validation_accuracy"] == 1.0
    assert metrics["validation_macro_f1"] == 1.0
    assert interval["mean"] == pytest.approx(2.0)
    assert interval["ci_low"] < interval["mean"] < interval["ci_high"]


@pytest.mark.parametrize("task", ["baseline", "experiments"])
def test_main_routes_model_tasks(task, monkeypatch):
    calls = []
    monkeypatch.setattr(main, "run_baselines", lambda: calls.append("baseline"))
    monkeypatch.setattr(main, "run_experiments", lambda: calls.append("experiments"))
    monkeypatch.setattr("sys.argv", ["main.py", "--task", task])

    main.main()

    assert calls == [task]


def test_main_pipeline_task_prints_split_sizes(monkeypatch, capsys):
    splits = tuple(pd.DataFrame({"FTR": ["H"]}) for _ in range(3))
    monkeypatch.setattr(main, "prepare_data", lambda: splits)
    monkeypatch.setattr("sys.argv", ["main.py", "--task", "pipeline"])

    main.main()

    output = capsys.readouterr().out
    assert "Training examples: 1" in output
    assert "Validation examples: 1" in output
    assert "Test examples: 1" in output
