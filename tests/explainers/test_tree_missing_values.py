"""SHAP values of scikit-learn trees when the data has missing values (NaN).

All data here is random. Two properties are checked:

* additivity: the SHAP values plus the expected value equal the model's own output;
* agreement with the `shap` package, which computes the same quantity independently.
"""

import warnings

import numpy as np
import pytest
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

import fasttreeshap

# "v2" picks the v2_1 memory layout on its own, so v2_2 is named to cover the other one
ALGORITHMS = ("v0", "v1", "v2", "v2_2")
TOLERANCE = 1e-8
# the background-data methods work partly in 32-bit floats, with or without gaps
BACKGROUND_TOLERANCE = 1e-6
ROWS, COLUMNS = 600, 6
GAPS = 0.3
SHALLOW = 6  # deep trees make v2 fall back to v1, so v2 is only really tested on shallow ones

CLASSIFIERS = {
    "random_forest": lambda: RandomForestClassifier(n_estimators=20, max_depth=SHALLOW, random_state=0),
    "extra_trees": lambda: ExtraTreesClassifier(n_estimators=20, max_depth=SHALLOW, random_state=0),
    "decision_tree": lambda: DecisionTreeClassifier(max_depth=SHALLOW, random_state=0),
}
REGRESSORS = {
    "random_forest": lambda: RandomForestRegressor(n_estimators=20, max_depth=SHALLOW, random_state=0),
    "extra_trees": lambda: ExtraTreesRegressor(n_estimators=20, max_depth=SHALLOW, random_state=0),
    "decision_tree": lambda: DecisionTreeRegressor(max_depth=SHALLOW, random_state=0),
}
# (gaps in the training data, gaps in the rows being explained)
SCENARIOS = {
    "no_gaps": (False, False),
    "gaps_in_both": (True, True),
    "gaps_only_when_explaining": (False, True),
    "gaps_only_in_training": (True, False),
}


def with_gaps(X, share=GAPS, columns=slice(None), seed=1):
    gapped = X.copy()
    part = gapped[:, columns]
    part[np.random.default_rng(seed).random(part.shape) < share] = np.nan
    gapped[:, columns] = part
    return gapped


def made_up_data():
    X = np.random.default_rng(0).normal(size=(ROWS, COLUMNS))
    return X, (X[:, 0] + X[:, 1] > 0).astype(int), X[:, 0] + X[:, 1] * X[:, 2]


def train_and_explain_rows(scenario):
    X, labels, target = made_up_data()
    gaps_in_training, gaps_when_explaining = SCENARIOS[scenario]
    train = with_gaps(X) if gaps_in_training else X
    explain = with_gaps(X, seed=2) if gaps_when_explaining else X
    return train, explain, labels, target


def model_output(model, X):
    """The model's own output as (rows, outputs)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return model.predict(X).reshape(-1, 1)


def as_array(values):
    """SHAP values as (rows, columns, outputs), whichever shape a package returns."""
    if isinstance(values, list):
        return np.stack(values, axis=-1)
    return values if values.ndim == 3 else values[..., None]


def explain(model, X, algorithm, **options):
    explainer = fasttreeshap.TreeExplainer(model, algorithm=algorithm, n_jobs=1, **options)
    with warnings.catch_warnings():
        # a silent fall back from v2 to v1 would leave v2 untested
        warnings.filterwarnings("error", message=".*memory issue.*")
        values = explainer.shap_values(X, check_additivity=False)
    return explainer, as_array(values)


def assert_adds_up(explainer, values, expected_output, tolerance=TOLERANCE):
    total = values.sum(axis=1) + np.atleast_1d(explainer.expected_value)
    np.testing.assert_allclose(total, expected_output, rtol=0, atol=tolerance)


def reference_values(model, X, **options):
    shap = pytest.importorskip("shap", minversion="0.49.1")
    explainer = shap.TreeExplainer(model, **options)
    return as_array(explainer.shap_values(X, check_additivity=False))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("name", CLASSIFIERS)
def test_classifiers(name, scenario, algorithm):
    train, rows, labels, _ = train_and_explain_rows(scenario)
    model = CLASSIFIERS[name]().fit(train, labels)
    explainer, values = explain(model, rows, algorithm)
    assert_adds_up(explainer, values, model_output(model, rows))
    np.testing.assert_allclose(values, reference_values(model, rows), rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("name", REGRESSORS)
def test_regressors(name, scenario, algorithm):
    train, rows, _, target = train_and_explain_rows(scenario)
    model = REGRESSORS[name]().fit(train, target)
    explainer, values = explain(model, rows, algorithm)
    assert_adds_up(explainer, values, model_output(model, rows))
    np.testing.assert_allclose(values, reference_values(model, rows), rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("algorithm", ("v0", "v1", "auto"))
def test_deep_forest_with_gaps_in_a_few_columns(algorithm):
    """Many deep trees, only some columns incomplete. Trees this deep are beyond v2."""
    X, labels, _ = made_up_data()
    gapped = with_gaps(X, columns=slice(0, 2))
    noisy = np.where(np.random.default_rng(3).random(ROWS) < 0.2, 1 - labels, labels)
    model = RandomForestClassifier(n_estimators=100, max_depth=40, random_state=0).fit(gapped, noisy)
    explainer, values = explain(model, gapped, algorithm)
    assert_adds_up(explainer, values, model.predict_proba(gapped))
    np.testing.assert_allclose(values, reference_values(model, gapped), rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_one_row_that_is_entirely_missing(algorithm):
    train, _, labels, _ = train_and_explain_rows("gaps_in_both")
    model = CLASSIFIERS["random_forest"]().fit(train, labels)
    rows = np.full((1, COLUMNS), np.nan)
    explainer, values = explain(model, rows, algorithm)
    assert_adds_up(explainer, values, model.predict_proba(rows))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("model_class", (HistGradientBoostingClassifier, HistGradientBoostingRegressor))
def test_hist_gradient_boosting(model_class, algorithm):
    train, rows, labels, target = train_and_explain_rows("gaps_in_both")
    is_classifier = model_class is HistGradientBoostingClassifier
    model = model_class(max_iter=20, max_depth=SHALLOW, random_state=0).fit(
        train, labels if is_classifier else target)
    explainer, values = explain(model, rows, algorithm)
    raw = model.decision_function(rows) if is_classifier else model.predict(rows)
    assert_adds_up(explainer, values, raw.reshape(-1, 1))


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_isolation_forest(algorithm):
    train, rows, _, _ = train_and_explain_rows("gaps_in_both")
    model = IsolationForest(n_estimators=20, max_samples=64, random_state=0).fit(train)
    _, values = explain(model, rows, algorithm)
    np.testing.assert_allclose(values, reference_values(model, rows), rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("algorithm", ("v0", "v1"))
def test_interaction_values_sum_to_the_shap_values(algorithm):
    train, rows, labels, _ = train_and_explain_rows("gaps_in_both")
    model = CLASSIFIERS["random_forest"]().fit(train, labels)
    explainer, values = explain(model, rows[:50], algorithm)
    interactions = np.stack(explainer.shap_interaction_values(rows[:50]), axis=-1)
    np.testing.assert_allclose(interactions.sum(axis=2), values, rtol=0, atol=TOLERANCE)


def test_approximate_values_add_up():
    train, rows, labels, _ = train_and_explain_rows("gaps_in_both")
    model = CLASSIFIERS["random_forest"]().fit(train, labels)
    explainer = fasttreeshap.TreeExplainer(model, n_jobs=1)
    values = as_array(explainer.shap_values(rows, approximate=True, check_additivity=False))
    assert_adds_up(explainer, values, model.predict_proba(rows))


def test_background_data_method_with_gaps():
    train, rows, labels, _ = train_and_explain_rows("gaps_in_both")
    model = CLASSIFIERS["random_forest"]().fit(train, labels)
    options = {"data": train[:100], "feature_perturbation": "interventional"}
    explainer, values = explain(model, rows[:50], "v1", **options)
    np.testing.assert_allclose(
        values, reference_values(model, rows[:50], **options), rtol=0, atol=BACKGROUND_TOLERANCE)
    assert_adds_up(explainer, values, model.predict_proba(rows[:50]), tolerance=BACKGROUND_TOLERANCE)


def test_background_rows_with_gaps_reach_the_same_nodes_as_in_scikit_learn():
    train, _, labels, _ = train_and_explain_rows("gaps_in_both")
    model = CLASSIFIERS["random_forest"]().fit(train, labels)
    background = train[:100]  # the explainer keeps at most 100 background rows
    explainer = fasttreeshap.TreeExplainer(
        model, data=background, feature_perturbation="tree_path_dependent", n_jobs=1)
    for estimator, tree in zip(model.estimators_, explainer.model.trees):
        reached = estimator.decision_path(background.astype(np.float32)).sum(axis=0)
        np.testing.assert_array_equal(tree.node_sample_weight, np.asarray(reached).ravel())
