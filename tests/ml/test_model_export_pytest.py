#  Licensed to Elasticsearch B.V. under one or more contributor
#  license agreements. See the NOTICE file distributed with
#  this work for additional information regarding copyright
#  ownership. Elasticsearch B.V. licenses this file to you under
#  the Apache License, Version 2.0 (the "License"); you may
#  not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
# 	http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing,
#  software distributed under the License is distributed on an
#  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
#  KIND, either express or implied.  See the License for the
#  specific language governing permissions and limitations
#  under the License.

"""Compare exported tree ensembles with the predictions of the source model."""

import numpy as np
import pandas as pd
import pytest

from eland.ml.transformers import get_model_transformer

xgboost = pytest.importorskip("xgboost")

FEATURES = ["a", "b", "c"]


def _data():
    rng = np.random.default_rng(0)
    x = rng.random((200, 3)).astype(np.float32)
    return x, x[:, 0] + 2 * x[:, 1] - x[:, 2]


def _leaf_value(tree, row):
    nodes = {node["node_index"]: node for node in tree["tree_structure"]}
    node = nodes[0]
    while "leaf_value" not in node:
        value = row[node["split_feature"]]
        threshold = node["threshold"]
        go_left = {"lt": value < threshold, "lte": value <= threshold}
        child = "left_child" if go_left[node["decision_type"]] else "right_child"
        node = nodes[node[child]]
    return node["leaf_value"]


def _predict(model, feature_names, rows):
    """Evaluate a serialized ensemble as Elasticsearch does."""
    transformer = get_model_transformer(model, feature_names=feature_names)
    ensemble = transformer.transform().serialize_model()["trained_model"]["ensemble"]
    ((aggregator, config),) = ensemble["aggregate_output"].items()
    weights = config.get("weights", [1.0] * len(ensemble["trained_models"]))
    result = []
    for row in rows:
        total = sum(
            weight * _leaf_value(tree["tree"], row)
            for weight, tree in zip(weights, ensemble["trained_models"])
        )
        if aggregator == "logistic_regression":
            total = 1.0 / (1.0 + np.exp(-total))
        result.append(total)
    return np.array(result)


@pytest.mark.parametrize("base_score", [None, 0.5, 0.9])
def test_xgboost_logistic_regressor_base_score(base_score):
    x, y = _data()
    model = xgboost.XGBRegressor(
        objective="reg:logistic", base_score=base_score, n_estimators=5
    ).fit(x, y > 1)

    np.testing.assert_allclose(
        _predict(model, FEATURES, x), model.predict(x), rtol=1e-5
    )


@pytest.mark.parametrize("base_score", [None, 0.5, 0.9])
def test_xgboost_binary_classifier_base_score(base_score):
    x, y = _data()
    model = xgboost.XGBClassifier(base_score=base_score, n_estimators=5).fit(x, y > 1)

    np.testing.assert_allclose(
        _predict(model, FEATURES, x), model.predict_proba(x)[:, 1], rtol=1e-5
    )


def test_xgboost_feature_names_that_look_positional():
    x, y = _data()
    names = ["f2", "f0", "f1"]
    frame = pd.DataFrame(x, columns=names)
    model = xgboost.XGBRegressor(n_estimators=5).fit(frame, y)

    np.testing.assert_allclose(
        _predict(model, names, x), model.predict(frame), rtol=1e-5
    )
