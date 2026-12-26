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

"""Compare exported LightGBM classifiers with the predictions of the source model."""

import numpy as np
import pytest

from eland.ml.transformers import get_model_transformer

lightgbm = pytest.importorskip("lightgbm")

FEATURES = ["a", "b", "c"]
RANDOM_FOREST = {"boosting_type": "rf", "bagging_freq": 1, "bagging_fraction": 0.7}


def _leaf_value(tree, row):
    nodes = {node["node_index"]: node for node in tree["tree_structure"]}
    node = nodes[0]
    while "leaf_value" not in node:
        go_left = row[node["split_feature"]] <= node["threshold"]
        node = nodes[node["left_child" if go_left else "right_child"]]
    return np.atleast_1d(node["leaf_value"])


def _predict_proba(model, rows):
    """Evaluate a serialized ensemble as Elasticsearch does."""
    transformer = get_model_transformer(
        model,
        feature_names=FEATURES,
        classification_labels=None,
        classification_weights=None,
    )
    ensemble = transformer.transform().serialize_model()["trained_model"]["ensemble"]
    config = ensemble["aggregate_output"]["logistic_regression"]
    weights = config.get("weights", [1.0] * len(ensemble["trained_models"]))
    result = []
    for row in rows:
        total = sum(
            weight * _leaf_value(tree["tree"], row)
            for weight, tree in zip(weights, ensemble["trained_models"])
        )
        if len(total) == 1:
            positive = 1.0 / (1.0 + np.exp(-total[0]))
            result.append([1.0 - positive, positive])
        else:
            exp = np.exp(total - total.max())
            result.append(exp / exp.sum())
    return np.array(result)


@pytest.mark.parametrize("num_classes", [2, 3])
@pytest.mark.parametrize(
    "params",
    [{}, RANDOM_FOREST, {"sigmoid": 2.0}, {**RANDOM_FOREST, "sigmoid": 2.0}],
    ids=["gbdt", "rf", "sigmoid", "rf-sigmoid"],
)
def test_lightgbm_classifier_probabilities(params, num_classes):
    rng = np.random.default_rng(0)
    x = rng.random((300, 3))
    score = x[:, 0] + 2 * x[:, 1] - x[:, 2]
    y = np.digitize(score, [1.0] if num_classes == 2 else [0.6, 1.4])
    model = lightgbm.LGBMClassifier(n_estimators=6, max_depth=3, **params).fit(x, y)

    np.testing.assert_allclose(
        _predict_proba(model, x[:50]), model.predict_proba(x[:50]), rtol=1e-5
    )
