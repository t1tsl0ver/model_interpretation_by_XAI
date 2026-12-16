"""Проверки объяснений без загрузки iol_model.pkl."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from xai_app.decision import (DecisionAudit, Direction, Group, Pair, audit_decision,
                              explain_directions, explain_view, explain_votes, vote_result)
from xai_app.decision_report import contrasts, decision_lines
from xai_app.iol import FIELDS
from xai_app.report import EXPECTED_SOURCES, LENSES, Study
from xai_app.trace import Route


def pair(gap):
    return Pair(gap, 0, 0.25, 0, 0, ("num__al_mm",), (gap,), (1,), (0,))


def route(votes=5):
    return Route(12, 12, False, votes, False, False, 0.5, "HIGH", (18.6, 18.5, 18),
                 (11.5,)*4, (("baseline", 12), ("high_side_disagreement", 18)),
                 (12,) + (18,)*7, False)


class VoteTests(unittest.TestCase):
    def test_control_report_keeps_both_examples(self):
        eyes = {name: dict.fromkeys(FIELDS, i) for i, name in enumerate(("A", "B"))}

        def diagnostic(model, eye, result, details):
            self.assertTrue(details)
            name = "A" if eye == eyes["A"] else "B"
            routes, groups, directions = {}, {}, {}
            for lens, source in zip(LENSES, EXPECTED_SOURCES[name]):
                votes = 5 if lens == "IOL0054" else 0
                high = name == "B"
                raw = 1.0 if high else -1.0
                p = 0.73105857863 if high else 0.26894142137
                power = 18 if votes and high else 21 if votes else 12
                routes[lens] = replace(route(votes), side="HIGH" if high else "LOW", high=p,
                                       choices=((source, power),), stages=(12,) + (power,)*7)
                groups[lens] = tuple(Group(i, (pair(0.5 if votes else 0.25),)*4) for i in range(5))
                directions[lens] = Direction(0, raw, p, {"num__al_mm": raw})
            return routes, [DecisionAudit(groups, directions)]

        with TemporaryDirectory() as d:
            path = Path(d) / "report.md"
            study = Study(NS(eyes=eyes), Mock(), path, diagnostic)
            study.predict = Mock()
            study.controls()
            study.save()
            self.assertFalse(study.errors)
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text.count("<summary>Пара "), 120)
            for token in ("`11111` | 20 | 5/5", "`00000` | 0 | 0/5", "переход от A к B",
                          "IOL0020 0/5 голосов, у IOL0054 5/5"):
                self.assertIn(token, text)

    def test_strict_threshold_and_block(self):
        yes = Group(0, (pair(-0.5),)*4)
        no = Group(1, (pair(0.5), pair(0.25), pair(-0.125), pair(-0.5)))
        self.assertFalse(pair(-0.25).passed)
        self.assertEqual(no.failed, (2, 3))
        self.assertEqual(no.margin, -0.125)
        self.assertEqual(vote_result([yes]*2 + [no]*3, False), (2, False))
        self.assertEqual(vote_result([yes]*3 + [no]*2, False), (3, True))
        self.assertEqual(vote_result([yes]*5, True), (5, False))
        with self.assertRaises(ValueError):
            vote_result([yes]*4, False)
        with self.assertRaises(ValueError):
            vote_result([Group(0, yes.pairs[:3])]*5, False)

    def test_reconstruct_and_compare_core(self):
        import pandas as pd

        frame = pd.DataFrame(dict(iol_model_id=["B", "A"], r507_final_flag=[True, False],
                                  r616p_flag=[False, True], r616=[False, True]))
        policies = [NS(outer_fold=i, views=range(4)) for i in range(5)]
        backend = NS(_disagreement=NS(_prepare=Mock(return_value=frame)),
                     _disagreement_artifact=NS(policies=policies))
        routes = {"A": route(), "B": replace(route(), blocked=True)}
        with patch("xai_app.decision.explain_view", return_value=[pair(1), pair(-1)]) as fn:
            groups = explain_votes(backend, frame, routes)
            self.assertEqual(fn.call_count, 20)
            self.assertEqual(groups["A"][0].pairs[1].gap, -1)
            with self.assertRaises(ValueError):
                explain_votes(backend, frame, {**routes, "A": route(4)})
            frame.loc[0, "r616p_flag"] = True
            with self.assertRaises(ValueError):
                explain_votes(backend, frame, routes)

    def test_markdown_and_contrasts(self):
        direction = Direction(-0.25, 0, 0.5, {"num__al_mm": 0.5, "num__acd": -0.25})
        routes = {"IOL0054": route(), "IOL0020": replace(route(0), choices=(("baseline", 12),),
                                                          stages=(12,)*8)}
        groups = {lens: tuple(Group(i, (pair(gap),)*4) for i in range(5))
                  for lens, gap in (("IOL0054", -0.5), ("IOL0020", 0.25))}
        audit = DecisionAudit(groups, dict.fromkeys(routes, direction))
        text = "\n".join(decision_lines(audit, routes, ["IOL0054"]) + contrasts(audit, audit))
        self.assertEqual(text.count("<summary>Пара "), 20)
        self.assertEqual(text.count("<details>"), text.count("</details>"))
        for token in ("Голосов меньше трёх", "Выбрано 12 дптр", "Выбрано 18 дптр",
                      "Осевая длина", "Глубина передней камеры", "5.4", "βz − SHAP",
                      "Запас IOL0054", "1, 2, 3, 4", "0.500000"):
            self.assertIn(token, text)


class DecompositionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import pandas as pd
        from lightgbm import LGBMClassifier, LGBMRegressor
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LinearRegression
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        x = np.arange(60, dtype=float)
        data = pd.DataFrame({"al_mm": x, "iol_model_id": ["L1", "L2", "L3"]*20})
        pre = ColumnTransformer([("num", StandardScaler(), ["al_mm"]),
                                 ("cat", OneHotEncoder(sparse_output=False), ["iol_model_id"])])
        matrix = pre.fit_transform(data)
        params = dict(n_estimators=8, num_leaves=4, min_child_samples=2, n_jobs=1, verbosity=-1)
        target = np.cos(x/10)
        cls.view = NS(preprocessor=pre, linear_model=LinearRegression().fit(matrix, target),
                      tree_model=LGBMRegressor(**params).fit(matrix, target), threshold=0.1)
        cls.model = LGBMClassifier(**params).fit(matrix, (target > 0).astype(int))
        cls.data = data.iloc[[5, 30, 52]].reset_index(drop=True)
        cls.backend = NS(_late_specialist=NS(_feature_frame=lambda frame: frame),
                         _late_specialist_artifact=NS(side_preprocessor=pre, side_model=cls.model))

    def test_linear_and_tree_terms(self):
        for item in explain_view(self.view, self.data):
            terms = list(item.terms())
            self.assertAlmostEqual(item.intercept + sum(t[3] for t in terms), item.linear, places=10)
            self.assertAlmostEqual(item.tree_base + sum(t[4] for t in terms), item.tree, places=10)
            self.assertAlmostEqual(item.intercept-item.tree_base + sum(t[5] for t in terms),
                                   item.gap, places=10)
        with self.assertRaises(ValueError):
            explain_view(NS(**{**vars(self.view), "threshold": float("nan")}), self.data)

    def test_binary_tree_shap(self):
        probs = self.model.booster_.predict(self.view.preprocessor.transform(self.data))
        routes = {lens: replace(route(), high=p, side="HIGH" if p >= 0.5 else "LOW")
                  for lens, p in zip(self.data.iol_model_id, probs)}
        result = explain_directions(self.backend, self.data, dict(reversed(routes.items())))
        self.assertEqual({r.side for r in routes.values()}, {"HIGH", "LOW"})
        for lens, d in result.items():
            self.assertAlmostEqual(d.base + sum(d.terms.values()), d.raw, places=10)
            self.assertAlmostEqual(d.probability, routes[lens].high, places=10)
        routes["L1"] = replace(routes["L1"], high=0.123)
        with self.assertRaises(ValueError):
            explain_directions(self.backend, self.data, routes)

    def test_exact_half_and_isolated_failures(self):
        import numpy as np

        support = self.data.assign(r667_side_operational="HIGH")
        routes = dict.fromkeys(support.iol_model_id, route())
        with patch("xai_app.decision._tree", return_value=(np.zeros(3), np.zeros((3, 5)))):
            audit, error = audit_decision(self.backend, self.data, support, routes)
            self.assertIn("R616", error[0])
            self.assertEqual(audit.directions["L1"].probability, 0.5)
        with patch("xai_app.decision.explain_votes", return_value={"verified": True}):
            audit, error = audit_decision(self.backend, self.data, support, routes)
            self.assertIn("R667", error[0])
            self.assertIsNone(audit.directions)
            self.assertTrue(audit.groups["verified"])
            self.assertEqual(routes["L1"].stages[-1], 18)

    def test_reject_inconsistent_tree_and_nan(self):
        import numpy as np
        from xai_app.decision import _tree

        for bad in (1, np.nan, np.inf):
            booster = Mock()
            booster.predict.side_effect = [np.array([0]), np.array([[bad, 0]])]
            with self.assertRaises(ValueError):
                _tree(booster, np.zeros((1, 1)))
