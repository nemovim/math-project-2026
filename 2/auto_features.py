"""Greedy, role-constrained feature screening for the course Gaussian Naive Bayes."""

from dataclasses import dataclass
from itertools import groupby
from math import exp, sqrt
from statistics import NormalDist, correlation, fmean, pvariance

from bayes import FEATURES, ZeroVarianceError, outlier_probability, training


@dataclass
class FeatureEvidence:
    values_by_class: tuple
    separation: float | None
    density_overlap: float | None


def feature_evidence(rows_by_class, name):
    values = tuple([FEATURES[name](row) for row in rows] for rows in rows_by_class)
    v0, v1 = (pvariance(group) for group in values)
    if min(v0, v1) == 0:
        # The unsmoothed Gaussian classifier cannot fit this feature.
        return FeatureEvidence(values, None, None)
    m0, m1 = (fmean(group) for group in values)
    mean_gap = m0 - m1
    # Squared Hellinger distance between the fitted univariate Gaussians.
    affinity = sqrt(2 * sqrt(v0 * v1) / (v0 + v1)) * exp(-mean_gap**2 / (4 * (v0 + v1)))
    # Explanatory only: the area under the lower of the two density curves.
    density_overlap = NormalDist(m0, sqrt(v0)).overlap(NormalDist(m1, sqrt(v1)))
    return FeatureEvidence(values, max(0.0, 1 - affinity), density_overlap)


@dataclass
class CandidateHistory:
    """Accumulate within-month average precision, weighted by observed outlier days."""
    weighted_ap: float = 0.0
    weighted_baseline: float = 0.0
    outliers: int = 0
    months: int = 0
    wins: int = 0

    def result(self):
        if not self.outliers:
            return None, None, "warmup"
        ap = self.weighted_ap / self.outliers
        baseline = self.weighted_baseline / self.outliers
        if ap <= baseline:
            return ap, baseline, "below_or_at_baseline"
        if 2 * self.wins <= self.months:
            return ap, baseline, "no_majority_of_months"
        return ap, baseline, "passed"


def average_precision(labels, probabilities):
    """Area under the step precision-recall curve; tied scores enter together."""
    positives = sum(labels)
    if not positives:
        raise ValueError("Average precision requires at least one positive day")
    ranked = sorted(zip(probabilities, labels), reverse=True)
    found = seen = 0
    ap = 0.0
    for _, group in groupby(ranked, key=lambda pair: pair[0]):
        outcomes = [label for _, label in group]
        hits = sum(outcomes)
        found += hits
        seen += len(outcomes)
        ap += (hits / positives) * (found / seen)
    return ap


def update_candidate_history(history, fit_rows, fit_labels, next_rows, next_labels):
    """Use finished months only. Months with a single class have no ranking contrast."""
    positives = sum(next_labels)
    if positives == 0 or positives == len(next_labels):
        return
    baseline = positives / len(next_labels)
    for name, record in history.items():
        try:
            model = training(fit_rows, fit_labels, features=(name,))
        except ZeroVarianceError:
            # No Gaussian fit this month. A constant prior forecast has AP = prevalence.
            ap = baseline
        else:
            probabilities = [outlier_probability(row, model) for row in next_rows]
            ap = average_precision(next_labels, probabilities)
        record.weighted_ap += positives * ap
        record.weighted_baseline += positives * baseline
        record.outliers += positives
        record.months += 1
        record.wins += int(ap > baseline)


def screen_features(rows, labels, required, optional, role_names, history=None):
    """Grow a single path up to three features, using only rows supplied for fitting."""
    roles = required + optional
    rows_by_class = tuple([row for row, y in zip(rows, labels) if y == c] for c in (0, 1))
    evidence = {}
    trace = []
    for role, group in enumerate(roles):
        for name in group:
            record = history[name] if history is not None else None
            ap, baseline, status = record.result() if record else (None, None, "unfiltered")
            item = feature_evidence(rows_by_class, name)
            if status in ("passed", "warmup", "unfiltered"):
                if item.separation is None:
                    status = "zero_class_variance"
                else:
                    evidence[name] = item
            trace.append(dict(step=0, role=role_names[role], feature=name,
                              ap_months=record.months if record else 0, win_months=record.wins if record else 0,
                              past_ap=ap, baseline_ap=baseline,
                              density_overlap=item.density_overlap, separation=item.separation,
                              max_abs_r=None, score=None, decision=status))
    selected = []
    used_roles = set()
    for step in range(3):
        eligible = [step] if step < len(required) else [
            i for i in range(len(required), len(roles)) if i not in used_roles
        ]
        best = None
        for role in eligible:
            for name in roles[role]:
                if name not in evidence:
                    continue
                item = evidence[name]
                entry = dict(step=step + 1, role=role_names[role], feature=name,
                             density_overlap=item.density_overlap, separation=item.separation,
                             max_abs_r=None, score=None,
                             ap_months=None, win_months=None, past_ap=None, baseline_ap=None, decision="lower_rank")
                trace.append(entry)
                max_r = max((
                    abs(correlation(x, y)) for chosen in selected
                    for x, y in zip(item.values_by_class, evidence[chosen].values_by_class)
                ), default=0.0)
                # NB assumes conditional independence. Penalize linear overlap within either class.
                score = item.separation * max(0.0, 1 - max_r**2)
                entry.update(max_abs_r=max_r, score=score, decision="lower_rank")
                # A stable tie follows the declared order of roles and features.
                if best is None or score > best[0]:
                    best = (score, role, entry)
        if best is None:
            break
        score, role, entry = best
        if step >= len(required) and score <= 0:
            entry["decision"] = "no_additional_signal"
            break
        entry["decision"] = "selected_at_step"
        selected.append(entry["feature"])
        used_roles.add(role)
    return tuple(selected), trace
