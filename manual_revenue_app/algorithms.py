"""Ручные алгоритмы прогнозирования. sklearn/gplearn не используются."""
from __future__ import annotations
import json
import math
import pickle
import random
from dataclasses import dataclass
from pathlib import Path
import numpy as np


def signed_log(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def inverse_signed_log(x):
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -30.0, 30.0)
    return np.sign(x) * np.expm1(np.abs(x))


def metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    err = y - p
    denom = float(np.sum((y - y.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else 0.0,
    }


class ManualPreprocessor:
    """Медианная импутация + стандартизация; параметры только по train."""
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        X = np.where(np.isfinite(X), X, np.nan)
        self.medians_ = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)
        X = np.where(np.isnan(X), self.medians_, X)
        X = signed_log(X)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_ = np.where(self.std_ < 1e-12, 1.0, self.std_)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        X = np.where(np.isfinite(X), X, np.nan)
        X = np.where(np.isnan(X), self.medians_, X)
        X = signed_log(X)
        return (X - self.mean_) / self.std_

    def state(self):
        return {"medians": self.medians_, "mean": self.mean_, "std": self.std_}

    @classmethod
    def from_state(cls, state):
        obj = cls()
        obj.medians_ = np.asarray(state["medians"])
        obj.mean_ = np.asarray(state["mean"])
        obj.std_ = np.asarray(state["std"])
        return obj


class ManualRidge:
    """Ridge-регрессия, обучаемая batch gradient descent."""
    def __init__(self, alpha=1.0, learning_rate=0.03, epochs=1200, tolerance=1e-8):
        self.alpha = float(alpha)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.tolerance = float(tolerance)
        self.loss_history = []

    def fit(self, X, y, callback=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.x_mean_ = X.mean(axis=0)
        self.x_std_ = X.std(axis=0)
        self.x_std_ = np.where(self.x_std_ < 1e-12, 1.0, self.x_std_)
        Z = (X - self.x_mean_) / self.x_std_
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0
        t = (y - self.y_mean_) / self.y_std_
        Zb = np.column_stack([np.ones(len(Z)), Z])
        self.weights_ = np.zeros(Zb.shape[1], dtype=float)
        n = len(t)
        prev = float("inf")
        for epoch in range(self.epochs):
            pred = Zb @ self.weights_
            error = pred - t
            grad = (2.0 / n) * (Zb.T @ error)
            grad[1:] += 2.0 * self.alpha * self.weights_[1:]
            self.weights_ -= self.learning_rate * grad
            if epoch % 10 == 0 or epoch == self.epochs - 1:
                loss = float(np.mean((Zb @ self.weights_ - t) ** 2)
                             + self.alpha * np.sum(self.weights_[1:] ** 2))
                self.loss_history.append(loss)
                if callback:
                    callback(epoch + 1, self.epochs, loss)
                if abs(prev - loss) < self.tolerance:
                    break
                prev = loss
        return self

    def predict_transformed(self, X):
        Z = (np.asarray(X, dtype=float) - self.x_mean_) / self.x_std_
        Zb = np.column_stack([np.ones(len(Z)), Z])
        return (Zb @ self.weights_) * self.y_std_ + self.y_mean_

    def predict(self, X):
        return inverse_signed_log(self.predict_transformed(X))

    def state(self):
        return {k: getattr(self, k) for k in
                ("alpha", "learning_rate", "epochs", "x_mean_", "x_std_", "y_mean_", "y_std_", "weights_", "loss_history")}


# -------------------------- Genetic Programming --------------------------
@dataclass
class Node:
    op: str
    value: object = None
    left: object = None
    right: object = None

    def clone(self):
        return Node(self.op, self.value,
                    self.left.clone() if self.left else None,
                    self.right.clone() if self.right else None)

    def depth(self):
        if self.op in ("var", "const"):
            return 1
        return 1 + max(self.left.depth(), self.right.depth() if self.right else 0)

    def size(self):
        return 1 + (self.left.size() if self.left else 0) + (self.right.size() if self.right else 0)

    def evaluate(self, X):
        if self.op == "var":
            return X[:, int(self.value)]
        if self.op == "const":
            return np.full(len(X), float(self.value))
        a = self.left.evaluate(X)
        if self.op == "neg": return -a
        if self.op == "abs": return np.abs(a)
        if self.op == "sqrt": return np.sqrt(np.abs(a))
        if self.op == "log": return np.log1p(np.abs(a))
        b = self.right.evaluate(X)
        if self.op == "add": return a + b
        if self.op == "sub": return a - b
        if self.op == "mul": return np.clip(a * b, -1e6, 1e6)
        if self.op == "div":
            return a / np.where(np.abs(b) < 1e-6, np.where(b < 0, -1e-6, 1e-6), b)
        if self.op == "max": return np.maximum(a, b)
        if self.op == "min": return np.minimum(a, b)
        raise ValueError(self.op)

    def __str__(self):
        if self.op == "var": return f"x{self.value}"
        if self.op == "const": return f"{self.value:.3f}"
        if self.op in ("neg", "abs", "sqrt", "log"): return f"{self.op}({self.left})"
        return f"({self.left} {self.op} {self.right})"


UNARY = ("neg", "abs", "sqrt", "log")
BINARY = ("add", "sub", "mul", "div", "max", "min")


def random_tree(n_features, max_depth, rng, full=False, depth=1):
    if depth >= max_depth or (not full and depth > 1 and rng.random() < 0.28):
        if rng.random() < 0.82:
            return Node("var", rng.randrange(n_features))
        return Node("const", rng.uniform(-2, 2))
    if rng.random() < 0.22:
        return Node(rng.choice(UNARY), left=random_tree(n_features, max_depth, rng, full, depth + 1))
    return Node(rng.choice(BINARY),
                left=random_tree(n_features, max_depth, rng, full, depth + 1),
                right=random_tree(n_features, max_depth, rng, full, depth + 1))


def paths(node, prefix=()):
    out = [prefix]
    if node.left: out += paths(node.left, prefix + (0,))
    if node.right: out += paths(node.right, prefix + (1,))
    return out


def get_node(node, path):
    for p in path:
        node = node.left if p == 0 else node.right
    return node


def replace_node(root, path, replacement):
    if not path: return replacement
    parent = get_node(root, path[:-1])
    if path[-1] == 0: parent.left = replacement
    else: parent.right = replacement
    return root


class ManualGeneticProgramming:
    def __init__(self, population_size=70, generations=18, max_depth=5,
                 tournament_size=5, mutation_rate=0.22, crossover_rate=0.72,
                 parsimony=0.001, seed=42):
        self.population_size = int(population_size)
        self.generations = int(generations)
        self.max_depth = int(max_depth)
        self.tournament_size = int(tournament_size)
        self.mutation_rate = float(mutation_rate)
        self.crossover_rate = float(crossover_rate)
        self.parsimony = float(parsimony)
        self.seed = int(seed)
        self.history = []

    def _predict_tree(self, tree, X):
        with np.errstate(all="ignore"):
            p = tree.evaluate(X)
        return np.nan_to_num(p, nan=0.0, posinf=1e6, neginf=-1e6)

    def _fitness(self, tree, X, y):
        p = self._predict_tree(tree, X)
        mae = float(np.mean(np.abs(p - y)))
        return mae + self.parsimony * tree.size()

    def _tournament(self, pop, scores, rng):
        ids = rng.sample(range(len(pop)), min(self.tournament_size, len(pop)))
        return pop[min(ids, key=lambda i: scores[i])].clone()

    def fit(self, X, y, callback=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        rng = random.Random(self.seed)
        n_features = X.shape[1]
        # Фиксированная подвыборка ускоряет эволюцию; validation/test остаются полными.
        if len(y) > 2500:
            sample_idx = np.random.default_rng(self.seed).choice(len(y), 2500, replace=False)
            X, y = X[sample_idx], y[sample_idx]
        pop = [random_tree(n_features, self.max_depth, rng, bool(i % 2))
               for i in range(self.population_size)]
        self.history = []
        best = None
        best_score = float("inf")
        for gen in range(self.generations):
            scores = [self._fitness(t, X, y) for t in pop]
            order = np.argsort(scores)
            if scores[int(order[0])] < best_score:
                best_score = scores[int(order[0])]
                best = pop[int(order[0])].clone()
            self.history.append({"generation": gen + 1, "best_fitness": float(best_score),
                                 "mean_fitness": float(np.mean(scores))})
            if callback:
                callback(gen + 1, self.generations, best_score)
            new_pop = [best.clone()]  # elitism
            while len(new_pop) < self.population_size:
                child = self._tournament(pop, scores, rng)
                if rng.random() < self.crossover_rate:
                    donor = self._tournament(pop, scores, rng)
                    p1 = rng.choice(paths(child))
                    p2 = rng.choice(paths(donor))
                    child = replace_node(child, p1, get_node(donor, p2).clone())
                if rng.random() < self.mutation_rate:
                    p = rng.choice(paths(child))
                    child = replace_node(child, p, random_tree(n_features, 3, rng))
                if child.depth() > self.max_depth:
                    child = random_tree(n_features, self.max_depth, rng)
                new_pop.append(child)
            pop = new_pop
        self.best_tree_ = best
        return self

    def predict_transformed(self, X):
        return self._predict_tree(self.best_tree_, np.asarray(X, float))

    def predict(self, X):
        return inverse_signed_log(self.predict_transformed(X))

    def used_feature_indices(self):
        """Индексы признаков, реально встречающихся в итоговом дереве GP."""
        used = set()

        def visit(node):
            if node is None:
                return
            if node.op == "var":
                used.add(int(node.value))
            visit(node.left)
            visit(node.right)

        visit(self.best_tree_)
        return sorted(used)

    def formula(self, feature_names):
        def fmt(node):
            if node.op == "var": return feature_names[int(node.value)]
            if node.op == "const": return f"{float(node.value):.4f}"
            if node.op in ("neg", "abs", "sqrt", "log"): return f"{node.op}({fmt(node.left)})"
            return f"({fmt(node.left)} {node.op} {fmt(node.right)})"
        return fmt(self.best_tree_)

    def state(self):
        return {"best_tree": self.best_tree_, "history": self.history,
                "params": {"population_size": self.population_size, "generations": self.generations,
                           "max_depth": self.max_depth, "seed": self.seed}}


def save_model(path, kind, preprocessor, model, features, metadata=None):
    """Сохраняет модель, препроцессор, признаки и результаты последнего обучения."""
    with open(path, "wb") as f:
        pickle.dump({"kind": kind, "preprocessor": preprocessor.state(),
                     "model": model.state(), "features": list(features),
                     "metadata": metadata or {}}, f)


def load_model_metadata(path):
    """Возвращает сохранённые метрики и диагностические данные, если они есть."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return payload.get("metadata", {})


def load_model(path):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    pre = ManualPreprocessor.from_state(payload["preprocessor"])
    kind = payload["kind"]
    if kind in ("ridge", "adddel"):
        s = payload["model"]
        model = ManualRidge(s["alpha"], s["learning_rate"], s["epochs"])
        for k, v in s.items(): setattr(model, k, v)
    elif kind == "elasticnet":
        s = payload["model"]
        model = ManualElasticNet(s["alpha"], s["l1_ratio"], s["max_iter"])
        for k, v in s.items(): setattr(model, k, v)
    else:
        s = payload["model"]
        p = s["params"]
        model = ManualGeneticProgramming(**p)
        model.best_tree_ = s["best_tree"]
        model.history = s["history"]
    return kind, pre, model, payload["features"]


class ManualElasticNet:
    """Elastic Net на координатном спуске (без sklearn)."""
    def __init__(self, alpha=0.03, l1_ratio=0.5, max_iter=1500, tolerance=1e-7):
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.max_iter = int(max_iter)
        self.tolerance = float(tolerance)
        self.loss_history = []

    @staticmethod
    def _soft_threshold(value, threshold):
        if value > threshold: return value - threshold
        if value < -threshold: return value + threshold
        return 0.0

    def fit(self, X, y, callback=None):
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
        self.x_mean_ = X.mean(axis=0)
        self.x_std_ = X.std(axis=0); self.x_std_[self.x_std_ < 1e-12] = 1.0
        Z = (X - self.x_mean_) / self.x_std_
        self.y_mean_ = float(y.mean()); self.y_std_ = float(y.std()) or 1.0
        target = (y - self.y_mean_) / self.y_std_
        n, p = Z.shape
        w = np.zeros(p, dtype=float)
        residual = target.copy()
        l1 = self.alpha * self.l1_ratio
        l2 = self.alpha * (1.0 - self.l1_ratio)
        norms = np.sum(Z * Z, axis=0) / n
        for iteration in range(self.max_iter):
            max_change = 0.0
            for j in range(p):
                if norms[j] < 1e-15: continue
                residual += Z[:, j] * w[j]
                rho = float(np.dot(Z[:, j], residual) / n)
                new_w = self._soft_threshold(rho, l1) / (norms[j] + l2)
                residual -= Z[:, j] * new_w
                max_change = max(max_change, abs(new_w - w[j]))
                w[j] = new_w
            if iteration % 10 == 0 or iteration == self.max_iter - 1:
                mse = float(np.mean(residual ** 2))
                penalty = l1 * np.sum(np.abs(w)) + l2 * np.sum(w ** 2)
                loss = mse + penalty
                self.loss_history.append(loss)
                if callback: callback(iteration + 1, self.max_iter, loss)
            if max_change < self.tolerance: break
        self.weights_ = w
        return self

    def predict_transformed(self, X):
        Z = (np.asarray(X, dtype=float) - self.x_mean_) / self.x_std_
        return (Z @ self.weights_) * self.y_std_ + self.y_mean_

    def predict(self, X): return inverse_signed_log(self.predict_transformed(X))

    def state(self):
        return {k: getattr(self, k) for k in ("alpha", "l1_ratio", "max_iter", "x_mean_", "x_std_", "y_mean_", "y_std_", "weights_", "loss_history")}


class ManualAddDelSelector:
    """Жадный Add-Del отбор признаков по validation MAE с ручным Ridge."""
    def __init__(self, max_features=8, max_steps=30, alpha=0.5, tolerance=1e-5):
        self.max_features = int(max_features)
        self.max_steps = int(max_steps)
        self.alpha = float(alpha)
        self.tolerance = float(tolerance)
        self.history = []

    def fit(self, X_train, y_train, X_val, y_val, feature_names, callback=None):
        X_train = np.asarray(X_train, float); X_val = np.asarray(X_val, float)
        y_train = np.asarray(y_train, float); y_val = np.asarray(y_val, float)
        selected = []
        remaining = list(range(X_train.shape[1]))
        best_score = float("inf")
        step = 0
        # Forward: добавляем наиболее полезный признак.
        while remaining and len(selected) < min(self.max_features, X_train.shape[1]) and step < self.max_steps:
            candidates = []
            for idx in remaining:
                cols = selected + [idx]
                model = ManualRidge(alpha=self.alpha, learning_rate=0.025, epochs=180)
                model.fit(X_train[:, cols], y_train)
                score = float(np.mean(np.abs(model.predict_transformed(X_val[:, cols]) - y_val)))
                candidates.append((score, idx))
            score, chosen = min(candidates)
            if selected and score >= best_score - self.tolerance:
                break
            selected.append(chosen); remaining.remove(chosen); best_score = score; step += 1
            self.history.append({"step": step, "action": "add", "feature": feature_names[chosen], "mae": score, "features": len(selected)})
            if callback: callback(step, self.max_steps, f"Add-Del: добавлен {feature_names[chosen]}, MAE={score:.6f}")
            # Backward: удаляем признак, если качество улучшается.
            improved = True
            while improved and len(selected) > 1 and step < self.max_steps:
                improved = False; removals = []
                for idx in selected:
                    cols = [j for j in selected if j != idx]
                    model = ManualRidge(alpha=self.alpha, learning_rate=0.025, epochs=180)
                    model.fit(X_train[:, cols], y_train)
                    val_score = float(np.mean(np.abs(model.predict_transformed(X_val[:, cols]) - y_val)))
                    removals.append((val_score, idx))
                rem_score, rem_idx = min(removals)
                if rem_score < best_score - self.tolerance:
                    selected.remove(rem_idx); remaining.append(rem_idx); best_score = rem_score
                    step += 1; improved = True
                    self.history.append({"step": step, "action": "delete", "feature": feature_names[rem_idx], "mae": rem_score, "features": len(selected)})
                    if callback: callback(step, self.max_steps, f"Add-Del: удалён {feature_names[rem_idx]}, MAE={rem_score:.6f}")
        self.selected_indices_ = sorted(selected)
        self.selected_features_ = [feature_names[i] for i in self.selected_indices_]
        if not self.selected_indices_:
            raise RuntimeError("Add-Del не смог выбрать ни одного признака")
        return self
