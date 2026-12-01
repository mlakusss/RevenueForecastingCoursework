from PySide6.QtCore import QThread, Signal
import numpy as np
from .algorithms import (ManualPreprocessor, ManualRidge, ManualElasticNet,
                         ManualGeneticProgramming, ManualAddDelSelector,
                         metrics, save_model, inverse_signed_log)
from .config import FEATURES, MODEL_DIR
from .data_service import arrays


class TrainingWorker(QThread):
    progress = Signal(int, str)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, splits, algorithm, params):
        super().__init__(); self.splits = splits; self.algorithm = algorithm; self.params = params

    def run(self):
        try:
            Xtr, ytr = arrays(self.splits["train"])
            Xv, yv = arrays(self.splits["validation"])
            Xt, yt = arrays(self.splits["test"])
            rng = np.random.default_rng(42)
            cap = int(self.params.get("sample_size", 30000))
            if len(ytr) > cap:
                idx = rng.choice(len(ytr), cap, replace=False); Xtr, ytr = Xtr[idx], ytr[idx]
            ytrp = np.sign(ytr) * np.log1p(np.abs(ytr))
            yvp = np.sign(yv) * np.log1p(np.abs(yv))
            selected_features = list(FEATURES)
            reported_features = list(FEATURES)

            if self.algorithm == "adddel":
                # Отбор признаков выполняем на небольшой фиксированной подвыборке,
                # иначе многократное переобучение кандидатов будет слишком долгим.
                sel_tr_idx = rng.choice(len(ytr), min(5000, len(ytr)), replace=False) if len(ytr) > 5000 else np.arange(len(ytr))
                # Внутреннее разбиение train для отбора: официальная validation
                # остаётся нетронутой для честной оценки после выбора признаков.
                perm = rng.permutation(len(sel_tr_idx)); cut = max(1, int(len(perm) * 0.8))
                inner_train = sel_tr_idx[perm[:cut]]; inner_val = sel_tr_idx[perm[cut:]]
                if len(inner_val) == 0: inner_val = inner_train[-1:]; inner_train = inner_train[:-1]
                pre_select = ManualPreprocessor().fit(Xtr[inner_train])
                X_inner_train = pre_select.transform(Xtr[inner_train])
                X_inner_val = pre_select.transform(Xtr[inner_val])
                selector = ManualAddDelSelector(max_features=self.params.get("max_features", 8),
                    max_steps=self.params.get("max_steps", 20), alpha=self.params.get("alpha", 0.5))
                selector.fit(X_inner_train, ytrp[inner_train], X_inner_val, ytrp[inner_val], FEATURES,
                    lambda i,n,msg: self.progress.emit(min(90, int(i/max(n,1)*90)), msg))
                idx = selector.selected_indices_; selected_features = selector.selected_features_
                reported_features = list(selected_features)
                # После выбора признаков переобучаем препроцессор и регрессор на всём train.
                pre = ManualPreprocessor().fit(Xtr[:, idx])
                Xtrp, Xvp = pre.transform(Xtr[:, idx]), pre.transform(Xv[:, idx])
                Xtp = pre.transform(Xt[:, idx])
                model = ManualRidge(alpha=self.params.get("alpha", 0.5), learning_rate=0.025, epochs=900)
                model.fit(Xtrp, ytrp, lambda i,n,loss: self.progress.emit(min(99, 90+int(i/n*9)), f"Финальная Ridge-модель: эпоха {i}/{n}, loss={loss:.6f}"))
                history = selector.history + [{"phase":"final_ridge", "loss":v} for v in model.loss_history]
                formula = "Ridge + Add-Del: " + ", ".join(selected_features)
                kind_for_file = "adddel"
            else:
                pre = ManualPreprocessor().fit(Xtr)
                Xtrp, Xvp, Xtp = pre.transform(Xtr), pre.transform(Xv), pre.transform(Xt)
                if self.algorithm == "ridge":
                    model = ManualRidge(alpha=self.params.get("alpha",0.5), learning_rate=0.03, epochs=self.params.get("epochs",1200))
                    cb = lambda i,n,loss: self.progress.emit(int(i/n*100),f"Ridge: эпоха {i}/{n}, loss={loss:.6f}")
                elif self.algorithm == "elasticnet":
                    model = ManualElasticNet(alpha=self.params.get("en_alpha",0.03), l1_ratio=self.params.get("l1_ratio",0.5), max_iter=self.params.get("epochs",1500))
                    cb = lambda i,n,loss: self.progress.emit(int(i/n*100),f"Elastic Net: итерация {i}/{n}, loss={loss:.6f}")
                else:
                    model = ManualGeneticProgramming(population_size=self.params.get("population_size",60), generations=self.params.get("generations",15), max_depth=self.params.get("max_depth",5), seed=42)
                    cb = lambda i,n,score: self.progress.emit(int(i/n*100),f"GP: поколение {i}/{n}, fitness={score:.6f}")
                model.fit(Xtrp,ytrp,cb)
                history = getattr(model,"history",getattr(model,"loss_history",[]))
                formula = model.formula(FEATURES) if self.algorithm == "gp" else None
                if self.algorithm == "gp":
                    reported_features = [FEATURES[i] for i in model.used_feature_indices()]
                kind_for_file = self.algorithm

            pv=model.predict_transformed(Xvp); pt=model.predict_transformed(Xtp)
            val_pred=inverse_signed_log(pv)
            val_metrics=metrics(yv,val_pred); test_metrics=metrics(yt,inverse_signed_log(pt))
            chart_idx=np.random.default_rng(7).choice(len(yv),min(1200,len(yv)),replace=False)
            filename=MODEL_DIR/f"manual_{kind_for_file}.pkl"
            metadata = {
                "validation": val_metrics,
                "test": test_metrics,
                "formula": formula,
                "history": history,
                "features": reported_features,
                "input_features": selected_features,
                "actual_sample": yv[chart_idx].tolist(),
                "predicted_sample": val_pred[chart_idx].tolist(),
                "train_rows": int(len(ytr)),
            }
            save_model(filename,kind_for_file,pre,model,selected_features,metadata=metadata)
            self.completed.emit({"algorithm":kind_for_file,**metadata,"model_path":str(filename)})
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
