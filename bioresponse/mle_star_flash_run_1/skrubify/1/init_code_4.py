from copy import deepcopy

import numpy as np
import pandas as pd
import skrub
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class TabularNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.act1 = nn.SiLU()
        self.drop1 = nn.Dropout(0.3)

        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.act2 = nn.SiLU()
        self.drop2 = nn.Dropout(0.3)

        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.act3 = nn.SiLU()
        self.drop3 = nn.Dropout(0.2)

        self.out = nn.Linear(128, 1)

    def forward(self, x):
        x = self.drop1(self.act1(self.bn1(self.fc1(x))))
        x = self.drop2(self.act2(self.bn2(self.fc2(x))))
        x = self.drop3(self.act3(self.bn3(self.fc3(x))))
        return self.out(x)


class TabularNNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, batch_size=128, max_epochs=80, random_state=42):
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.random_state = random_state

    def fit(self, X, y, *, held_out_folds):
        # Each outer training partition is missing exactly one fold ID.
        fold = int(held_out_folds[0]) if len(held_out_folds) == 1 else 0
        seed = self.random_state + fold
        np.random.seed(seed)
        torch.manual_seed(seed)
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.manual_seed_all(seed)
        self.device_ = torch.device("cuda" if use_cuda else "cpu")

        labels = np.asarray(y).reshape(-1)
        self.classes_ = np.unique(labels)
        self.n_features_in_ = X.shape[1]

        # The original selected its checkpoint on the scored rows. This inner
        # split reserves 20% of the outer training rows for checkpoint selection
        # instead. Training still runs for all 80 epochs.
        n_val = int(np.ceil(0.2 * len(labels)))
        if (len(labels) - n_val) % self.batch_size == 1:
            # BatchNorm cannot train on a singleton batch.
            n_val += 1
        X_train, X_val, y_train, y_val = train_test_split(
            X, labels, test_size=n_val, random_state=seed, stratify=labels
        )

        # Cast labels only at the PyTorch loss boundary; CV scores the raw target.
        train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
        )
        val_dataset = TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32).unsqueeze(1),
        )
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False
        )

        self.model_ = TabularNN(input_dim=self.n_features_in_).to(self.device_)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.AdamW(self.model_.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.max_epochs, eta_min=1e-5
        )

        best_val_loss = float("inf")
        best_state = None
        for _ in range(self.max_epochs):
            self.model_.train()
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device_), batch_y.to(self.device_)
                optimizer.zero_grad()
                loss = criterion(self.model_(batch_x), batch_y)
                loss.backward()
                optimizer.step()

            scheduler.step()

            self.model_.eval()
            val_losses = []
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device_)
                    batch_y = batch_y.to(self.device_)
                    val_losses.append(criterion(self.model_(batch_x), batch_y).item())

            # Match the original's unweighted mean of validation batch losses.
            epoch_val_loss = np.mean(val_losses)
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_state = deepcopy(self.model_.state_dict())

        if best_state is None:
            raise ValueError("No checkpoint improved on the initial validation loss.")
        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_proba(self, X):
        inputs = torch.tensor(X, dtype=torch.float32)
        probabilities = []
        with torch.no_grad():
            for batch in inputs.split(self.batch_size):
                logits = self.model_(batch.to(self.device_))
                probabilities.append(torch.sigmoid(logits).cpu().numpy().ravel())

        # The original stored predictions in a float64 OOF array before clipping.
        positive = np.concatenate(probabilities).astype(np.float64)
        positive = np.clip(positive, 1e-15, 1 - 1e-15)
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


with skrub.config_context(eager_data_ops=False):
    # 1. Load Data — record only the training read. Test predictions and
    # submission generation do not contribute to the validation score.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and keep the original five folds.
    # Use separate target-selection nodes for the split metadata and the mark:
    # marking a node and retaining its unmarked version duplicates its node ID.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    raw_features = data.drop(columns=["Activity"])
    labels_for_fold_ids = data["Activity"]
    fold_ids = raw_features.skb.apply_func(cv._make_test_folds, labels_for_fold_ids)
    y = data["Activity"].skb.mark_as_y()
    X = raw_features.assign(__cv_fold__=fold_ids).skb.mark_as_X(
        cv=cv, split_kwargs={}
    )

    # 3. Preprocess and fit — use fold IDs only to recover the seed (42 + fold).
    # Retain float32 features and fit the scaler on each outer fold's training
    # rows instead of fitting it on the full table before splitting.
    held_out_folds = skrub.as_data_op(np.arange(5)).skb.apply_func(
        np.setdiff1d, X["__cv_fold__"]
    )
    features = (
        X.drop(columns=["__cv_fold__"])
        .astype(np.float32)
        .skb.apply(StandardScaler(), no_wrap=True)
    )
    pred = features.skb.apply(
        TabularNNClassifier(batch_size=128, max_epochs=80, random_state=42),
        y=y,
        fit_kwargs={"held_out_folds": held_out_folds},
    )

    # 4. Score — the splitter on mark_as_X drives CV. Grid search averages
    # fold log losses equally, unlike pooled OOF log loss when fold sizes differ.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="neg_log_loss"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {-search.results_['mean_test_score'].iloc[0]}")
