import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import ShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder, RobustScaler


class FrozenDummyEncoder(TransformerMixin, BaseEstimator):
    """Keep the training dummy vocabulary and dropped baseline for scored rows."""

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.cat_cols_ = X.select_dtypes(include=["object"]).columns.tolist()
        self.category_dtypes_ = {
            col: pd.Categorical(X[col]).dtype for col in self.cat_cols_
        }
        # Preserve the source's training names, order, dtypes, and drop-first rule.
        encoded = pd.get_dummies(X, columns=self.cat_cols_, drop_first=True)
        self.encoded_columns_ = encoded.columns
        return encoded

    def transform(self, X):
        # The source re-fit dummies on the scored batch, letting its categories
        # choose a different baseline. Freeze that mapping to fix the leak.
        categorical = X.astype(self.category_dtypes_)
        return pd.get_dummies(
            categorical, columns=self.cat_cols_, drop_first=True
        ).reindex(columns=self.encoded_columns_, fill_value=0)


class GetXY(TransformerMixin, BaseEstimator):
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state

    def fit(self, X, y):
        return self

    def fit_transform(self, X, y):
        parts = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        return dict(zip(("X", "X_val", "y", "y_val"), parts))

    def transform(self, X):
        return {"X": X, "X_val": None, "y": None, "y_val": None}


class CloneableCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return CloneableCatBoostRegressor(**self.get_params(deep=False))


def build_stacking_ensemble():
    return StackingRegressor(
        estimators=[
            (
                "lgb",
                lgb.LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.02,
                    max_depth=3,
                    colsample_bytree=0.6,
                    reg_alpha=1.0,
                    random_state=42,
                    verbose=-1,
                ),
            ),
            (
                "xgb",
                xgb.XGBRegressor(
                    n_estimators=300,
                    learning_rate=0.02,
                    max_depth=3,
                    colsample_bytree=0.6,
                    reg_alpha=1.0,
                    random_state=42,
                    verbosity=0,
                ),
            ),
            (
                "cb",
                CloneableCatBoostRegressor(
                    iterations=500,
                    learning_rate=0.02,
                    depth=4,
                    l2_leaf_reg=5.0,
                    random_seed=42,
                    verbose=False,
                ),
            ),
            (
                "krr",
                make_pipeline(
                    RobustScaler(),
                    KernelRidge(
                        alpha=0.6, kernel="polynomial", degree=2, coef0=2.5
                    ),
                ),
            ),
            (
                "enet",
                make_pipeline(
                    RobustScaler(),
                    ElasticNetCV(
                        l1_ratio=[0.1, 0.5, 0.7, 0.9], cv=5, random_state=42
                    ),
                ),
            ),
        ],
        final_estimator=RidgeCV(alphas=[0.1, 1.0, 10.0]),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


def blend_predictions(base, reference, mode):
    if mode == "fit":
        return None
    return 0.55 * base + 0.45 * reference


# The following builders expand the source sklearn stack at graph construction.
# Each adapter below fits ONE library estimator; no adapter contains preprocessing
# plus a model or more than one learned preprocessing operation.
import copy as _copy
import os as _os
from contextlib import contextmanager as _contextmanager, ExitStack as _ExitStack
import numpy as _np
import pandas as _pd
from joblib import parallel_config as _parallel_config
from joblib.parallel import get_active_backend as _get_active_backend
from threadpoolctl import threadpool_info as _threadpool_info, threadpool_limits as _threadpool_limits
from sklearn.base import BaseEstimator as _BaseEstimator, TransformerMixin as _TransformerMixin, clone as _clone
from sklearn.compose import ColumnTransformer as _ColumnTransformer
from sklearn.pipeline import Pipeline as _Pipeline, FeatureUnion as _FeatureUnion
from sklearn.model_selection import KFold as _KFold
from sklearn.utils import _safe_indexing as _safe_indexing
from sklearn.utils._indexing import _get_column_indices as _get_column_indices


@_contextmanager
def _stack_worker_context(source_jobs, oof=False):
    """Restore the source joblib worker's execution policy, without changing
    any estimator parameters. Meta fitting and full-member prediction remain
    in the parent context, exactly as in native StackingRegressor.
    """
    backend, _ = _get_active_backend()
    workers = backend.effective_n_jobs(source_jobs)
    if workers <= 1:
        yield
        return
    nested, nested_jobs = backend.get_nested_backend()
    if oof:
        nested, nested_jobs = nested.get_nested_backend()
    limits = {}
    if getattr(backend, 'supports_inner_max_num_threads', False):
        # This is joblib's own policy: inherited explicit environment values,
        # otherwise cpu_count // worker_count, including configured overrides.
        env = backend._prepare_worker_env(workers)
        keys = {'openblas': 'OPENBLAS_NUM_THREADS', 'mkl': 'MKL_NUM_THREADS',
                'blis': 'BLIS_NUM_THREADS', 'openmp': 'OMP_NUM_THREADS',
                'accelerate': 'VECLIB_MAXIMUM_THREADS'}
        for pool in _threadpool_info():
            key = keys.get(pool['internal_api'])
            if key and env.get(key) is not None:
                limits[pool['prefix']] = int(env[key])
    with _ExitStack() as context:
        context.enter_context(_parallel_config(backend=nested, n_jobs=nested_jobs))
        if limits:
            context.enter_context(_threadpool_limits(limits=limits))
        yield


class _StackFold(_TransformerMixin, _BaseEstimator):
    """One fixed source inner KFold; the outer CV remains on mark_as_X."""
    def __init__(self, fold, n_splits=5):
        self.fold = fold
        self.n_splits = n_splits

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        tr, va = list(_KFold(self.n_splits).split(X, y))[self.fold]
        return {'train': _safe_indexing(X, tr), 'valid': _safe_indexing(X, va),
                'y': _safe_indexing(y, tr), 'positions': va}

    def transform(self, X):
        # These branches feed fit-only OOF kwargs. No scored labels are read.
        return {'train': X, 'valid': X, 'y': None,
                'positions': _np.arange(len(X))}


class _StackColumns(_TransformerMixin, _BaseEstimator):
    """Freeze one ColumnTransformer selection, including its remainder rule."""
    def __init__(self, columns=None, exclude=()):
        self.columns = columns
        self.exclude = exclude

    def fit(self, X, y=None):
        if self.columns is None:
            used = set()
            for spec in self.exclude:
                used.update(_get_column_indices(X, spec(X) if callable(spec) else spec))
            indices = [i for i in range(X.shape[1]) if i not in used]
        else:
            spec = self.columns(X) if callable(self.columns) else self.columns
            indices = _get_column_indices(X, spec)
        self.selection_ = X.columns[indices].tolist() if hasattr(X, 'columns') else indices
        return self

    def transform(self, X):
        return _safe_indexing(X, self.selection_, axis=1)


class _StackPairTransform(_TransformerMixin, _BaseEstimator):
    """Expose one inner-fold transform's fit_transform and held-out transform."""
    def __init__(self, estimator, skip_empty=False, source_jobs=-1):
        self.estimator = estimator
        self.skip_empty = skip_empty
        self.source_jobs = source_jobs

    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None, *, validation=None):
        self.empty_ = self.skip_empty and X.shape[1] == 0
        if self.empty_:
            return {'train': _np.empty((len(X), 0)),
                    'valid': _np.empty((len(validation), 0))}
        self.estimator_ = _clone(self.estimator)
        with _stack_worker_context(self.source_jobs, oof=True):
            train = self.estimator_.fit_transform(X, y)
            valid = self.estimator_.transform(validation)
        return {'train': train, 'valid': valid}

    def transform(self, X):
        if self.empty_:
            values = _np.empty((len(X), 0))
        else:
            values = self.estimator_.transform(X)
        return {'train': values, 'valid': values}


class _StackOptionalTransform(_TransformerMixin, _BaseEstimator):
    """ColumnTransformer skips fitting a transformer selected on zero columns."""
    def __init__(self, estimator, skip_empty=False, source_jobs=-1):
        self.estimator = estimator
        self.skip_empty = skip_empty
        self.source_jobs = source_jobs

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.empty_ = self.skip_empty and X.shape[1] == 0
        if self.empty_:
            return _np.empty((len(X), 0))
        self.estimator_ = _clone(self.estimator)
        with _stack_worker_context(self.source_jobs):
            return self.estimator_.fit_transform(X, y)

    def transform(self, X):
        return _np.empty((len(X), 0)) if self.empty_ else self.estimator_.transform(X)


class _StackModel(_TransformerMixin, _BaseEstimator):
    """One source regressor fit; inner models emit OOF predictions in fit mode."""
    def __init__(self, estimator, oof=False, source_jobs=-1):
        self.estimator = estimator
        self.oof = oof
        self.source_jobs = source_jobs

    def fit(self, X, y=None):
        with _stack_worker_context(self.source_jobs):
            self.estimator_ = _clone(self.estimator).fit(X, _np.asarray(y))
        return self

    def fit_transform(self, X, y=None, *, train=None, train_y=None):
        if self.oof:
            with _stack_worker_context(self.source_jobs, oof=True):
                self.estimator_ = _clone(self.estimator).fit(train, _np.asarray(train_y))
                return _np.asarray(self.estimator_.predict(X)).reshape(-1, 1)
        self.fit(X, y)
        # Native StackingRegressor fits its full-data members but never predicts
        # their training rows. These placeholders are discarded by _StackOOF.
        return _np.zeros((len(X), 1))

    def transform(self, X):
        return _np.asarray(self.estimator_.predict(X)).reshape(-1, 1)


class _StackOOF(_TransformerMixin, _BaseEstimator):
    """Use OOF design for fitting the meta model and full-member design at score."""
    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None, *, oof=None):
        return oof

    def transform(self, X):
        return X


def _stack_adapter(base, estimator, **kwargs):
    # Distinct readable node names also identify the single wrapped library op.
    name = '_Stack' + base.__name__.removeprefix('_Stack') + type(estimator).__name__
    cls = globals().get(name)
    if cls is None:
        cls = type(name, (base,), {'__module__': __name__})
        globals()[name] = cls
    return cls(estimator, **kwargs)


def _stack_hstack(blocks, skip_empty=False):
    if not blocks:
        raise ValueError('The source stack has no active feature blocks')
    if not skip_empty:
        return skrub.deferred(tuple)(blocks).skb.apply_func(_np.hstack)
    result = blocks[0]
    for block in blocks[1:]:
        joined = skrub.deferred(tuple)([result, block]).skb.apply_func(_np.hstack)
        if skip_empty:
            result = (result.shape[1] == 0).skb.if_else(
                block, (block.shape[1] == 0).skb.if_else(result, joined))
        else:
            result = joined
    return result.skb.apply_func(_np.asarray)


def _stack_transform(X, y, estimator, validation=None, skip_empty=False, source_jobs=-1):
    paired = validation is not None
    if estimator is None or (isinstance(estimator, str) and estimator == 'passthrough'):
        return (X, validation) if paired else X
    if isinstance(estimator, _Pipeline):
        for _, step in estimator.steps:
            if paired:
                X, validation = _stack_transform(X, y, step, validation, skip_empty, source_jobs)
            else:
                X = _stack_transform(X, y, step, skip_empty=skip_empty, source_jobs=source_jobs)
        return (X, validation) if paired else X
    if isinstance(estimator, (_FeatureUnion, _ColumnTransformer)):
        train_blocks, valid_blocks = [], []
        columnwise = isinstance(estimator, _ColumnTransformer)
        specs = []
        branches = estimator.transformers if columnwise else estimator.transformer_list
        for branch in branches:
            name, step = branch[:2]
            if columnwise:
                specs.append(branch[2])
            if isinstance(step, str) and step == 'drop':
                continue
            a, b = X, validation
            if columnwise:
                selector = _StackColumns(branch[2])
                if paired:
                    a, b = _stack_transform(a, y, selector, b, source_jobs=source_jobs)
                else:
                    a = a.skb.apply(selector, y=y, no_wrap=True)
            if paired:
                a, b = _stack_transform(a, y, step, b, skip_empty or columnwise, source_jobs)
            else:
                a = _stack_transform(a, y, step, skip_empty=skip_empty or columnwise, source_jobs=source_jobs)
            weight = (estimator.transformer_weights or {}).get(name)
            if weight is not None:
                a = a * weight
                if paired:
                    b = b * weight
            train_blocks.append(a)
            if paired:
                valid_blocks.append(b)
        if columnwise and estimator.remainder != 'drop':
            selector = _StackColumns(exclude=tuple(specs))
            if paired:
                a, b = _stack_transform(X, y, selector, validation, source_jobs=source_jobs)
                a, b = _stack_transform(a, y, estimator.remainder, b, True, source_jobs)
                valid_blocks.append(b)
            else:
                a = X.skb.apply(selector, y=y, no_wrap=True)
                a = _stack_transform(a, y, estimator.remainder, skip_empty=True, source_jobs=source_jobs)
            train_blocks.append(a)
        a = _stack_hstack(train_blocks, skip_empty=columnwise)
        return (a, _stack_hstack(valid_blocks, skip_empty=columnwise)) if paired else a
    if paired:
        pair = X.skb.apply(
            _stack_adapter(_StackPairTransform, estimator, skip_empty=skip_empty, source_jobs=source_jobs),
            y=y, fit_transform_kwargs={'validation': validation}, no_wrap=True)
        return pair['train'], pair['valid']
    applied = _stack_adapter(_StackOptionalTransform, estimator, skip_empty=skip_empty, source_jobs=source_jobs)
    return X.skb.apply(applied, y=y, no_wrap=True)


def _stack_member(X, y, estimator, validation=None, source_jobs=-1):
    if isinstance(estimator, _Pipeline):
        for _, step in estimator.steps[:-1]:
            if validation is None:
                X = _stack_transform(X, y, step, source_jobs=source_jobs)
            else:
                X, validation = _stack_transform(X, y, step, validation, source_jobs=source_jobs)
        estimator = estimator.steps[-1][1]
    if validation is None:
        return X.skb.apply(_stack_adapter(_StackModel, estimator, source_jobs=source_jobs), y=y, no_wrap=True)
    return validation.skb.apply(
        _stack_adapter(_StackModel, estimator, oof=True, source_jobs=source_jobs), no_wrap=True,
        fit_transform_kwargs={'train': X, 'train_y': y})


def visible_stack(X, y, blueprint):
    """Expand exactly the source stack's members, fixed inner OOF CV, and meta."""
    if not isinstance(blueprint.cv, int):
        raise TypeError('This corpus builder expects the source integer inner CV')
    members = [(name, step) for name, step in blueprint.estimators if step != 'drop']
    full = [_stack_member(X, y, step, source_jobs=blueprint.n_jobs) for _, step in members]
    folds = [X.skb.apply(_StackFold(i, blueprint.cv), y=y, no_wrap=True)
             for i in range(blueprint.cv)]
    oof_members = []
    positions = skrub.deferred(tuple)([f['positions'] for f in folds]).skb.apply_func(_np.concatenate)
    order = positions.argsort()
    for _, step in members:
        preds = [_stack_member(f['train'], f['y'], step, f['valid'], blueprint.n_jobs) for f in folds]
        oof = skrub.deferred(tuple)(preds).skb.apply_func(_np.vstack)
        oof_members.append(oof.skb.apply_func(_np.take, order, axis=0))
    full_design, oof_design = _stack_hstack(full), _stack_hstack(oof_members)
    meta = full_design.skb.apply(_StackOOF(), no_wrap=True,
                                  fit_transform_kwargs={'oof': oof_design})
    # Native _concatenate_predictions appends X to the selected prediction
    # matrix in BOTH fit and predict, after selecting the corresponding path.
    if blueprint.passthrough:
        meta = _stack_hstack([meta, X])
    return meta.skb.apply(_clone(blueprint.final_estimator), y=y, no_wrap=True)


with skrub.config_context(eager_data_ops=False):
    # 1. Load data lazily.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Record both feature branches and blend their predictions.
    # pandas 3 can infer string extension dtypes for CSV columns that older
    # pandas read as object. Select both before casting or encoding either branch.
    X_categorical = X.select_dtypes(include=["object", "string"])
    categorical_columns = X_categorical.columns

    # Preserve the source's astype(str), including pandas 3 missing values.
    ordinal = X_categorical.astype(str).skb.apply(
        OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        ).set_output(transform="pandas"),
        no_wrap=True,
    )
    X_non_categorical = X.drop(columns=categorical_columns)
    X_with_ordinal = X_non_categorical.skb.concat([ordinal], axis=1).reindex(
        columns=X.columns
    )
    X_base = (categorical_columns.size > 0).skb.if_else(
        X_with_ordinal, X
    ).astype(np.float32)
    pred_base = visible_stack(X_base, y, build_stacking_ensemble())

    # The source re-fit dummies on the scored rows. Fit and freeze the
    # training vocabulary and dropped baseline instead, fixing that encoder leak.
    X_encoded = X.skb.apply(FrozenDummyEncoder(), no_wrap=True)

    # Fit the three original FeatureUnion branches on the uncast dummy frame.
    # Assemble the float32 blocks in the original raw, PCA, ICA, SVD order.
    pca = X_encoded.skb.apply(
        PCA(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    ).add_prefix("pca__")
    ica = X_encoded.skb.apply(
        FastICA(
            n_components=10, random_state=42, max_iter=1000, tol=1e-3
        ).set_output(transform="pandas"),
        no_wrap=True,
    ).add_prefix("ica__")
    tsvd = X_encoded.skb.apply(
        TruncatedSVD(n_components=10, random_state=42).set_output(transform="pandas"),
        no_wrap=True,
    ).add_prefix("tsvd__")
    X_decomp = X_encoded.astype(np.float32).add_prefix("raw__").skb.concat(
        [pca.astype(np.float32), ica.astype(np.float32), tsvd.astype(np.float32)],
        axis=1,
    )

    # The original early-stopped on the scored hold-out. Reserve 20% of the
    # outer training rows for early stopping instead. The feature transforms
    # are fitted on the outer training rows, not on the scored hold-out.
    parts = X_decomp.skb.apply(GetXY(), y=y, no_wrap=True)
    pred_ref = parts["X"].skb.apply(
        xgb.XGBRegressor(
            n_estimators=1000,
            learning_rate=0.005,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=1.0,
            random_state=42,
            early_stopping_rounds=50,
            eval_metric="rmse",
        ),
        y=parts.get("y", y),
        fit_kwargs={
            "eval_set": [(parts["X_val"], parts["y_val"])],
            "verbose": False,
        },
    )
    pred = pred_base.skb.apply_func(blend_predictions, pred_ref, skrub.eval_mode())

    # 4. Score the single blended model with R² on the original hold-out rows.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
