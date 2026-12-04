import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.random_projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
)


class NonzeroVarianceColumns(TransformerMixin, BaseEstimator):
    """Fit the source's first numeric pruning step independently."""

    def fit(self, X, y=None):
        variances = X.var()
        self.kept_columns_ = variances[variances > 0].index
        return self

    def transform(self, X):
        return X[self.kept_columns_]


class UniqueBinaryColumns(TransformerMixin, BaseEstimator):
    """Keep the first duplicate-column representative after variance pruning."""

    def fit(self, X, y=None):
        self.kept_columns_ = X.T.drop_duplicates().T.columns
        return self

    def transform(self, X):
        return X[self.kept_columns_]


class OptionalOrdinalEncoder(TransformerMixin, BaseEstimator):
    """Fit the original ordinal encoder when object columns are present."""

    def fit(self, X, y=None):
        self.encoder_ = None
        if X.shape[1]:
            self.encoder_ = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            ).fit(X)
        return self

    def transform(self, X):
        if self.encoder_ is None:
            return X
        return pd.DataFrame(
            self.encoder_.transform(X), index=X.index, columns=X.columns
        )


class FrequencyEncoder(TransformerMixin, BaseEstimator):
    """Learn normalized frequencies of each ordinal code on training rows."""

    def fit(self, X, y=None):
        self.frequencies_ = (
            X.apply(pd.Series.value_counts, normalize=True)
            if X.shape[1]
            else pd.DataFrame()
        )
        return self

    def transform(self, X):
        if not X.shape[1]:
            return X
        return (
            X.apply(lambda col: col.map(self.frequencies_[col.name]))
            .fillna(0)
            .astype(np.float32)
            .add_suffix("_freq")
        )


class CloneableCatBoostRegressor(CatBoostRegressor):
    # Let the stack clone CatBoost without changing its constructor parameters.
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))


def build_stacking_ensemble():
    encoder_ct = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                make_column_selector(dtype_include=["object", "category"]),
            ),
            ("num", "passthrough", make_column_selector(dtype_include=["number"])),
        ],
        remainder="passthrough",
    )

    decomp_union = FeatureUnion(
        [
            ("identity", Pipeline([("passthrough", "passthrough")])),
            ("pca", PCA(n_components=10, random_state=42)),
            ("tsvd", TruncatedSVD(n_components=10, random_state=42)),
            ("ica", FastICA(n_components=10, random_state=42, max_iter=1000)),
            ("grp", GaussianRandomProjection(n_components=10, random_state=42)),
            ("srp", SparseRandomProjection(n_components=10, random_state=42)),
        ]
    )

    # Keep these steps inside each base pipeline so stacking refits them
    # within its own five-fold out-of-fold prediction procedure.
    linear_preprocessor = Pipeline(
        [
            ("encode", encoder_ct),
            ("decomp", decomp_union),
            ("scale", RobustScaler()),
        ]
    )
    tree_preprocessor = Pipeline([("decomp", decomp_union)])

    estimators = [
        (
            "lgb",
            Pipeline(
                [
                    ("prep", tree_preprocessor),
                    (
                        "model",
                        lgb.LGBMRegressor(
                            n_estimators=300,
                            learning_rate=0.02,
                            max_depth=3,
                            num_leaves=7,
                            colsample_bytree=0.6,
                            subsample=0.8,
                            reg_alpha=1.0,
                            reg_lambda=1.0,
                            random_state=42,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "xgb",
            Pipeline(
                [
                    ("prep", tree_preprocessor),
                    (
                        "model",
                        xgb.XGBRegressor(
                            n_estimators=300,
                            learning_rate=0.02,
                            max_depth=3,
                            colsample_bytree=0.6,
                            subsample=0.8,
                            reg_alpha=1.0,
                            reg_lambda=1.0,
                            random_state=42,
                            verbosity=0,
                        ),
                    ),
                ]
            ),
        ),
        (
            "cb",
            Pipeline(
                [
                    ("prep", tree_preprocessor),
                    (
                        "model",
                        CloneableCatBoostRegressor(
                            iterations=500,
                            learning_rate=0.02,
                            depth=3,
                            l2_leaf_reg=5.0,
                            random_seed=42,
                            verbose=False,
                        ),
                    ),
                ]
            ),
        ),
        (
            "krr",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    ("model", KernelRidge(alpha=0.6, kernel="polynomial", degree=2, coef0=2.5)),
                ]
            ),
        ),
        (
            "huber",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    ("model", HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=1000)),
                ]
            ),
        ),
        (
            "bayesian_ridge",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    (
                        "model",
                        BayesianRidge(
                            max_iter=1000,
                            alpha_1=1e-6,
                            alpha_2=1e-6,
                            lambda_1=1e-6,
                            lambda_2=1e-6,
                        ),
                    ),
                ]
            ),
        ),
    ]

    return StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5),
        cv=5,
        n_jobs=-1,
        passthrough=False,
    )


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
    # 1. Load Data — record the read without opening the file at import time.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)

    # 2. Prepare Data — mark the raw target and reproduce the original hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Preprocess and fit. Discover the original column groups before adding
    #    summaries, and compute the summaries before pruning any binary columns.
    cat_cols = X.select_dtypes(include=["object"]).columns
    binary_cols = X.columns.difference(cat_cols, sort=False)
    binary = X[binary_cols]
    with_summaries = X.assign(
        bin_row_sum=binary.sum(axis=1),
        bin_row_mean=binary.mean(axis=1),
        bin_row_std=binary.std(axis=1).fillna(0),
        bin_active_count=(binary > 0).sum(axis=1),
    )
    summarized = (binary_cols.size > 0).skb.if_else(with_summaries, X)

    # Keep variance filtering and duplicate detection as independent learned
    # nodes, in the same order and with the same pandas predicates as the source.
    nonconstant_binary = summarized[binary_cols].skb.apply(
        NonzeroVarianceColumns(), no_wrap=True
    )
    kept_binary = nonconstant_binary.skb.apply(UniqueBinaryColumns(), no_wrap=True)
    dropped_binary_cols = binary_cols.difference(kept_binary.columns, sort=False)
    pruned = summarized.drop(columns=dropped_binary_cols)

    ordinal = pruned[cat_cols].astype(str).skb.apply(
        OptionalOrdinalEncoder(), no_wrap=True
    )
    frequencies = ordinal.skb.apply(FrequencyEncoder(), no_wrap=True)

    # Restore the original order after ordinal replacement. Frequency columns
    # are appended in categorical-column order, unless replacing an existing name.
    numeric_and_summaries = pruned.drop(columns=cat_cols)
    encoded = numeric_and_summaries.skb.concat([ordinal], axis=1)[pruned.columns]
    feature_cols = encoded.columns.union(frequencies.columns, sort=False)
    replaced_cols = encoded.columns.intersection(frequencies.columns, sort=False)
    features = (
        encoded.drop(columns=replaced_cols)
        .skb.concat([frequencies], axis=1)[feature_cols]
        .astype(np.float32)
    )
    pred = visible_stack(features, y, build_stacking_ensemble())

    # 4. Score the single hold-out with R². The splitter on mark_as_X drives.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
