import lightgbm as lgb
import numpy as np
import pandas as pd
import skrub
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import FastICA, PCA, TruncatedSVD
from sklearn.ensemble import StackingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, HuberRegressor, RidgeCV
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection


class DropConstantColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.columns_ = X.columns[X.nunique() > 1]
        return self

    def transform(self, X):
        return X[self.columns_]


class DropDuplicateColumns(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        if X.shape[1] == 0:
            self.columns_ = X.columns
            return self

        # Match the original's tuple keys and keep the first occurrence.
        # Transposing and calling duplicated() would compare NaNs differently.
        signatures = X.apply(lambda col: tuple(col.values), result_type="reduce")
        first_name = dict(zip(reversed(signatures.tolist()), reversed(X.columns)))
        first_for_each = signatures.map(first_name.__getitem__)
        self.columns_ = X.columns[first_for_each.to_numpy() == X.columns.to_numpy()]
        return self

    def transform(self, X):
        return X[self.columns_]


class AdaptiveProjection(TransformerMixin, BaseEstimator):
    def __init__(self, estimator, prefix, skip_on_error=False):
        self.estimator = estimator
        self.prefix = prefix
        self.skip_on_error = skip_on_error

    def _fit_projection(self, X, use_fit_transform):
        self.estimator_ = None
        width = X.shape[1]
        if width == 0:
            return pd.DataFrame(index=X.index)

        # The original component count depends on the retained numeric width.
        # Resolve it at fit time, after this fold's column filtering.
        n_components = min(10, max(2, width - 1)) if width > 1 else 1
        estimator = clone(self.estimator).set_params(n_components=n_components)
        try:
            if use_fit_transform:
                values = estimator.fit_transform(X)
            else:
                estimator.fit(X)
        except Exception:
            if not self.skip_on_error:
                raise
            return pd.DataFrame(index=X.index)

        self.estimator_ = estimator
        if use_fit_transform:
            return self._to_frame(values, X.index)

    def _to_frame(self, values, index):
        columns = self.prefix + pd.RangeIndex(values.shape[1]).astype(str)
        return pd.DataFrame(values, index=index, columns=columns)

    def fit(self, X, y=None):
        self._fit_projection(X, use_fit_transform=False)
        return self

    def fit_transform(self, X, y=None):
        return self._fit_projection(X, use_fit_transform=True)

    def transform(self, X):
        if self.estimator_ is None:
            return pd.DataFrame(index=X.index)
        return self._to_frame(self.estimator_.transform(X), X.index)


class CategoryCounts(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, reference=None):
        self.counts_ = (
            reference.apply(pd.Series.value_counts, result_type="reduce")
            if X.shape[1]
            else pd.Series(dtype=object)
        )
        return self

    def fit_transform(self, X, y=None, *, reference=None):
        return self.fit(X, y, reference=reference).transform(X)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return X.apply(lambda col: col.map(self.counts_[col.name]).fillna(0))


class CategoryLabels(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None, *, reference=None):
        if X.shape[1] == 0:
            self.encoders_ = pd.Series(dtype=object)
        else:
            self.encoders_ = reference.apply(
                lambda col: LabelEncoder().fit(list(set(col))),
                result_type="reduce",
            )
        return self

    def fit_transform(self, X, y=None, *, reference=None):
        return self.fit(X, y, reference=reference).transform(X)

    def _encode(self, col):
        classes = self.encoders_[col.name].classes_
        codes = pd.Series(np.arange(len(classes)), index=classes)
        values = pd.Series(np.asarray(col, dtype=classes.dtype), index=col.index)
        # A category present only in held-out rows has no fitted label code.
        return values.map(codes).fillna(-1)

    def transform(self, X):
        if X.shape[1] == 0:
            return X
        return X.apply(self._encode)


class CloneableCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        return type(self)(**self.get_params(deep=False))


def blend_predictions(stack, cb, xgb_pred, mode):
    if mode == "fit":
        return None
    gbdt = 0.5 * cb + 0.5 * xgb_pred
    return 0.6 * stack + 0.4 * gbdt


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
    # 1. Load data. test.csv remains an encoding reference because it affected
    #    the original validation features. Read it directly without the
    #    existence guard; omit test prediction and submission generation.
    data = skrub.as_data_op("./input/train.csv").skb.apply_func(pd.read_csv)
    test_reference = skrub.as_data_op("./input/test.csv").skb.apply_func(pd.read_csv)

    # 2. Mark the raw target and reproduce the original 80/20 hold-out.
    y = data["y"].skb.mark_as_y()
    X = data.drop(columns=["ID", "y"]).skb.mark_as_X(
        cv=ShuffleSplit(n_splits=1, test_size=0.2, random_state=42),
        split_kwargs={},
    )

    # 3. Engineer features and fit the original stacking model and boosters.
    #    Fit column selection, projections, and encoders without the scored
    #    rows. The category maps still use the original external test reference.
    numeric = X.select_dtypes(include=["number", "bool"])
    retained_num = numeric.skb.apply(DropConstantColumns(), no_wrap=True)
    retained_num = retained_num.skb.apply(DropDuplicateColumns(), no_wrap=True)
    clean_num = retained_num.fillna(0)

    row_stats = skrub.deferred(pd.DataFrame)(
        {
            "row_active_sum": clean_num.sum(axis=1),
            "row_active_mean": clean_num.mean(axis=1),
            "row_active_std": clean_num.std(axis=1),
        },
        index=clean_num.index,
    )
    row_stats = (clean_num.shape[1] > 0).skb.if_else(row_stats, clean_num)

    svd = clean_num.skb.apply(
        AdaptiveProjection(TruncatedSVD(random_state=42), "svd_"),
        no_wrap=True,
    )
    pca = clean_num.skb.apply(
        AdaptiveProjection(PCA(random_state=42), "pca_"),
        no_wrap=True,
    )
    ica = clean_num.skb.apply(
        AdaptiveProjection(
            FastICA(random_state=42, max_iter=1000, tol=1e-3),
            "ica_",
            skip_on_error=True,
        ),
        no_wrap=True,
    )
    grp = clean_num.skb.apply(
        AdaptiveProjection(GaussianRandomProjection(eps=0.1, random_state=42), "grp_"),
        no_wrap=True,
    )
    srp = clean_num.skb.apply(
        AdaptiveProjection(
            SparseRandomProjection(dense_output=True, random_state=42), "srp_"
        ),
        no_wrap=True,
    )

    cats = X.select_dtypes(exclude=["number", "bool"]).astype(str)
    reference = skrub.deferred(pd.concat)(
        [cats, test_reference[cats.columns].astype(str)], axis=0
    )
    frequencies = cats.skb.apply(
        CategoryCounts(),
        no_wrap=True,
        fit_transform_kwargs={"reference": reference},
    ).add_prefix("freq_")
    labels = cats.skb.apply(
        CategoryLabels(),
        no_wrap=True,
        fit_transform_kwargs={"reference": reference},
    )

    # Restore the original order of retained raw columns before appending the
    # engineered blocks, so the boosters see the same feature ordering.
    raw_features = skrub.deferred(pd.concat)([retained_num, labels], axis=1)
    raw_features = raw_features[X.columns[X.columns.isin(raw_features.columns)]]
    features = (
        skrub.deferred(pd.concat)(
            [raw_features, row_stats, svd, pca, ica, grp, srp, frequencies], axis=1
        )
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(np.float32)
    )

    linear_preprocessor = Pipeline([("scale", RobustScaler())])
    estimators = [
        (
            "lgb",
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
        (
            "xgb",
            xgb.XGBRegressor(
                n_estimators=300,
                learning_rate=0.01,
                max_depth=3,
                colsample_bytree=0.7,
                subsample=0.75,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=42,
                tree_method="hist",
                verbosity=0,
            ),
        ),
        (
            "cb",
            CloneableCatBoostRegressor(
                iterations=600,
                learning_rate=0.02,
                depth=4,
                l2_leaf_reg=5.0,
                subsample=0.8,
                random_seed=42,
                verbose=False,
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

    stack_pred = visible_stack(features, y, StackingRegressor(
            estimators=estimators,
            final_estimator=RidgeCV(alphas=np.logspace(-1, 4, 30), cv=5),
            cv=5,
            n_jobs=-1,
            passthrough=False,
        ))
    cb_pred = features.skb.apply(
        CloneableCatBoostRegressor(
            iterations=800,
            learning_rate=0.02,
            depth=4,
            l2_leaf_reg=5.0,
            subsample=0.8,
            random_seed=42,
            verbose=False,
        ),
        y=y,
    )
    xgb_pred = features.skb.apply(
        xgb.XGBRegressor(
            n_estimators=400,
            learning_rate=0.01,
            max_depth=3,
            colsample_bytree=0.7,
            subsample=0.75,
            reg_alpha=2.0,
            reg_lambda=5.0,
            random_state=42,
            tree_method="hist",
            verbosity=0,
        ),
        y=y,
    )
    pred = stack_pred.skb.apply_func(
        blend_predictions, cb_pred, xgb_pred, skrub.eval_mode()
    )

    # 4. Score the blended predictions once on the hold-out defined above.
    if __name__ == "__main__":
        search = pred.skb.make_grid_search(
            n_jobs=1, fitted=True, refit=False, scoring="r2"
        )
        print(search.results_)
        for variant_score in search.results_["mean_test_score"]:
            print(f"Variant score: {variant_score}")
        print(f"Final Validation Performance: {search.results_['mean_test_score'].iloc[0]}")
