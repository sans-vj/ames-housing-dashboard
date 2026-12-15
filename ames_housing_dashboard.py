# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair==6.4.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "statsmodels==0.15.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import numpy as np
    import altair as alt
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    return alt, mo, np, pd, sm, variance_inflation_factor


@app.cell
def _(pd):
    housing_url = "https://raw.githubusercontent.com/sans-vj/ames-housing/refs/heads/main/housing.csv"
    names_url = "https://raw.githubusercontent.com/sans-vj/ames-housing/refs/heads/main/column_names.csv"

    house_raw = pd.read_csv(housing_url)

    # readable column names: original -> new
    column_names = pd.read_csv(names_url)
    house_raw = house_raw.rename(columns=dict(zip(column_names["original"], column_names["new"])))
    return column_names, house_raw


@app.cell
def _(house_raw, mo):

    ### Written entirely by AI
    # Task 1: Data Cleaning - Sana Ullah

    view_data = mo.vstack([
        mo.md("## 1. Data Cleaning"),
        mo.md(f"Number of houses: {house_raw.shape[0]}"),
        mo.md(f"Number of columns: {house_raw.shape[1]}"),
        house_raw.head()
    ])


@app.cell
def _(house_raw, mo):

    ### Written entirely by AI
    # Identify missing values

    missing_values = house_raw.isna().sum()

    missing_table = missing_values[
        missing_values > 0
    ].sort_values(ascending=False)

    view_missing = mo.vstack([
        mo.md("### Missing Values Before Cleaning"),
        missing_table.to_frame("Missing Values")
    ])


@app.cell
def _(house_raw, mo):

    ### Written entirely by AI
    # Handle missing categorical values

    house_clean = house_raw.copy()

    absence_columns = [
        "pool_quality",
        "misc_feature",
        "alley",
        "fence",
        "fireplace_quality",
        "garage_type",
        "garage_finish"
    ]

    house_clean[absence_columns] = (
        house_clean[absence_columns].fillna("None")
    )

    remaining_missing = house_clean.isna().sum()

    view_remaining = mo.vstack([
        mo.md("### Remaining Missing Values"),
        remaining_missing[
            remaining_missing > 0
        ].sort_values(ascending=False).to_frame("Missing Values")
    ])
    return (house_clean,)


@app.cell
def _(house_clean, mo):

    ### Written entirely by AI
    # Complete data cleaning

    house_prepared = house_clean.copy()

    # Handle garage categories
    for _col in ["garage_quality", "garage_condition"]:
        house_prepared[_col] = house_prepared[_col].fillna("None")

    # Handle basement categories
    for _col in [
        "basement_quality",
        "basement_condition",
        "basement_exposure",
        "basement_finish_type_1",
        "basement_finish_type_2"
    ]:
        _no_basement = house_prepared["basement_area"] == 0

        house_prepared.loc[_no_basement, _col] = (
            house_prepared.loc[_no_basement, _col].fillna("None")
        )

        house_prepared[_col] = house_prepared[_col].fillna(
            house_prepared.loc[~_no_basement, _col].mode().iloc[0]
        )

    # Handle masonry
    house_prepared.loc[
        house_prepared["masonry_area"] == 0, "masonry_type"
    ] = house_prepared.loc[
        house_prepared["masonry_area"] == 0, "masonry_type"
    ].fillna("None")

    house_prepared["masonry_type"] = (
        house_prepared["masonry_type"].fillna("Unknown")
    )

    # Handle numerical missing values
    for _col in ["lot_frontage", "masonry_area"]:
        house_prepared[_col] = house_prepared[_col].fillna(
            house_prepared[_col].median()
        )

    house_prepared["garage_year_built"] = (
        house_prepared["garage_year_built"].fillna(0)
    )

    # Handle missing electrical information
    house_prepared["electrical"] = (
        house_prepared["electrical"].fillna(
            house_prepared["electrical"].mode().iloc[0]
        )
    )

    # Check final missing values
    view_cleaned = mo.vstack([
        mo.md("### Data Cleaning Results"),
        mo.md(f"Total houses: {len(house_prepared)}"),
        mo.md(f"Missing values: {house_prepared.isna().sum().sum()}")
    ])
    return (house_prepared,)


@app.cell
def _(house_prepared, mo):

    ### Written entirely by AI
    # Task 2: Ordinal Encoding - Sana Ullah

    house_ordinal = house_prepared.copy()

    quality_map = {
        "None": 0,
        "Po": 1,
        "Fa": 2,
        "TA": 3,
        "Gd": 4,
        "Ex": 5
    }

    quality_columns = []

    for _col in house_prepared.columns:
        _levels = set(house_prepared[_col].unique())

        if len(_levels) > 1 and _levels.issubset(quality_map):
            if house_prepared[_col].value_counts(normalize=True).max() < 0.95:
                quality_columns.append(_col)

    for _col in quality_columns:
        house_ordinal[_col] = house_prepared[_col].map(quality_map)

    view_ordinal = mo.vstack([
        mo.md("## 2. Encoding"),
        mo.md("### Ordinal Quality Encoding"),
        mo.md(f"Encoded columns: {len(quality_columns)}"),
        house_ordinal[quality_columns].head()
    ])
    return house_ordinal, quality_columns


@app.cell
def _(house_ordinal, mo, pd):

    ### Written entirely by AI
    # Task 2: Dummy Encoding - Sana Ullah

    nominal_candidates = [
        "neighborhood",
        "zoning",
        "dwelling_class",
        "house_style",
        "building_type",
        "sale_condition",
        "garage_type",
        "central_air"
    ]

    nominal_columns = []
    reference_levels = {}
    dummy_input = pd.DataFrame(index=house_ordinal.index)

    for _col in nominal_candidates:
        if _col in house_ordinal.columns:
            _values = house_ordinal[_col].astype(str)

            if _values.value_counts(normalize=True).max() < 0.95:
                nominal_columns.append(_col)

                _levels = sorted(_values.unique())
                reference_levels[_col] = _levels[0]

                dummy_input[_col] = pd.Categorical(
                    _values, categories=_levels
                )

    dummy_data = pd.get_dummies(
        dummy_input,
        drop_first=True,
        dtype=int
    )

    numeric_data = house_ordinal.select_dtypes(
        include="number"
    ).drop(
        columns=["id", "dwelling_class", "garage_year_built"],
        errors="ignore"
    )

    house_encoded = pd.concat(
        [numeric_data, dummy_data], axis=1
    )

    view_dummies = mo.vstack([
        mo.md("### Dummy Encoding Results"),
        mo.md(f"Encoded categorical columns: {len(nominal_columns)}"),
        mo.md(f"New dummy columns: {dummy_data.shape[1]}"),
        mo.md(f"Total houses: {len(house_encoded)}"),
        mo.md("### Reference Categories"),
        pd.Series(reference_levels).to_frame("Reference"),
        dummy_data.head()
    ])
    return dummy_data, house_encoded, nominal_columns


@app.cell
def _(house_encoded, mo, np):

    ### Written entirely by AI
    # Task 3: Multicollinearity - Sana Ullah
    # Correlation analysis

    predictors = house_encoded.drop(
        columns=["sale_price"]
    )

    correlation_matrix = predictors.corr()

    upper_triangle = correlation_matrix.where(
        np.triu(
            np.ones(correlation_matrix.shape),
            k=1
        ).astype(bool)
    )

    correlation_pairs = (
        upper_triangle.stack()
        .reset_index()
    )

    correlation_pairs.columns = [
        "Predictor 1",
        "Predictor 2",
        "Correlation"
    ]

    strong_correlations = correlation_pairs[
        correlation_pairs["Correlation"].abs() >= 0.80
    ].copy()

    strong_correlations = strong_correlations.sort_values(
        "Correlation",
        key=lambda x: x.abs(),
        ascending=False
    )

    view_correlations = mo.vstack([
        mo.md("## 3. Multicollinearity"),
        mo.md("### Strongly Correlated Predictors"),
        mo.md(f"Strong correlation pairs: {len(strong_correlations)}"),
        strong_correlations
    ])
    return (predictors,)


@app.cell
def _(column_names, mo, pd, predictors, sm, variance_inflation_factor):

    ### Written entirely by AI
    # Remove redundant predictors before VIF

    area_parts = column_names.loc[
        column_names["original"].isin([
            "1stFlrSF",
            "2ndFlrSF",
            "LowQualFinSF",
            "BsmtFinSF1",
            "BsmtFinSF2",
            "BsmtUnfSF"
        ]),
        "new"
    ].tolist()

    redundant_columns = area_parts + [
        "garage_condition",
        "garage_area"
    ]

    redundant_columns += [
        _col for _col in predictors.columns
        if _col.startswith("dwelling_class_")
    ]

    X_vif_start = predictors.drop(
        columns=redundant_columns,
        errors="ignore"
    ).astype(float)

    # Remove constant predictors
    X_vif_start = X_vif_start.loc[
        :, X_vif_start.nunique() > 1
    ]

    # Calculate VIF
    vif_design = sm.add_constant(
        X_vif_start,
        has_constant="add"
    )

    vif_table = pd.DataFrame({
        "Predictor": X_vif_start.columns,
        "VIF": [
            variance_inflation_factor(
                vif_design.to_numpy(), _i
            )
            for _i in range(1, vif_design.shape[1])
        ]
    }).sort_values("VIF", ascending=False)

    view_vif = mo.vstack([
        mo.md("### Variance Inflation Factor (VIF)"),
        mo.md(f"Predictors remaining: {X_vif_start.shape[1]}"),
        vif_table
    ])
    return X_vif_start, vif_table


@app.cell
def _(
    X_vif_start,
    dummy_data,
    house_prepared,
    mo,
    nominal_columns,
    pd,
    sm,
    variance_inflation_factor,
    vif_table,
):

    ### Written entirely by AI
    # Improve reference categories and recalculate VIF

    revised_dummy_input = pd.DataFrame(
        index=house_prepared.index
    )

    revised_references = {}

    for _col in nominal_columns:
        if _col != "dwelling_class":
            _values = house_prepared[_col].astype(str)
            _reference = _values.mode().iloc[0]

            revised_references[_col] = _reference

            _levels = [_reference] + [
                _level for _level in sorted(_values.unique())
                if _level != _reference
            ]

            revised_dummy_input[_col] = pd.Categorical(
                _values, categories=_levels
            )

    revised_dummies = pd.get_dummies(
        revised_dummy_input,
        drop_first=True,
        dtype=int
    )

    X_revised = pd.concat([
        X_vif_start.drop(
            columns=dummy_data.columns,
            errors="ignore"
        ),
        revised_dummies
    ], axis=1).astype(float)

    revised_design = sm.add_constant(
        X_revised,
        has_constant="add"
    )

    revised_vif = pd.DataFrame({
        "Predictor": X_revised.columns,
        "VIF": [
            variance_inflation_factor(
                revised_design.to_numpy(), _i
            )
            for _i in range(1, revised_design.shape[1])
        ]
    }).sort_values("VIF", ascending=False)

    view_revised_vif = mo.vstack([
        mo.md("### Improved Multicollinearity Analysis"),
        mo.md("Most common categories used as references."),
        mo.md(f"Maximum VIF before: {vif_table['VIF'].max():.2f}"),
        mo.md(f"Maximum VIF after: {revised_vif['VIF'].max():.2f}"),
        pd.Series(revised_references).to_frame("Reference"),
        revised_vif.head(15)
    ])
    return X_revised, revised_references


@app.cell
def _(X_revised, house_encoded, mo, pd, sm, variance_inflation_factor):

    ### Written entirely by AI
    # Final multicollinearity check - Sana Ullah

    X_model = X_revised.drop(
        columns=["garage_quality"],
        errors="ignore"
    ).copy()

    y_model = house_encoded["sale_price"].astype(float)

    final_design = sm.add_constant(
        X_model,
        has_constant="add"
    )

    final_vif = pd.DataFrame({
        "Predictor": X_model.columns,
        "VIF": [
            variance_inflation_factor(
                final_design.to_numpy(), _i
            )
            for _i in range(1, final_design.shape[1])
        ]
    }).sort_values("VIF", ascending=False)

    view_final_vif = mo.vstack([
        mo.md("### Final Multicollinearity Check"),
        mo.md(f"Total houses: {len(X_model)}"),
        mo.md(f"Total predictors: {X_model.shape[1]}"),
        mo.md(f"Maximum VIF: {final_vif['VIF'].max():.2f}"),
        mo.md(f"Predictors with VIF above 10: {(final_vif['VIF'] > 10).sum()}"),
        final_vif.head(10)
    ])
    return X_model, y_model


@app.cell
def _(X_model, revised_references, y_model):
    ### Written entirely by AI - integration of both contributions
    # Use Sana's screened predictors as input to Sumitsinh's reduction.
    X = X_model.copy()
    y = y_model.copy()
    dummy_sources = list(revised_references)
    return X, dummy_sources, y


@app.cell
def _(X, dummy_sources, np, pd, sm, y):
    ### backward elimination: largest p-value first, down to one predictor
    def characteristic(term):
        for source in dummy_sources:
            if term.startswith(source + "_"):
                return source
        return term

    def fit_gamma(columns):
        family = sm.families.Gamma(link=sm.families.links.Log())
        return sm.GLM(y, sm.add_constant(X[columns]), family=family).fit()

    _columns = list(X.columns)
    _rows = []
    models = []
    _removed = "(start)"
    while _columns:
        _model = fit_gamma(_columns)
        models.append((list(_columns), _model))
        _rows.append({
            "step": len(_rows),
            "removed": _removed,
            "predictors": len(_columns),
            "characteristics": len({characteristic(c) for c in _columns}),
            "AIC": round(float(_model.aic), 0),
            "MAE": round(float(np.mean(np.abs(y - _model.fittedvalues))), 0),
        })
        _removed = _model.pvalues.drop("const").idxmax()
        _columns.remove(_removed)
    steps = pd.DataFrame(_rows)
    return characteristic, models, steps


@app.cell
def _(models, steps):
    ### stopping rule: fewest characteristics with MAE at most 5 % above the start
    tolerance = 0.05
    _ok = steps[steps["MAE"] <= steps.loc[0, "MAE"] * (1 + tolerance)]
    chosen_step = int(_ok.sort_values(["characteristics", "predictors"]).index[0])
    final_columns, final_model = models[chosen_step]
    return chosen_step, final_columns, final_model, tolerance


@app.cell
def _(alt, chosen_step, mo, steps, tolerance):
    ### trade-off chart and table
    _line = alt.Chart(steps).mark_line(point=True).encode(
        x=alt.X("predictors:Q", title="Number of predictors"),
        y=alt.Y("MAE:Q", title="Average error ($)", scale=alt.Scale(zero=False)),
        tooltip=["step", "removed", "predictors", "characteristics", "MAE", "AIC"],
    )
    _stop = alt.Chart(steps.iloc[[chosen_step]]).mark_point(
        size=200, color="red", filled=True
    ).encode(x="predictors:Q", y="MAE:Q")
    _row = steps.loc[chosen_step]

    view_q1 = mo.vstack([
        mo.md(f"""## How many characteristics do we need?
    **{_row["characteristics"]} characteristics** (instead of {steps.loc[0, "characteristics"]}).
    The average error is **${_row["MAE"]:,.0f}**, compared with ${steps.loc[0, "MAE"]:,.0f} with all of them.
    We stop at the smallest model whose error is at most {tolerance:.0%} higher than at the start."""),
        _line + _stop,
        mo.accordion({"Every reduction step": mo.ui.table(steps, selection=None)}),
    ])
    return (view_q1,)


@app.cell
def _(
    characteristic,
    dummy_sources,
    final_columns,
    final_groups,
    final_model,
    mo,
    np,
    pd,
    plain_label,
    plain_numbers,
):
    ### effects in percent
    _ci = final_model.conf_int()
    _rows = []
    for _term in final_columns:
        _source = characteristic(_term)
        if _source in dummy_sources:
            _size, _per, _kind = 1, f"vs. {final_groups[_source]['reference_name']}", "Location and type"
        else:
            _size, _per = plain_numbers.get(_term, ("", 1, "per unit"))[1:]
            _kind = "House"
        _rows.append({
            "column": _term,
            "kind": _kind,
            "characteristic": f"{plain_label(_term)} ({_per})",
            "change": np.exp(final_model.params[_term] * _size) - 1,
            "low": np.exp(_ci.loc[_term, 0] * _size) - 1,
            "high": np.exp(_ci.loc[_term, 1] * _size) - 1,
        })
    effects = pd.DataFrame(_rows).sort_values("change", key=abs, ascending=False)
    effects["direction"] = np.where(effects["change"] > 0, "Raises price", "Lowers price")
    view_effects_table = mo.ui.table(
        pd.DataFrame({
            "Characteristic": effects["characteristic"],
            "Change in price": [f"{_c:+.1%}" for _c in effects["change"]],
            "95% range": [f"{_l:+.1%} to {_h:+.1%}" for _l, _h in zip(effects["low"], effects["high"])],
        }),
        selection=None, page_size=30,
    )
    return effects, view_effects_table


@app.cell
def _(
    X,
    dummy_sources,
    final_columns,
    house_prepared,
    mo,
    plain_groups,
    plain_levels,
    revised_references,
):
    ## Written partially by AI - reference reporting adapted to Sana's encoding
    # Which levels ended up in the reference group
    final_groups = {}
    _lines = []
    for _source in dummy_sources:
        _levels = sorted(house_prepared.loc[X.index, _source].fillna("None").astype(str).unique())
        _kept = [lv for lv in _levels if f"{_source}_{lv}" in final_columns]
        _group = plain_groups.get(_source, _source)
        if not _kept:
            _lines.append(f"- **{_group}**: not in the final model.")
            continue
        _reference = revised_references[_source]
        _names = plain_levels.get(_source, {})
        _merged = [lv for lv in _levels if lv != _reference and lv not in _kept]
        final_groups[_source] = {
            "levels": _levels, "reference": _reference, "kept": _kept, "merged": _merged,
            "reference_name": _names.get(_reference, _reference),
        }
        _text = f"- **{_group}**: compared with **{_names.get(_reference, _reference)}**."
        if _merged:
            _text += (f" {', '.join(_names.get(lv, lv) for lv in _merged)} have no effect of their own, "
                      f"so the model values them like {_names.get(_reference, _reference)}.")
        _lines.append(_text)
    view_references = mo.md("### Reference groups: what each effect is compared with\n" + "\n".join(_lines))
    return final_groups, view_references


@app.cell
def _(characteristic, dummy_sources):
    ##
    # column -> (name, step size, step in words)
    plain_numbers = {
        "living_area": ("Living area", 100, "per 100 sq ft"),
        "basement_area": ("Basement area", 100, "per 100 sq ft"),
        "lot_area": ("Lot size", 1000, "per 1,000 sq ft"),
        "lot_frontage": ("Street frontage", 10, "per 10 ft"),
        "masonry_area": ("Masonry veneer", 100, "per 100 sq ft"),
        "garage_cars": ("Garage size", 1, "per car space"),
        "overall_quality": ("Overall quality", 1, "per point, scale 1-10"),
        "overall_condition": ("Overall condition", 1, "per point, scale 1-10"),
        "year_built": ("Year built", 10, "per 10 years newer"),
        "year_remodeled": ("Year remodeled", 10, "per 10 years later"),
        "year_sold": ("Year sold", 1, "per year later"),
        "month_sold": ("Month sold", 1, "per month later"),
        "exterior_quality": ("Exterior quality", 1, "per level"),
        "exterior_condition": ("Exterior condition", 1, "per level"),
        "basement_quality": ("Basement quality (height)", 1, "per level"),
        "basement_condition": ("Basement condition", 1, "per level"),
        "heating_quality": ("Heating quality", 1, "per level"),
        "kitchen_quality": ("Kitchen quality", 1, "per level"),
        "fireplace_quality": ("Fireplace quality", 1, "per level"),
        "bedrooms": ("Bedrooms", 1, "per bedroom"),
        "kitchens": ("Kitchens", 1, "per kitchen"),
        "rooms": ("Rooms", 1, "per room"),
        "fireplaces": ("Fireplaces", 1, "per fireplace"),
        "full_baths": ("Full bathrooms", 1, "per bathroom"),
        "half_baths": ("Half bathrooms", 1, "per bathroom"),
        "basement_full_baths": ("Full bathrooms in basement", 1, "per bathroom"),
        "basement_half_baths": ("Half bathrooms in basement", 1, "per bathroom"),
        "wood_deck_area": ("Wood deck", 100, "per 100 sq ft"),
        "open_porch_area": ("Open porch", 100, "per 100 sq ft"),
        "enclosed_porch_area": ("Enclosed porch", 100, "per 100 sq ft"),
        "three_season_porch_area": ("Three-season porch", 100, "per 100 sq ft"),
        "screen_porch_area": ("Screen porch", 100, "per 100 sq ft"),
        "pool_area": ("Pool", 100, "per 100 sq ft"),
        "misc_value": ("Extras like a shed", 1000, "per $1,000"),
    }
    plain_groups = {
        "neighborhood": "Neighborhood", "zoning": "Zoning", "building_type": "Building type",
        "sale_condition": "Sale type", "central_air": "Central air", "house_style": "House style",
        "garage_type": "Garage type",
    }
    plain_levels = {
        "neighborhood": {
            "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
            "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
            "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert",
            "IDOTRR": "Iowa DOT and Rail Road", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
            "NAmes": "North Ames", "NoRidge": "Northridge", "NPkVill": "Northpark Villa",
            "NridgHt": "Northridge Heights", "NWAmes": "Northwest Ames", "OldTown": "Old Town",
            "SWISU": "South & West of ISU", "Sawyer": "Sawyer", "SawyerW": "Sawyer West",
            "Somerst": "Somerset", "StoneBr": "Stone Brook", "Timber": "Timberland", "Veenker": "Veenker",
        },
        "zoning": {"RL": "low density", "RM": "medium density", "RH": "high density",
                   "FV": "floating village", "C (all)": "commercial"},
        "building_type": {"1Fam": "single-family house", "2fmCon": "two-family conversion", "Duplex": "duplex",
                          "TwnhsE": "townhouse, end unit", "Twnhs": "townhouse, inside unit"},
        "sale_condition": {"Normal": "normal sale", "Abnorml": "foreclosure or short sale",
                           "AdjLand": "adjoining land", "Alloca": "linked properties",
                           "Family": "sale between family members", "Partial": "new house, sold before finished"},
        "central_air": {"Y": "yes", "N": "no"},
    }
    quality_words = {5: "Excellent", 4: "Good", 3: "Typical", 2: "Fair", 1: "Poor", 0: "None (not there)"}

    def plain_label(column):
        _source = characteristic(column)
        if _source in dummy_sources:
            _level = column[len(_source) + 1:]
            return f"{plain_groups.get(_source, _source)}: {plain_levels.get(_source, {}).get(_level, _level)}"
        return plain_numbers.get(column, (column.replace("_", " ").capitalize(),))[0]

    return (
        plain_groups,
        plain_label,
        plain_levels,
        plain_numbers,
        quality_words,
    )


@app.cell
def _(chosen_step, steps):
    ###
    # Tab 1: summary
    _start = steps.iloc[0]
    _stop = steps.loc[chosen_step]
    _aic_best = steps.loc[steps["AIC"].idxmin()]
    _next = steps.loc[chosen_step + 1] if chosen_step + 1 < len(steps) else None
    answer_q1 = (
        f"**{_stop['characteristics']} characteristics are enough** (out of {_start['characteristics']}). "
        f"The model then misses the sale price by **${_stop['MAE']:,.0f}** on average, "
        f"only ${_stop['MAE'] - _start['MAE']:,.0f} more than with all of them."
    )
    why_q1 = f"""
    ### Why we stop here
    - **Why 5%:** every characteristic costs an inspector's time, so ${...} more error is a fair price for {...} fewer characteristics.
    - **The next step is more expensive:** removing one more column raises the error to ${_next['MAE']:,.0f}, and the error rises faster from there (see the chart).
    - **Pure statistics would keep more:** the AIC is lowest at {_aic_best['characteristics']} characteristics (error ${_aic_best['MAE']:,.0f}). It does not count the cost of checking a characteristic.
    """ if _next is not None else ""
    return answer_q1, why_q1


@app.cell
def _(alt, effects):
    ##
    # Tab 2: one bar per column with its 95% range
    def effect_chart(data, title):
        _order = data.sort_values("change", ascending=False)["characteristic"].tolist()
        _base = alt.Chart(data).encode(
            y=alt.Y("characteristic:N", sort=_order, title=None, axis=alt.Axis(labelLimit=320)),
            tooltip=[
                alt.Tooltip("characteristic:N", title="Characteristic"),
                alt.Tooltip("change:Q", title="Change in price", format="+.1%"),
                alt.Tooltip("low:Q", title="95% range from", format="+.1%"),
                alt.Tooltip("high:Q", title="95% range to", format="+.1%"),
            ],
        )
        _bars = _base.mark_bar(size=14).encode(
            x=alt.X("change:Q", title="Change in estimated price", axis=alt.Axis(format="+.0%")),
            color=alt.Color("direction:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Raises price", "Lowers price"], range=["#257de0", "#ec4647"])),
        )
        _range = _base.mark_rule(color="#333333").encode(x="low:Q", x2="high:Q")
        return (_bars + _range).properties(title=title, width=430, height=24 * len(data))

    chart_house_q2 = effect_chart(effects[effects["kind"] == "House"], "House characteristics")
    chart_groups_q2 = effect_chart(effects[effects["kind"] != "House"], "Location, type and sale")
    return chart_groups_q2, chart_house_q2


@app.cell
def _(X, effects, final_groups, final_model):
    ##
    # Tab 2: "Impact" = effect of a typical difference between Ames houses (coef * std)
    _house = effects[effects["kind"] == "House"].copy()
    _house["impact"] = [abs(final_model.params[_c]) * X[_c].std() for _c in _house["column"]]
    _top = _house.sort_values("impact", ascending=False).head(4)

    _best = effects[effects["kind"] != "House"].sort_values("change", ascending=False).iloc[0]
    _top_names = [_l.split(" (")[0].lower() for _l in _top["characteristic"]]
    _first_step = _top.iloc[0]["characteristic"].split("(")[1].rstrip(")")
    answer_q2 = (
        f"**{(', '.join(_top_names[:2])).capitalize()} and {_top_names[2]} drive the price most.** "
        f"For example, {_top_names[0]} changes the price by {_top.iloc[0]['change']:+.1%} {_first_step}. "
        f"Location matters too: the same house is worth about {_best['change']:.0%} more in {_best['characteristic'].split(': ')[1].split(' (')[0]} than in "
        f"{final_groups['neighborhood']['reference_name'] if 'neighborhood' in final_groups else 'the reference'}."
    )
    return (answer_q2,)


@app.cell
def _(X, final_model, house_prepared, np, pd, y):
    ##
    # Tab 3: errors of the final model for every house
    residuals_q3 = pd.DataFrame({
        "House ID": house_prepared.loc[X.index, "id"],
        "Sale price": y,
        "Estimate": final_model.fittedvalues,
        "Deviance residual": final_model.resid_deviance,
    })
    residuals_q3["Error ($)"] = residuals_q3["Estimate"] - residuals_q3["Sale price"]
    residuals_q3["Error (%)"] = residuals_q3["Error ($)"].abs() / residuals_q3["Sale price"]
    residuals_q3["Neighborhood"] = house_prepared.loc[X.index, "neighborhood"]
    residuals_q3["Sale type"] = house_prepared.loc[X.index, "sale_condition"]
    residuals_q3["Living area"] = house_prepared.loc[X.index, "living_area"]
    residuals_q3["Price range"] = pd.cut(
        residuals_q3["Sale price"],
        bins=[0, 100_000, 200_000, 300_000, 500_000, np.inf],
        labels=["Under $100k", "$100k-200k", "$200k-300k", "$300k-500k", "Over $500k"],
    )
    median_error_q3 = residuals_q3["Error (%)"].median()
    mae_final_q3 = residuals_q3["Error ($)"].abs().mean()
    return mae_final_q3, median_error_q3, residuals_q3


@app.cell
def _(mo):
    ##
    group_by_q3 = mo.ui.dropdown(
        options=["Sale type", "Price range", "Neighborhood"],
        value="Sale type",
        label="Show the error by",
    )
    return (group_by_q3,)


@app.cell
def _(alt, group_by_q3, plain_levels, residuals_q3):
    ##
    # Tab 3: average error per group; color shows if the model is mostly too high or too low
    _col = group_by_q3.value
    _data = residuals_q3.copy()
    _names = {"Sale type": "sale_condition", "Neighborhood": "neighborhood"}
    if _col in _names:
        _data[_col] = _data[_col].map(plain_levels[_names[_col]]).fillna(_data[_col])
    summary_q3 = (
        _data.groupby(_col, observed=True)
        .agg(
            Houses=("Sale price", "size"),
            avg_pct=("Error (%)", "mean"),
            avg_dollar=("Error ($)", lambda s: s.abs().mean()),
            bias=("Error ($)", "mean"),
        )
        .reset_index()
    )
    summary_q3["Direction"] = summary_q3["bias"].map(lambda b: "Estimate mostly too high" if b > 0 else "Estimate mostly too low")
    chart_q3 = (
        alt.Chart(summary_q3)
        .mark_bar(size=16)
        .encode(
            x=alt.X("avg_pct:Q", title="Average error, in % of the sale price", axis=alt.Axis(format=".0%")),
            y=alt.Y(f"{_col}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("Direction:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Estimate mostly too high", "Estimate mostly too low"],
                                            range=["#ec4647", "#257de0"])),
            tooltip=[
                alt.Tooltip(f"{_col}:N"),
                alt.Tooltip("Houses:Q"),
                alt.Tooltip("avg_pct:Q", title="Average error (%)", format=".1%"),
                alt.Tooltip("avg_dollar:Q", title="Average error ($)", format="$,.0f"),
            ],
        )
        .properties(width=520, height=alt.Step(22))
    )
    return chart_q3, summary_q3


@app.cell
def _(alt, residuals_q3):
    ##
    # Tab 3: every house, estimate against sale price; on the grey line the estimate is exact
    _data = residuals_q3.assign(
        Worst=residuals_q3["Deviance residual"].abs().rank(ascending=False) <= 5
    )
    _points = alt.Chart(_data).mark_circle(opacity=0.5).encode(
        x=alt.X("Sale price:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="$,.0f")),
        y=alt.Y("Estimate:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="$,.0f")),
        color=alt.condition("datum.Worst", alt.value("#ec4647"), alt.value("#9c9c9c")),
        size=alt.condition("datum.Worst", alt.value(90), alt.value(20)),
        tooltip=["House ID:Q", alt.Tooltip("Sale price:Q", format="$,.0f"), alt.Tooltip("Estimate:Q", format="$,.0f"),
                 "Sale type:N", "Living area:Q"],
    )
    _line = alt.Chart({"values": [{"v": 35000}, {"v": 1400000}]}).mark_line(color="#c2c2c2").encode(x="v:Q", y="v:Q")
    scatter_q3 = (_line + _points).properties(
        title="Every house: estimate against sale price (red: 5 largest errors)", width=520, height=360
    )
    return (scatter_q3,)


@app.cell
def _(X, final_columns, final_model, np, pd, residuals_q3, sm, y):
    ##
    # Unusual houses: very large houses (over 4,000 sq ft) sold far below their size
    unusual_q3 = residuals_q3[(residuals_q3["Living area"] > 4000) & (residuals_q3["Sale price"] < 300_000)]
    _keep = ~X.index.isin(unusual_q3.index)
    model_without_q3 = sm.GLM(
        y[_keep], sm.add_constant(X.loc[_keep, final_columns]),
        family=sm.families.Gamma(link=sm.families.links.Log()),
    ).fit()

    # MAE only on the houses both models share
    mae_with_q3 = np.mean(np.abs(y[_keep] - final_model.fittedvalues[_keep]))
    mae_without_q3 = np.mean(np.abs(y[_keep] - model_without_q3.fittedvalues))
    effect_change_q3 = pd.DataFrame({
        "With all houses": np.exp(final_model.params) - 1,
        f"Without the {len(unusual_q3)} houses": np.exp(model_without_q3.params) - 1,
    }).drop(index="const")
    effect_change_q3["Change (percentage points)"] = (
        effect_change_q3.iloc[:, 1] - effect_change_q3.iloc[:, 0]
    ) * 100
    effect_change_q3 = effect_change_q3.reindex(
        effect_change_q3["Change (percentage points)"].abs().sort_values(ascending=False).index
    )
    return effect_change_q3, mae_with_q3, mae_without_q3, unusual_q3


@app.cell
def _(
    effect_change_q3,
    mae_with_q3,
    mae_without_q3,
    median_error_q3,
    plain_label,
    plain_levels,
    residuals_q3,
    unusual_q3,
):
    ##
    # Tab 3
    _r = residuals_q3
    _sale = _r.groupby("Sale type")["Error (%)"].mean()
    _price = _r.groupby("Price range", observed=True).agg(pct=("Error (%)", "mean"), bias=("Error ($)", "mean"), n=("Error (%)", "size"))
    _big = _r[_r["Living area"] > 4000]
    _worst = _r.reindex(_r["Deviance residual"].abs().sort_values(ascending=False).index).head(3)
    _top_change = effect_change_q3.iloc[0]
    _too_low = int(((_r["Sale price"] > 500_000) & (_r["Error ($)"] < 0)).sum())

    _worst_lines = "\n".join(
        f"- **House {int(_w['House ID'])}** ({plain_levels['sale_condition'].get(_w['Sale type'], _w['Sale type'])}, "
        f"{_w['Living area']:,.0f} sq ft): estimate ${_w['Estimate']:,.0f}, sold for ${_w['Sale price']:,.0f}."
        for _, _w in _worst.iterrows()
    )
    answer_q3 = (
        f"**Value these houses by hand: over 4,000 sq ft, sold before they were finished, "
        f"or worth more than $500,000.** For half of all sales the estimate is within "
        f"{median_error_q3:.0%} of the price, but new houses sold before they were finished are missed by "
        f"{_sale.get('Partial', float('nan')):.0%} on average, against {_sale.get('Normal', float('nan')):.0%} for normal sales. "
        f"{_too_low} of the {int(_price.loc['Over $500k', 'n'])} houses over $500,000 were valued too low."
    )
    details_q3 = f"""
    **Largest errors:**

    {_worst_lines}

    **Price range:** below $100,000 the model is {_price.loc['Under $100k', 'pct']:.0%} off on average and mostly too high. Above $500,000 it is {_price.loc['Over $500k', 'pct']:.0%} off and too low for {_too_low} of {int(_price.loc['Over $500k', 'n'])} houses. There are few such houses to learn from.

    **Sale type:** foreclosures, family sales and linked properties are 15-16% off, normal sales {_sale.get('Normal', float('nan')):.0%}. Their price is not a market price, so the office should value them like normal sales.

    **Neighborhood:** Edwards looks worst, but almost all of it comes from the two huge unfinished houses. Old neighborhoods with cheap houses (Iowa DOT and Rail Road, Old Town, Brookside) are 10-17% off.

    **Size:** only {len(_big)} houses have more than 4,000 sq ft. The model misses every one of them by more than $75,000.
    """
    decision_q3 = f"""
    **Our decision: we keep all houses in the model.** The {len(unusual_q3)} houses over 4,000 sq ft sold for under $300,000 are real sales of unfinished houses. Removing them lowers the average error of all other houses only from ${mae_with_q3:,.0f} to ${mae_without_q3:,.0f} ({(mae_with_q3 - mae_without_q3) / mae_with_q3:.1%}). The largest change of an effect is {plain_label(_top_change.name)}: {_top_change.iloc[0]:+.1%} → {_top_change.iloc[1]:+.1%}. Instead, the valuation tool does not accept houses over 4,000 sq ft.
    *We compare the error only on the houses both models share. AIC cannot compare the two models, because they are fitted on different houses.*

    """
    return answer_q3, decision_q3, details_q3


@app.cell
def _(
    X,
    characteristic,
    dummy_sources,
    final_columns,
    final_groups,
    mo,
    plain_groups,
    plain_levels,
    plain_numbers,
    quality_columns,
    quality_words,
):
    ##
    # price estimator
    _inputs = {}
    for _g, _info in final_groups.items():
        _names = plain_levels.get(_g, {})
        _options = {_names.get(_l, _l)[:1].upper() + _names.get(_l, _l)[1:]: _l for _l in _info["levels"]}
        _start = [_k for _k, _v in _options.items() if _v == _info["reference"]][0]
        _inputs[_g] = mo.ui.dropdown(
            options=dict(sorted(_options.items())), value=_start, allow_select_none=False,
            searchable=len(_options) > 8, label=plain_groups.get(_g, _g),
        )
    for _col in [c for c in final_columns if characteristic(c) not in dummy_sources]:
        _name = plain_numbers.get(_col, (_col.replace("_", " ").capitalize(),))[0]
        _values = X[_col]
        if _col in quality_columns:
            _opts = {quality_words[int(_v)]: int(_v) for _v in sorted(_values.unique(), reverse=True)}
            _inputs[_col] = mo.ui.dropdown(options=_opts, value=quality_words[int(_values.mode()[0])],
                                           allow_select_none=False, label=_name)
        elif "year" in _col:
            _inputs[_col] = mo.ui.slider(start=int(_values.min()), stop=int(_values.max()), step=1,
                                         value=int(_values.median()), show_value=True, label=_name)
        elif _col in ("overall_quality", "overall_condition"):
            _inputs[_col] = mo.ui.slider(start=1, stop=10, step=1, value=int(_values.median()),
                                         show_value=True, label=f"{_name} (1-10)")
        else:
            _stop = 4000 if _col == "living_area" else float(_values.max())
            _unit = " (sq ft)" if _col.endswith("_area") else ""
            _inputs[_col] = mo.ui.number(start=float(_values.min()), stop=_stop, step=1,
                                         value=float(round(_values.median())), label=_name + _unit)
    tool_inputs = mo.ui.dictionary(_inputs)
    return (tool_inputs,)


@app.cell
def _(
    final_columns,
    final_groups,
    final_model,
    median_error_q3,
    mo,
    pd,
    plain_levels,
    sm,
    tool_inputs,
):
    ##
    _values = tool_inputs.value
    new_house = pd.DataFrame(0.0, index=[0], columns=final_columns)
    for _key, _value in _values.items():
        if _key in final_groups:
            if f"{_key}_{_value}" in new_house.columns:
                new_house[f"{_key}_{_value}"] = 1.0
        else:
            new_house[_key] = float(_value)
    estimate_tool = float(final_model.predict(sm.add_constant(new_house, has_constant="add")).iloc[0])

    _result = mo.hstack([
        mo.stat(value=f"${estimate_tool:,.0f}", label="Estimated price", caption="based on Ames sales, 2006-2010", bordered=True),
        mo.stat(value=f"${estimate_tool * (1 - median_error_q3):,.0f} – ${estimate_tool * (1 + median_error_q3):,.0f}",
                label="Likely range", caption=f"half of all sales were within ±{median_error_q3:.0%}", bordered=True),
    ], justify="start", gap=1)

    _notes = []
    for _g, _info in final_groups.items():
        if _values[_g] in _info["merged"]:
            _notes.append(f"{plain_levels.get(_g, {}).get(_values[_g], _values[_g])} has no effect of its own, so it is valued like {_info['reference_name']}.")
    _warn = []
    if _values.get("sale_condition", "Normal") != "Normal":
        _warn.append("This is not a normal sale. For an assessed value, choose *normal sale*.")
    if estimate_tool > 500_000:
        _warn.append("Above $500,000 the model values houses too low. Value this house by hand.")
    _parts = [_result]
    if _warn:
        _parts.append(mo.callout(mo.md(" ".join(_warn)), kind="warn"))
    if _notes:
        _parts.append(mo.callout(mo.md(" ".join(_notes)), kind="info"))
    tool_result = mo.vstack(_parts, gap=1)
    return (tool_result,)


@app.cell
def _(final_groups, mo, tool_inputs):
    ##
    _group_keys = list(final_groups)
    _other_keys = [k for k in tool_inputs.elements if k not in _group_keys]
    _half = (len(_other_keys) + 1) // 2
    tool_form = mo.hstack([
        mo.vstack([mo.md("**Location and type**")] + [tool_inputs[k] for k in _group_keys]),
        mo.vstack([mo.md("**The house**")] + [tool_inputs[k] for k in _other_keys[:_half]]),
        mo.vstack([mo.md("&nbsp;")] + [tool_inputs[k] for k in _other_keys[_half:]]),
    ], align="start", wrap=True, gap=2)
    return (tool_form,)


@app.cell
def _(
    answer_q1,
    answer_q2,
    answer_q3,
    chart_groups_q2,
    chart_house_q2,
    chart_q3,
    decision_q3,
    details_q3,
    effect_change_q3,
    group_by_q3,
    mae_final_q3,
    mo,
    residuals_q3,
    scatter_q3,
    summary_q3,
    tool_form,
    tool_result,
    view_effects_table,
    view_q1,
    view_references,
    why_q1,
    y,
):
    ##
    _header = mo.Html("""
    <div style="color:#1f4e79; margin-bottom:12px;">
      <div style="font-size:2rem; font-weight:700; line-height:1.2; color:#1f4e79;">
        Group 7 · Ames house prices: how few characteristics do we need?
      </div>
      <div style="font-size:1rem; margin-top:6px; color:#1f4e79;">
        <b>City Assessor's Office of Ames</b> · Contributors: Sana Ullah Khan, Sumitsinh Dharmendra Rahevar, Sanskriti Vijayvargiya
      </div>
    </div>
    """)

    _overview = mo.vstack([
        mo.callout(mo.md(f"### 1. How many characteristics do we need?\n\n{answer_q1}"), kind="info"),
        mo.callout(mo.md(f"### 2. What drives the price?\n\n{answer_q2}"), kind="info"),
        mo.callout(mo.md(f"### 3. Where can we not trust the model?\n\n{answer_q3}"), kind="warn"),
        mo.md(
            "**Verdict:** the small model is a good first estimate for normal sales "
            "of ordinary houses. For the houses in answer 3, an assessor should "
            "value by hand. "
            f"*Errors are measured on the {len(y):,} sales the model learned from "
            f"(average error ${mae_final_q3:,.0f}), so real errors are a bit larger. "
            "Sales are from 2006-2010, including the housing crisis, and a sale "
            "price is not an assessed value.*"
        ),
    ], gap=1)

    _tab_q1 = mo.vstack([view_q1, mo.md(why_q1)], gap=1)

    _tab_q2 = mo.vstack([
        mo.md("## What drives the price, and by how much?"),
        mo.md(answer_q2),
        mo.md("Each number compares two houses that differ only in that one characteristic. The black line is the 95% range."),
        mo.hstack([chart_house_q2, chart_groups_q2], wrap=True, align="start", gap=2),
        mo.accordion({
            "What each effect is compared with": view_references,
            "All effects as a table": view_effects_table,
        }),
    ], gap=1.5)

    _tab_q3 = mo.vstack([
        mo.md("## Where can we not trust the model?"),
        mo.md(answer_q3),
        group_by_q3,
        chart_q3,
        mo.accordion({
            "What the errors mean": mo.md(details_q3),
            "Unusual houses: keep or remove?": mo.vstack([
                mo.md(decision_q3),
                mo.ui.table(effect_change_q3.head(8).round(3), selection=None),
            ]),
            "Every house: estimate against sale price": scatter_q3,
            "Largest errors as a table": mo.ui.table(
                residuals_q3.reindex(residuals_q3["Deviance residual"].abs().sort_values(ascending=False).index)
                .head(10).round(2).drop(columns=["Price range"]),
                selection=None,
            ),
            "Errors by group as a table": mo.ui.table(summary_q3.round(3), selection=None),
        }),
    ], gap=1.5)

    _tab_tool = mo.vstack([
        mo.md("## Price estimator\nEnter the house. The start values describe a typical Ames house: change what is different."),
        tool_result,
        tool_form,
        mo.md("*Only for houses up to 4,000 sq ft of living area. The estimate is a 2006-2010 sale price, not an assessed value.*"),
    ], gap=1.5)

    mo.vstack([
        _header,
        mo.ui.tabs({
            "Summary": _overview,
            "Fewer characteristics": _tab_q1,
            "What sets the price": _tab_q2,
            "Limits of the model": _tab_q3,
            "Price estimator": _tab_tool,
        }),
    ])


if __name__ == "__main__":
    app.run()
