import json
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional, Union
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, cophenet

from config import LAYER_A_PANEL, TRAJECTORIES_DIR


def _build_trajectory_frame_and_tensor(df: Optional[pd.DataFrame] = None, repository: Optional[Any] = None, filepath: Optional[Union[str, Path]] = None) -> Tuple[pd.DataFrame, np.ndarray, List[str], List[int]]:
    if df is not None:
        if isinstance(df, (str, Path)):
            df_a = pd.read_csv(df)
        else:
            df_a = df.copy()
    elif repository is not None:
        if hasattr(type(repository), "get_layer_a_gravity_panel"):
            df_a = repository.get_layer_a_gravity_panel()
        else:
            df_a = repository.get_gravity_panel()
    elif filepath is not None:
        df_a = pd.read_csv(filepath)
    else:
        df_a = pd.read_csv(LAYER_A_PANEL)
    countries = sorted(df_a['country'].unique())
    years = sorted(df_a['year'].unique())

    traj_records = []

    for c in countries:
        sub_c = df_a[df_a['country'] == c]

        for yr in years:
            sub_cy = sub_c[sub_c['year'] == yr]

            mean_dens = (
                float(sub_cy['lagged_density'].mean())
                if not sub_cy['lagged_density'].isna().all()
                else np.nan
            )

            rd_val = (
                float(sub_cy['rd_expenditure_lag2'].iloc[0])
                if len(sub_cy) > 0 and
                not pd.isna(sub_cy['rd_expenditure_lag2'].iloc[0])
                else np.nan
            )

            active_prods = int(
                (sub_cy['export_value_usd'] > 1000000.0).sum()
            )

            traj_records.append({
                'country': c,
                'year': yr,
                'mean_density': mean_dens,
                'rd_intensity': rd_val,
                'active_products': active_prods
            })

    df_traj = (
        pd.DataFrame(traj_records)
        .sort_values(by=['country', 'year'])
        .reset_index(drop=True)
    )

    for col in ['mean_density', 'rd_intensity', 'active_products']:
        df_traj[col] = df_traj.groupby('country')[col].transform(
            lambda s: s.ffill().bfill()
        )

    norm_cols = ['mean_density', 'rd_intensity', 'active_products']

    for col in norm_cols:
        mean_val = df_traj[col].mean()
        std_val = df_traj[col].std()
        df_traj[f'{col}_norm'] = (
            df_traj[col] - mean_val
        ) / (std_val if std_val > 0 else 1.0)

    T = len(years)
    D = len(norm_cols)
    N = len(countries)

    tensor = np.zeros((N, T, D))

    for i, c in enumerate(countries):
        sub = df_traj[df_traj['country'] == c].sort_values(by='year')

        for d, col in enumerate(norm_cols):
            tensor[i, :, d] = sub[f'{col}_norm'].values

    return df_traj, tensor, countries, years

def build_trajectory_tensor(df: Optional[pd.DataFrame] = None, repository: Optional[Any] = None, filepath: Optional[Union[str, Path]] = None) -> Tuple[np.ndarray, List[str], List[int]]:
    _, tensor, countries, years = _build_trajectory_frame_and_tensor(df=df, repository=repository, filepath=filepath)
    return tensor, countries, years

def compute_multivariate_dtw(x: np.ndarray, y: np.ndarray, window: int = 3) -> float:
    T_x, D_x = x.shape
    T_y, D_y = y.shape

    cost = np.full((T_x + 1, T_y + 1), np.inf)
    cost[0, 0] = 0.0

    for i in range(1, T_x + 1):
        for j in range(
            max(1, i - window),
            min(T_y + 1, i + window + 1)
        ):
            dist = np.sqrt(
                np.sum((x[i - 1] - y[j - 1]) ** 2)
            )

            cost[i, j] = dist + min(
                cost[i - 1, j],
                cost[i, j - 1],
                cost[i - 1, j - 1]
            )

    return float(cost[T_x, T_y])

def compute_dtw_distance_matrix(tensor: np.ndarray, countries: List[str], window: int = 3, write_output: bool = False, output_dir: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    N = len(countries)
    dist_mat = np.zeros((N, N))

    for i in range(N):
        for j in range(i + 1, N):
            d_val = compute_multivariate_dtw(
                tensor[i], tensor[j], window=window
            )

            dist_mat[i, j] = d_val
            dist_mat[j, i] = d_val

    df_dist = pd.DataFrame(
        dist_mat,
        index=countries,
        columns=countries
    )

    if write_output:
        target_dir = Path(output_dir) if output_dir is not None else TRAJECTORIES_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        df_dist.to_csv(target_dir / "dtw_distance_matrix.csv")

    return df_dist

def find_exact_pam_medoids(df_dist: pd.DataFrame, k: int = 3) -> Dict[str, Any]:
    countries = list(df_dist.index)
    dist_mat = df_dist.values
    N = len(countries)

    best_loss = np.inf
    best_medoids = None

    for med_indices in combinations(range(N), k):
        loss = 0.0

        for i in range(N):
            loss += min(
                dist_mat[i, m] for m in med_indices
            )

        if loss < best_loss:
            best_loss = loss
            best_medoids = med_indices

    medoid_countries = [
        countries[m] for m in best_medoids
    ]

    assignments = {}

    for i, c in enumerate(countries):
        distances = [
            dist_mat[i, m] for m in best_medoids
        ]

        nearest_idx = int(np.argmin(distances))
        assignments[c] = nearest_idx + 1

    return {"best_medoids": medoid_countries, "best_loss": round(float(best_loss), 4), "assignments": assignments}

def evaluate_dtw_clustering(df: Optional[pd.DataFrame] = None, repository: Optional[Any] = None, filepath: Optional[Union[str, Path]] = None, write_output: bool = False, output_dir: Optional[Union[str, Path]] = None, persist_db: bool = False, run_id: Optional[str] = None) -> Dict[str, Any]:
    df_traj, tensor, countries, years = _build_trajectory_frame_and_tensor(df=df, repository=repository, filepath=filepath)

    df_dist = compute_dtw_distance_matrix(
        tensor,
        countries,
        window=3,
        write_output=write_output,
        output_dir=output_dir,
    )

    condensed_dist = squareform(df_dist.values)
    linkage_avg = linkage(condensed_dist, method='average')
    coph_corr, _ = cophenet(linkage_avg, condensed_dist)
    pam_res = find_exact_pam_medoids(df_dist, k=3)
    coph_val = round(float(coph_corr), 4)

    if persist_db and repository is not None:
        dist_long_rows = [
            {"country_i": c_i, "country_j": c_j, "dtw_distance": float(df_dist.loc[c_i, c_j]), "window_size": 3}
            for c_i in countries
            for c_j in countries
        ]
        medoids_set = set(pam_res["best_medoids"])
        medoids_json = json.dumps(list(pam_res["best_medoids"]))
        cluster_rows = [
            {
                "country": c,
                "cluster_id": int(pam_res["assignments"][c]),
                "is_medoid": 1 if c in medoids_set else 0,
                "cophenetic_correlation": float(coph_val),
                "pam_loss": float(pam_res["best_loss"]),
                "pam_medoids_json": medoids_json,
            }
            for c in countries
        ]
        src_meta = repository.get_dataset_metadata("layer_a_gravity_panel") if hasattr(type(repository), "get_dataset_metadata") else None
        repository.save_analytics_bundle(
            stage_name="dtw_trajectory",
            model_family="multivariate_dtw_pam",
            tables={
                "dtw_trajectory_features": df_traj,
                "dtw_pairwise_distances": pd.DataFrame(dist_long_rows),
                "dtw_run_clusters": pd.DataFrame(cluster_rows),
            },
            run_id=run_id,
            source_dataset_id="layer_a_gravity_panel",
            source_version_id=src_meta.get("version_id") if isinstance(src_meta, dict) else None,
            source_checksum=src_meta.get("output_checksum") if isinstance(src_meta, dict) else None,
            config={"window": 3, "linkage": "average", "pam_k": 3},
            metrics={"cophenetic_correlation": coph_val, "pam_loss": float(pam_res["best_loss"]), "country_count": len(countries)},
        )

    return {
        "cophenetic_correlation": coph_val,
        "pam_medoids": pam_res["best_medoids"],
        "pam_loss": pam_res["best_loss"],
        "cluster_assignments": pam_res["assignments"]
    }
