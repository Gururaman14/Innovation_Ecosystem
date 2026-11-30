from typing import Dict, Any, Tuple, List
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, cophenet

from config import LAYER_A_PANEL, TRAJECTORIES_DIR


def build_trajectory_tensor(filepath=LAYER_A_PANEL) -> Tuple[np.ndarray, List[str], List[int]]:
    df_a = pd.read_csv(filepath)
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

    return tensor, countries, years


def compute_multivariate_dtw(
    x: np.ndarray,
    y: np.ndarray,
    window: int = 3
) -> float:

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


def compute_dtw_distance_matrix(
    tensor: np.ndarray,
    countries: List[str],
    window: int = 3
) -> pd.DataFrame:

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

    df_dist.to_csv(
        TRAJECTORIES_DIR / "dtw_distance_matrix.csv"
    )

    return df_dist


def find_exact_pam_medoids(
    df_dist: pd.DataFrame,
    k: int = 3
) -> Dict[str, Any]:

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

    return {
        "best_medoids": medoid_countries,
        "best_loss": round(float(best_loss), 4),
        "assignments": assignments
    }


def evaluate_dtw_clustering() -> Dict[str, Any]:

    tensor, countries, years = build_trajectory_tensor()

    df_dist = compute_dtw_distance_matrix(
        tensor, countries, window=3
    )

    condensed_dist = squareform(df_dist.values)
    linkage_avg = linkage(condensed_dist, method='average')

    coph_corr, _ = cophenet(
        linkage_avg, condensed_dist
    )

    pam_res = find_exact_pam_medoids(
        df_dist, k=3
    )

    return {
        "cophenetic_correlation": round(float(coph_corr), 4),
        "pam_medoids": pam_res["best_medoids"],
        "pam_loss": pam_res["best_loss"],
        "cluster_assignments": pam_res["assignments"]
    }