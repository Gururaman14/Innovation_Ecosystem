# PANEL DEPENDENCE STRUCTURE AUDIT
## Layer B Product Entry Evaluation Sample (2019–2024 Holdout)

**Directory:** `results/final_evidence_verification/bootstrap_dependence_audit/`  
**Evaluation Sample:** $N = 1713$, Entry Events = $76$ (Prevalence = 4.437%)  
**Chronological Window:** 2019 to 2024 (6 calendar years)  
**Authoritative Source File:** `results/week6/final/improvement/xgboost_b7/b7_predictions.csv`  

---

## 1. Multi-Dimensional Panel Structure

The test evaluation set used to evaluate Models B2, B4, B6, and B7 is not an independent cross-section. It is a multi-dimensional panel structured along four potential axes of dependence:

```
[Observation Unit]: Country-Product-Year (c, p, t)
      |-- Axis 1: Country Dimension (c)               -> 18 National Innovation Systems
      |-- Axis 2: High-Tech Product Dimension (p)     -> 24 HS4 Product Classes
      |-- Axis 3: Country-Product Trajectory (c x p)  -> 327 Temporal Trajectories (1-6 years)
      `-- Axis 4: Temporal Calendar Year (t)          -> 6 Evaluation Years (2019-2024)
```

### Cardinality Summary

| Dimension | Identifier Column | Unique Units | Min Obs / Unit | Max Obs / Unit | Mean Obs / Unit | Median Obs |
|:---|:---|:---:|:---:|:---:|:---:|:---:|
| **Country** | `country` | **18** | 43 (MYS) | 138 (POL) | 95.17 | 94.0 |
| **Product** | `product_code` | **24** | 34 | 84 | 71.38 | 71.5 |
| **Trajectory (c x p)** | `country_product` | **327** | 1 | 6 | 5.24 | 6.0 |
| **Year** | `year` | **6** | 253 (2023) | 312 (2020) | 285.50 | 293.0 |

---

## 2. Event Distribution & Cluster Imbalance

A critical econometric consideration in rare-event panel validation ($E = 76$ total events across $1713$ rows) is the spatial and sectoral concentration of events.

### 2.1 Country-Level Event Concentration

| Country | Observations | Entry Events | Observed Event Rate (%) | Cumulative Event Share (%) |
|:---|:---:|:---:|:---:|:---:|
| **ISR** | 77 | 14 | 18.18% | 18.42% |
| **JPN** | 60 | 8 | 13.33% | 28.95% |
| **NLD** | 113 | 8 | 7.08% | 39.47% |
| **CZE** | 109 | 7 | 6.42% | 48.68% |
| **CHN** | 85 | 6 | 7.06% | 56.58% |
| **KOR** | 93 | 5 | 5.38% | 63.16% |
| **MYS** | 43 | 5 | 11.63% | 69.74% |
| **GBR** | 101 | 4 | 3.96% | 75.00% |
| **SGP** | 81 | 4 | 4.94% | 80.26% |
| **DEU** | 58 | 4 | 6.90% | 85.53% |
| **IRL** | 108 | 4 | 3.70% | 90.79% |
| **USA** | 94 | 2 | 2.13% | 93.42% |
| **POL** | 138 | 2 | 1.45% | 96.05% |
| **TUR** | 135 | 2 | 1.48% | 98.68% |
| **MEX** | 91 | 1 | 1.10% | 100.00% |
| **BRA** | 135 | 0 | 0.00% | 100.00% |
| **FRA** | 102 | 0 | 0.00% | 100.00% |
| **IND** | 90 | 0 | 0.00% | 100.00% |

> [!WARNING]
> **Extreme Country Imbalance ($G = 18$):**
> 1. Just **one country (Israel)** accounts for **18.4% of all test events** (14 of 76).
> 2. The top 5 economies account for **56.6% of all test events**.
> 3. **Three countries (Brazil, France, India) have zero events** in the entire 2019-2024 test window.
> 4. In a pure country-level cluster bootstrap with $G=18$, sampling with replacement carries severe finite-sample risks: any bootstrap draw that randomly omits Israel or samples Brazil/France/India multiple times experiences extreme volatility in sample size and event rate.

### 2.2 Sectoral (Product-Level) Event Concentration

- **Total HS4 Products in Evaluation Set:** 24 products.
- **Obs per Product:** Mean = 71.38 (range 34 to 84).
- **Events per Product:** Mean = 3.17 (range 0 to 8).
- **Zero-Event Products:** Only 1 product has zero entries across all 18 countries over 2019-2024.
- **Positive-Event Products:** 23 out of 24 products experience at least 1 entry event.

### 2.3 Country-Product Trajectory Distribution ($G = 327$)

- **Total Trajectories:** 327 active at-risk dyads.
- **Temporal Depth:** 238 trajectories (72.8%) have all 6 years (2019-2024); mean length is 5.24 years.
- **Zero-Event Trajectories:** 275 trajectories (84.1%) never experience entry during 2019-2024.
- **Single-Event Trajectories:** 30 trajectories (9.2%) experience exactly 1 entry.
- **Multi-Event Trajectories:** 22 trajectories (6.7%) experience multiple entry events (re-entry or consecutive entry dynamics).

---

## 3. Four Potential Mechanisms of Statistical Dependence

1. **Within-Country Serial Correlation:**
   - National economic shocks, currency fluctuations, macroeconomic cycles, and institutional changes affect all products within country $c$ simultaneously.
   - Observations for country $c$ in year $t$ and $t+1$ share common macro variables (GDP, R&D intensity, trade openness).
2. **Within-Trajectory Autocorrelation ($c \times p$):**
   - The capability density of product $p$ in country $c$ is a persistent structural metric. A country near the technological boundary for product $p$ in 2019 will remain near that boundary in 2020 and 2021.
   - Entry attempts in one year may lead to persistence or reversal in the subsequent year.
3. **Cross-Country Product Shocks ($p$):**
   - Global demand surges (e.g. semiconductor shortages, EV battery demand, medical equipment during COVID-19) increase entry probabilities for product $p$ simultaneously across all 18 countries.
4. **Calendar Year Shocks ($t$):**
   - The 2020 global trade contraction and post-pandemic supply chain restructuring induced cross-sectional correlation across all observations in specific years.

---

## 4. Methodological Assessment of Resampling Designs

### 4.1 Country-Product Trajectory Cluster Bootstrap (RECOMMENDED PRIMARY)
- **Cluster Unit:** Country-product trajectory ($c \times p$, $G = 327$ clusters).
- **Justification:**
  - $G = 327$ clusters far exceeds the minimum asymptotic requirement ($G \ge 30-50$) established by Cameron, Gelbach, and Miller (2008).
  - Resampling entire trajectories preserves all within-dyad temporal persistence, autocorrelated density paths, and multi-year entry dynamics.
  - Zero degenerate samples ($2,000 / 2,000$ valid replications).

### 4.2 Country-Level Cluster Bootstrap (USE AS SENSITIVITY CHECK WITH DISCLOSED LIMITATIONS)
- **Cluster Unit:** Country ($G = 18$ clusters).
- **Limitations:**
  - $G = 18$ is far below the threshold for reliable cluster inference.
  - As established by MacKinnon and Webb (2017) and Cameron and Miller (2015), cluster bootstrap with $G < 30$ and highly unequal cluster sizes/events suffers from finite-sample downward bias in cluster-robust standard errors and excessive variance in bootstrap distributions.
  - Israel accounts for nearly 20% of events while 3 nations have 0 events.

### 4.3 Two-Way Cameron-Gelbach-Miller (CGM) Synthesis
- **Structure:** Multiway combination of country ($G=18$) and product ($G=24$) clusters via the CGM variance decomposition:
  $$\text{Var}_{\text{2way}} = \max\left(0, \text{Var}_C + \text{Var}_P - \text{Var}_{CP}\right)$$
- **Provides an upper-bound check** on joint macroeconomic and sectoral dependence.
