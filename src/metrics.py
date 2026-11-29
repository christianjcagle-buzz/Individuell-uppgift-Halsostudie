import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from math import sqrt
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import LinearRegression

def import_data(file_path: str) -> pd.DataFrame:
    """
    Importerar data från en CSV-fil och returnerar en DataFrame.
    """
    return pd.read_csv(file_path)

def numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returnerar en DataFrame med endast särskilda numeriska kolumner.
    """
    return df[["age","height","weight","systolic_bp","cholesterol"]]

def base_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returnerar grundläggande statistik för en DataFrame.
    """
    return pd.DataFrame({
        'mean': df.mean(),
        'median': df.median(),
        'min': df.min(),
        'max': df.max()
    })

def count_of_smokers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Returnerar en DataFrame med antalet rökare och icke-rökare.
    """
    return (
        df.groupby("smoker", dropna=False)["id"]
        .nunique()
        .sort_values(ascending=False)
        .reset_index(name="antal")
    )

def andel_sjuk(df: pd.DataFrame) -> float:
    """
    Returnerar andelen sjuka i procent.
    """
    return sum(df["disease"]) / df["disease"].count() * 100

def sjuk_sim(n_sim: int = 1_000, true_p_sjuk: float = 0.05875) -> pd.DataFrame:
    """
    Simulerar sjukdomsstatus för n_sim personer baserat på en given sannolikhet för sjukdom.
    """
    np.random.seed(61)
    simulation = np.random.binomial(n=1, p=true_p_sjuk, size=n_sim)
    return pd.DataFrame({"disease": simulation})

def ci_mean_normal(x, confidence: float = 0.95):
    """
    Beräknar konfidensintervall för medelvärdet av en given array x baserat på normalfördelning. 
    Returnerar nedre gräns, övre gräns, medelvärde, standardavvikelse och antal observationer.
    """

    x = np.asarray(x, dtype=float)
    mean_x = float(np.mean(x))
    s = float(np.std(x, ddof=1))
    n = len(x)

    z_critical = 1.96
    half_width = z_critical * s / sqrt(n)
    lo, hi = mean_x - half_width, mean_x + half_width
    return lo, hi, mean_x, s, n

def ci_mean_bootstrap(x, B: int = 5000, confidence: float = 0.95):
    """
    Beräknar konfidensintervall för medelvärdet av en given array x baserat på bootstrap-metod.
    Returnerar nedre gräns, övre gräns och medelvärde.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    boot_means = np.empty(B)
    for b in range(B):
        boot_sample = np.random.choice(x, size=n, replace=True)
        boot_means[b] = np.mean(boot_sample)

    alpha = (1 - confidence) / 2
    lo, hi = np.percentile(boot_means, [100*alpha, 100*(1-alpha)])
    return float(lo), float(hi), float(np.mean(x))

def smoker_bp_test(df: pd.DataFrame):
    """
    Beräknar p-värdet för hypotesen att rökare har högre systoliskt blodtryck än icke-rökare.
    """
    no = df.loc[df.smoker == "No", "systolic_bp"].values
    yes = df.loc[df.smoker == "Yes", "systolic_bp"].values
    t_stat_w, p_val_w = stats.ttest_ind(no, yes, equal_var=False, alternative="less")
    return p_val_w

def linear_regression_bp_ålder(df: pd.DataFrame):
    """
    Gör en linjär regression av systoliskt blodtryck mot ålder, returnerar intercept,
    slope och R^2-värde.
    """
    x_2d = df[["age"]].values
    y_1d = df["systolic_bp"].values

    linreg = LinearRegression()
    linreg.fit(x_2d, y_1d)

    sk_intercept = float(linreg.intercept_)
    sk_slope = float(linreg.coef_[0])
    sk_r2 = float(linreg.score(x_2d, y_1d))

    print(f""" 
    --- Linjär regression av systolic blodtryck och ålder ---
        Intercept = {sk_intercept:.2f}
        Slope = {sk_slope:.2f}
        R^2 = {sk_r2:.3f}
    """)
    