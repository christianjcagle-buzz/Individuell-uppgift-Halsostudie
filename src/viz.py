import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from math import sqrt
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.multitest import multipletests
from src import metrics as m

def fördelning_bp(df: pd.DataFrame):
    """"
    Plottar histogram av systolic blodtryck
    """
    fig, ax = plt.subplots()
    ax.hist(df["systolic_bp"].dropna(), bins=10)
    ax.set_title("Fördelning av systolic blodtryck")
    ax.set_xlabel("Systolic blodtryck")
    ax.set_ylabel("Antal")
    ax.grid(True, axis = "y")
    plt.tight_layout()

def vikt_per_kön(df: pd.DataFrame):
    """
    Plottar violinplot av vikt per kön
    """
    fig, ax = plt.subplots()
    ax.violinplot([df.loc[df.sex == "F", "weight"], df.loc[df.sex == "M", "weight"]], showmeans=True, showmedians=True)
    ax.set_title("Violinplot av vikt per kön")
    ax.set_xlabel("Kön")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Kvinnor", "Män"])
    ax.set_ylabel("Vikt")
    plt.tight_layout()

def antal_rökare(df: pd.DataFrame):
    """
    Plottar antal icke-rökare och rökare
    """
    fig, ax = plt.subplots()
    ax.bar(m.count_of_smokers(df)["smoker"], m.count_of_smokers(df)["antal"])
    ax.set_title("Antal icke-rökare/rökare")
    ax.set_xlabel("Rökningstatus")
    ax.set_ylabel("Antal")
    ax.grid(True, axis = "y")
    plt.tight_layout()

def bp_mot_ålder(df: pd.DataFrame):
    """
    Plottar spriddningsdiagram av systolic blodtryck mot ålder
    """
    fig, ax = plt.subplots()
    ax.scatter(df["age"], df["systolic_bp"])
    ax.set_title("Systolic blodtryck mot ålder")
    ax.set_xlabel("Ålder")
    ax.set_ylabel("Systolic blodtryck")
    plt.tight_layout()