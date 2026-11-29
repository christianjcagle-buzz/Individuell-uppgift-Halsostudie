from src import metrics as m
from src import viz as v

class HealthAnalyzer:
    """
    En klass som analyserar hälsodata och tillhandahåller olika statistiska mått och 
    visualiseringar.
    """
    def __init__(self, data):
        self.data = data.copy()

    def data_stats(self):
        numeric_data = m.numeric_df(self.data)
        return m.base_stats(numeric_data)

    def smoker_stats(self):
        return f"Antalet rökare: {m.count_of_smokers(self.data)}"

    def sjuk_andel(self):
        return m.andel_sjuk(self.data)

    def sim_sjuk_andel(self, n_sim: int = 1_000):
        return f"Andelen sjuka av {n_sim} simulerade personer: {m.andel_sjuk(m.sjuk_sim(n_sim=n_sim, true_p_sjuk= float(self.sjuk_andel() / 100)))}%"

    def ci_normal_bp(self, confidence: float = 0.95):
        return f"{confidence * 100}% CI: {(m.ci_mean_normal(self.data["systolic_bp"], confidence=confidence))[0:2]}"

    def smoker_bp_p_värde(self):
        return f"P-värde: {m.smoker_bp_test(self.data):.3f}"

    def grafer(self):
        v.fördelning_bp(self.data)
        v.vikt_per_kön(self.data)
        v.antal_rökare(self.data)
        v.bp_mot_ålder(self.data)

    def lin_reg_bp_ålder(self):
        return m.linear_regression_bp_ålder(self.data)