"""Regenerate macros.tex from the three analysis JSONs (production values)."""
import json
a = json.load(open("results/analysis.json"))
m = json.load(open("results/analysis_multi.json"))
s = json.load(open("results/analysis_sweep.json"))
t = lambda x, d=3: f"{x:.{d}f}"
mac = {
 "MTnM": str(a["n_m"]), "MTnSeeds": str(a["n_seeds"]), "MTnTrain": "20{,}000",
 "MTeps": "0.20", "MTrmin": "0.05", "MTrmax": "80",
 "MTmMin": "0.050", "MTmMax": "1.55",
 "MTHoneMedErr": t(a["h1_median_err"]*100,1), "MTHoneMaxErr": t(a["h1_max_err"]*100,1),
 "MTslope": t(a["h2_slope_mean"]), "MTslopeSD": t(a["h2_slope_sd"]),
 "MTrTwoMin": t(a["h2_r2_min"],4),
 "MTcMean": t(a["c_mean"]), "MTcSD": t(a["c_sd"]),
 "MTslopeEpsLo": t(a["robustness"]["0.10"]["slope_mean"]),
 "MTslopeEpsHi": t(a["robustness"]["0.30"]["slope_mean"]),
 "MTcycMaxErr": t(a["h3_cycle_max_err"]*100,1),
 "MTnAC": str(a["n_ac"]),
 "MTDfracBelow": t(a["d1_frac_max"]*100,1), "MTDmedErr": t(a["d1_med_err"]*100,1),
 "MTDcycFrac": t(a["d2_frac_min"]*100,1),
 "MTMslope": t(m["m1_slope_mean"]), "MTMslopeSD": t(m["m1_slope_sd"]),
 "MTMrTwoMin": t(m["m1_r2_min"],3), "MTMsSlope": t(m["m2_slope_mean"]),
 "MTMsSlopeSD": t(m["m2_slope_sd"]), "MTMcMean": t(m["m3_c_mean"]),
 "MTMcSD": t(m["m3_c_sd"]), "MTMrelDev": t(m["m3_rel_dev"]*100,1),
 "MTMmedErr": t(m["m0_med"]*100,1), "MTMnWin": "6", "MTMdHi": "15", "MTMdminSep": "40",
 "MTSbayesDev": t(s["s4_max_dev"]*100,1), "MTSbayesSlope": t(s["s4b_slope"],4),
 "MTSbayesRTwo": t(s["s4b_r2"],4), "MTSbayesC": t(s["bayes_c"]),
 "MTSspread": t(s["s1_max_spread"],2),
 "MTSnLearners": str(len(s["s1_learners_present"])),
 "MTSnSweep": str(s["n_sweep"]),
 "MTSntrainDev": t(s["s2"]["max_dev"]*100,1),
 "MTScThA": t(s["s5_c_theory"]["0.10"]), "MTScThC": t(s["s5_c_theory"]["0.30"]),
 "MTScMsA": t(s["s5_c_measured"]["0.10"]), "MTScMsC": t(s["s5_c_measured"]["0.30"]),
 "MTScDevA": t(s["s5_rel_dev"]["0.10"]*100,1), "MTScDevC": t(s["s5_rel_dev"]["0.30"]*100,1),
 "MTSnBelow": str(sum(s["s2b_below"])), "MTSnBelowTot": str(len(s["s2b_below"])),
}
json.dump(mac, open("results/macros.json","w"), indent=1)
with open("results/macros.tex","w") as f:
    for k,v in mac.items(): f.write(f"\\providecommand{{\\{k}}}{{{v}}}\n")
print(f"{len(mac)} macros regenerated from production analysis")
