"""Generate publication-style aggregate SVG figures from a summary JSON."""
import argparse
import json
from html import escape
from pathlib import Path

NAVY = "#10243a"
MUTED = "#536d83"
TEAL = "#087f8c"
BLUE = "#3578b8"
AMBER = "#ba7821"
PALE = "#e9f0f5"
WHITE = "#ffffff"
LABELS = {"Both": "Comorbidity", "ME/CFS": "ME/CFS", "Depression": "Depression"}
FEATURE_NAMES = {"brain_fog_level": "Brain fog", "sleep_quality_index": "Sleep quality",
                 "work_status": "Work status", "stress_level": "Stress level",
                 "social_activity_level": "Social activity", "exercise_frequency": "Exercise frequency",
                 "physical_pain_score": "Physical pain", "pem_duration_hours": "PEM duration",
                 "hours_of_sleep_per_night": "Sleep duration", "depression_phq9_score": "PHQ-9",
                 "fatigue_severity_scale_score": "Fatigue severity",
                 "meditation_or_mindfulness": "Mindfulness"}


class Figure:
    def __init__(self, w, h, title, subtitle):
        self.w, self.h = w, h
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
                      f'<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>',
                      f'<rect width="{w}" height="{h}" fill="{WHITE}"/>',
                      f'<rect width="{w}" height="8" fill="{TEAL}"/>']
        self.text(40, 53, title, 30, NAVY, "700")
        self.text(40, 82, subtitle, 16, MUTED)

    def text(self, x, y, s, size=17, fill=NAVY, weight="400", anchor="start"):
        self.items.append(f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" '
                          f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
                          f'text-anchor="{anchor}">{escape(str(s))}</text>')

    def rect(self, x, y, w, h, color, radius=0):
        self.items.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
                          f'rx="{radius}" fill="{color}"/>')

    def line(self, x1, y1, x2, y2, color=PALE, width=1):
        self.items.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                          f'stroke="{color}" stroke-width="{width}"/>')

    def finish(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.items+["</svg>"])+"\n", encoding="utf-8")


def profile(s, path):
    a = s["audit"]
    rows = a["n_rows"]
    f = Figure(1000, 600, "Biomedical data quality profile",
               f"{rows:,} observations  |  {a['n_predictors']} predictors  |  Three recorded labels")
    f.text(40, 126, "Recorded label distribution", 21, NAVY, "700")
    f.text(40, 151, "Counts and share of all observations", 15, MUTED)
    for k,(label,count) in enumerate(sorted(a["class_counts"].items(), key=lambda x:-x[1])):
        y = 192 + k*71
        f.text(40,y,LABELS[label],17,NAVY,"600")
        f.rect(40,y+10,340,18,PALE,4)
        f.rect(40,y+10,340*count/rows,18,TEAL if label!="Both" else AMBER,4)
        f.text(390,y+25,f"{count} ({count/rows:.1%})",16,NAVY)
    f.line(40, 390, 465, 390)
    points = [
        (f"{a['missing_predictor_cells']}", "missing predictor cells"),
        (f"{a['predictors_with_missingness']}/{a['n_predictors']}", "predictors with missing values"),
        (f"{a['duplicate_feature_records']}", "exact duplicate feature records"),
    ]
    for i,(v,l) in enumerate(points):
        y=430+i*47
        f.text(40,y,v,23,TEAL,"700")
        f.text(116,y,l,15,MUTED)
    f.line(490, 120, 490, 550)
    f.text(520,126,"Missingness by predictor",21,NAVY,"700")
    f.text(520,151,"Percentage of observations; nonzero fields only",15,MUTED)
    miss = sorted(((c,n) for c,n in a["missing_counts"].items() if n and c!="diagnosis"),key=lambda x:-x[1])
    scale=max(0.06,max((n/rows for _,n in miss),default=0.0))
    for i,(c,n) in enumerate(miss):
        y=184+i*29
        f.text(520,y+12,FEATURE_NAMES.get(c,c.replace("_"," ")),14,NAVY)
        f.rect(690,y,210,13,PALE,3)
        f.rect(690,y,210*(n/rows)/scale,13,BLUE,3)
        f.text(955,y+12,f"{n/rows:.1%}",14,NAVY,anchor="end")
    f.text(40,580,"Aggregate descriptive audit; provenance and clinical validity are not established.",13,MUTED)
    f.finish(path)


def comparison(s,path):
    f=Figure(1000,440,"Training-only model comparison",
             "Five-fold stratified cross-validation | Best configuration per model family | Macro F1")
    values=s["cv_comparison"]
    chosen=s["selected_model"]["config"]["family"]
    left,right=285,810
    for i in range(6):
        x=left+(right-left)*i/5
        f.line(x,123,x,380,PALE,1)
        f.text(x,405,f"{i/5:.1f}",14,MUTED,anchor="middle")
    for i,v in enumerate(values):
        y=152+i*62
        family=v["config"]["family"]
        score,sd=v["cv_macro_f1_mean"],v["cv_macro_f1_sd"]
        f.text(40,y+16,family,17,NAVY,"700" if family==chosen else "400")
        f.rect(left,y,(right-left)*score,25,TEAL if family==chosen else BLUE,4)
        lo=left+(right-left)*max(0,score-sd)
        hi=left+(right-left)*min(1,score+sd)
        f.line(lo,y+12,hi,y+12,NAVY,2)
        f.line(lo,y+6,lo,y+18,NAVY,2)
        f.line(hi,y+6,hi,y+18,NAVY,2)
        f.text(955,y+17,f"{score:.3f} ± {sd:.3f}",15,NAVY,"600",anchor="end")
    f.text(40,425,"Bars: mean macro F1; whiskers: ±1 fold SD, not confidence intervals. Selected model is teal.",13,MUTED)
    f.finish(path)


def confusion(s,path,reduced=False):
    m=(s["sensitivity_analysis"] if reduced else s)["holdout_metrics"]
    cm=m["confusion_matrix"]
    f=Figure(1000,580,"Sensitivity holdout: classification errors" if reduced else "Full-feature holdout: classification errors",
             f"{s['protocol']['holdout_size']} observations | Rows: recorded labels | Columns: predicted labels")
    classes=s["class_order"]
    x0,y0,cell=245,165,120
    for i,c in enumerate(classes):
        f.text(x0+i*cell+cell/2,y0-20,LABELS[c],15,NAVY,"600",anchor="middle")
        f.text(x0-15,y0+i*cell+cell/2+4,LABELS[c],16,NAVY,"600",anchor="end")
    for i,row in enumerate(cm):
        for j,n in enumerate(row):
            pct=n/sum(row)
            # Strong visual contrast for diagonal and large row percentages.
            color=("#d5e8ee" if pct<.2 else "#90c4cd" if pct<.5 else "#418d9c" if pct<.75 else "#096a78")
            color_text=WHITE if pct>=.5 else NAVY
            f.rect(x0+j*cell+2,y0+i*cell+2,cell-4,cell-4,color,7)
            f.text(x0+j*cell+cell/2,y0+i*cell+50,n,32,color_text,"700",anchor="middle")
            f.text(x0+j*cell+cell/2,y0+i*cell+79,f"{pct:.1%}",16,color_text,anchor="middle")
    f.text(670,151,"Holdout summary",21,NAVY,"700")
    for i,(label,value) in enumerate([("Accuracy",m["accuracy"]),("Macro F1",m["macro_f1"]),
                                      ("Macro recall",m["macro_recall"]),
                                      ("Macro ROC AUC",m["macro_ovr_auc"])]):
        y=210+i*70
        f.text(670,y,label,16,MUTED)
        f.text(948,y,f"{value:.3f}",25,TEAL,"700",anchor="end")
    f.text(40,555,"Row-normalized percentages; exploratory same-holdout sensitivity, not clinical validation." if reduced
           else "Rows sum to 100%; perfect separation may reflect label-definition overlap, not clinical validity.",13,MUTED)
    f.finish(path)


def class_performance(s,path):
    m=s["sensitivity_analysis"]["holdout_metrics"]
    f=Figure(1000,430,"Reduced-feature class performance",
             "Post-hoc sensitivity | Precision and recall are separated to surface comorbidity errors")
    left,right=240,840
    f.rect(40,112,18,14,BLUE,3);f.text(65,124,"Precision",15,MUTED)
    f.rect(165,112,18,14,TEAL,3);f.text(190,124,"Recall",15,MUTED)
    for i in range(6):
        x=left+(right-left)*i/5
        f.line(x,145,x,365,PALE)
        f.text(x,385,f"{i/5:.0%}",14,MUTED,anchor="middle")
    for i,c in enumerate(s["class_order"]):
        q=m["by_class"][c]; y=153+i*76
        f.text(40,y+22,LABELS[c],17,NAVY,"600")
        f.text(40,y+44,f"n={q['support']}  |  FN={q['false_negatives']}",14,MUTED)
        for j,k in enumerate(("precision","recall")):
            yy=y+j*25
            f.rect(left,yy,(right-left)*q[k],18,BLUE if j==0 else TEAL,3)
            f.text(955,yy+14,f"{q[k]:.1%}",15,NAVY,"600",anchor="end")
    f.text(40,413,"FN = false-negative records for that recorded label, not missed clinical diagnoses.",13,MUTED)
    f.finish(path)


def sensitivity(s,path):
    base=s["holdout_metrics"]; reduced=s["sensitivity_analysis"]["holdout_metrics"]
    f=Figure(1000,430,"Feature-exclusion sensitivity analysis",
             "Exploratory check using the same holdout; five potentially label-adjacent symptom fields removed")
    f.rect(40,111,18,14,BLUE,3);f.text(65,123,"Full 15 predictors",15,MUTED)
    f.rect(245,111,18,14,TEAL,3);f.text(270,123,"Reduced 10 predictors",15,MUTED)
    left,right=240,840
    for i in range(6):
        x=left+(right-left)*i/5
        f.line(x,145,x,365,PALE)
        f.text(x,385,f"{i/5:.0%}",14,MUTED,anchor="middle")
    for i,(k,label) in enumerate((("accuracy","Accuracy"),("macro_f1","Macro F1"),("macro_ovr_auc","Macro ROC AUC"))):
        y=153+i*76
        f.text(40,y+25,label,17,NAVY,"600")
        f.text(40,y+46,f"Change: {(reduced[k]-base[k])*100:+.1f} pp",14,MUTED)
        for j,m in enumerate((base,reduced)):
            yy=y+j*25
            f.rect(left,yy,(right-left)*m[k],18,BLUE if j==0 else TEAL,3)
            f.text(955,yy+14,f"{m[k]:.1%}",15,NAVY,"600",anchor="end")
    f.text(40,413,"Post-hoc analysis: not independent external validation or an estimate of clinical performance.",13,MUTED)
    f.finish(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args()
    summary=json.loads(a.summary.read_text(encoding="utf-8"))
    profile(summary,a.output_dir/"data-quality.svg")
    comparison(summary,a.output_dir/"cross-validation.svg")
    confusion(summary,a.output_dir/"confusion-matrix.svg")
    confusion(summary,a.output_dir/"sensitivity-confusion-matrix.svg",reduced=True)
    class_performance(summary,a.output_dir/"class-performance.svg")
    sensitivity(summary,a.output_dir/"sensitivity-analysis.svg")


if __name__=="__main__":
    main()

