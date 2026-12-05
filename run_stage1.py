import sys, time
from preprocessing.cleaning import load_raw, clean
from preprocessing.validation import quality_report, report_markdown
from preprocessing.eda import run_eda
from utils.config import DATA_RAW, DATA_PROC, METRICS, REPORTS, RAW_FILENAME, ensure_dirs
from utils.helpers import save_df, save_json, get_logger
log = get_logger(); ensure_dirs()
t = time.time()
raw = load_raw(DATA_RAW / RAW_FILENAME); log.info("brut chargé %s en %.0fs", raw.shape, time.time() - t)
df, info = clean(raw)
rep = quality_report(raw, df, info)
save_json(rep, METRICS / "quality_report.json")
(REPORTS / "data_quality_report.md").write_text(report_markdown(rep), encoding="utf-8")
save_df(df, DATA_PROC / "cfg42_clean.csv.gz")
run_eda(df); log.info("stage1 terminé en %.0fs", time.time() - t)
print(report_markdown(rep))
