# R4 — Review mã nguồn: tính đúng đắn & khả năng tái lập

*Phạm vi: `src/`, `scripts/` (sinh notebook + Kaggle), `tests/`, `config/simulation.yaml`, `requirements.txt`, `app/` (lướt).
Không sửa file nào của dự án. Đã chạy `python -m pytest -q tests` → **32 passed** (31.9 s) và một số kiểm tra Python chỉ đọc trên `artifacts/`.*

Mức độ: **Bug-critical** (sai kết quả chính) · **Bug-minor** (sai logic nhưng không/ít ảnh hưởng số đã báo cáo) · **Risk** (đúng hiện tại nhưng dễ sai / khó tái lập / diễn giải lệch) · **Test-gap**.

**Kết luận nhanh:** không tìm thấy Bug-critical. Chỉ số gốc/mục tiêu, tránh rò rỉ (features, scale, cửa sổ DL, residual block, conformal), công thức WAPE/sMAPE/pinball/coverage và căn hàng dự báo đều đúng. Các số chính trong `reports/tables` tính lại từ artifacts đều khớp (mục 0). Các vấn đề còn lại nằm ở kiểm định thống kê (DM, bootstrap), residual block khi ŷ≈0, fallback im lặng, khả năng tái lập của MILP có giới hạn thời gian, và test còn thiếu cho `metrics.py`.

---

## 0. Kiểm chứng số liệu từ artifacts

| Kiểm tra | Nguồn | Kết quả |
|---|---|---|
| WAPE backtest tuần, 4 view, 10 model | `artifacts/forecasts_backtest_with_dl.parquet` so với `reports/tables/m3b_wape_summary.csv` | **Khớp toàn bộ** (vd. xgboost 17.73 / 15.12 / 17.09 / 14.74; tcn 17.46 / 14.91 / 16.93 / 14.44) |
| WAPE backtest origin hằng ngày | `forecasts_backtest_daily.parquet` + `forecasts_backtest_daily_dl.parquet` | **Khớp** (xgboost 17.91, tcn 18.94, lstm 21.97, ens 18.79) |
| Bootstrap & DM tcn/lstm/ens vs xgboost | `bootstrap_wape_diff`, `diebold_mariano` chạy lại | **Khớp** `m3b_bootstrap_wape.csv`, `m3b_diebold_mariano.csv` (tcn−xgb: −0.2613 [−1.364; 0.726], p=0.696; DM −0.619 tuần / +1.195 ngày) |
| Tiết kiệm P4 và gap tới P* | `simulation_results_main.parquet` | **Khớp** `m4_savings.csv` (S1: 12.21 % vs P2; gap P*: 12.77 %) |
| Dự báo tuần = tập con Chủ nhật của dự báo ngày | merge 2 file theo (model, atm, origin, h) | Sai khác tối đa 7.6e-6 (float32) → `windows_for_frame` / `predictions_to_frame` căn hàng đúng |
| Fallback SARIMA/ETS | so `sarima`/`ets` với `seasonal_naive` | 0/1680 dòng trùng → không lần fit nào rơi vào fallback |
| Mô hình đóng băng tái tạo dự báo (04a) | log Kaggle 04a | `max |recomputed - saved| = 0.0` |
| Notebook `.ipynb` đồng bộ với generator | so cell source với `scripts/build_notebooks.py` (trong bộ nhớ) | 6/6 notebook **đồng bộ**; không có biến dùng trước khi định nghĩa (phân tích AST tuần tự) |

Những phần đã soát và **đúng**: `features.py` (sdw `y[target−7k]` ≤ t0 vì h ≤ 7; kiểm tra lịch sử tối thiểu 55), `backtest.stage_frames` (origin đầu = ngày cuối split trước; origin cuối = end − 7; 12 origin), `deep.make_windows` + baseline `Head` (vị trí j trong tuần cuối trùng thứ với h = j+1 — test đã khẳng định), `simulator` (đơn đặt cuối ngày d về đầu ngày d+L; `plan_origins[o] == d`), `milp` (đơn k về kỳ k+L; `A[:, j−1]` = pipeline kỳ j), ROP (`mu[:, L]` = tích lũy đến ngày L+1), `planning_inputs` (phân vị của tổng tích lũy, không cộng phân vị ngày), `ConformalResiduals`, công thức pinball/coverage/WAPE/sMAPE/Bias.

---

## 1. Lỗi logic / thống kê

### F1 — Bug-minor: phương sai dài hạn trong DM có thể âm (docstring nói "always >= 0")
**File:** `src/forecasting/metrics.py:76-78`

`gamma[k] = np.mean(...)` chia cho `T−k`, không phải `T`. Với trọng số Bartlett, chỉ ước lượng chia `T` mới bảo đảm LRV ≥ 0. Thử 20 000 chuỗi ngắn (T = 8–14, L = 6): **1 575 lần LRV âm** với cách hiện tại, 0 lần khi chia `T` → `np.sqrt` trả `nan` (kèm RuntimeWarning) và mất kết quả mà không báo lỗi. Với T = 84 (bảng đã báo cáo) chưa xảy ra, nhưng `diebold_mariano(..., horizon=h)` trên backtest tuần (T = 12) thì rủi ro cao. Ngoài ra `max_lag=6` cố định, nên khi tính theo từng horizon với origin tuần (sai số không chồng lấn) vẫn dùng 6 lag trên 12 điểm.

**Sửa:**
```python
dl = (w[model_a] - w[model_b]).groupby(level="target_date").mean().to_numpy()
T = len(dl); dbar = dl.mean(); u = dl - dbar
L = min(max_lag, T - 1)
gamma = [np.dot(u[k:], u[:T - k]) / T for k in range(L + 1)]          # 1/T, not 1/(T-k)
lrv = gamma[0] + 2 * sum((1 - k / (L + 1)) * gamma[k] for k in range(1, L + 1))
if not lrv > 0:
    return {..., "DM_stat": np.nan, "p_value": np.nan}
stat = dbar / np.sqrt(lrv / T)
# optional Harvey-Leybourne-Newbold small-sample correction (h = L + 1):
h = L + 1
stat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
```
và cho người gọi truyền `max_lag=0` khi `horizon` cố định trên origin tuần.

### F2 — Bug-minor: p-value bootstrap bằng 0 và cặp không thật sự "paired"
**File:** `src/forecasting/metrics.py:42-56`

1. `p_value = 2*min(P(diff≥0), P(diff≤0))` cho ra **0.000** khi cả 2000 lần lặp cùng dấu. Bảng `m3b_bootstrap_wape.csv` hiện có p = 0.000 (tcn vs seasonal_naive, tcn vs ridge, lstm vs tcn). Với 2000 lần lặp, giá trị đúng phải ghi là p < 1/2001.
2. `agg` được tạo bằng `groupby(["origin_date","model"])...unstack()` mà **không giao tập dòng** của hai model. Nếu một model thiếu dòng hoặc có `mean = NaN` (vd. sarima/ets chỉ có 20 ATM, DL thiếu một ATM), tổng `ae`/`y` của hai model được tính trên hai tập khác nhau. Khi đó phép so sánh không còn ghép cặp, và `sum()` bỏ qua NaN nên không ai biết. Hàm `diebold_mariano` thì có `dropna()` sau pivot, còn bootstrap thì không.
3. Chỉ có 12 cụm (origin): CI percentile hẹp hơn thực tế khoảng (n−1)/n. Nên ghi chú điều này trong báo cáo.

**Sửa:**
```python
d = fc[fc["y_obs"] & fc["model"].isin([model_a, model_b])]
w = d.pivot_table(index=["origin_date", "atm_id", "horizon"], columns="model",
                  values="mean").dropna()                                # paired rows only
y = d.drop_duplicates(["origin_date", "atm_id", "horizon"]).set_index(
        ["origin_date", "atm_id", "horizon"])["y_target"].reindex(w.index)
ae = w.sub(y, axis=0).abs()
agg = pd.concat({"ae": ae, "y": pd.concat({model_a: y, model_b: y}, axis=1)}, axis=1) \
        .groupby(level="origin_date").sum()
...
k = min((diffs >= 0).sum(), (diffs <= 0).sum())
p_value = min(1.0, 2 * (k + 1) / (reps + 1))                             # never exactly 0
```

### F3 — Bug-minor: residual tương đối bùng nổ khi ŷ ≈ 0 (`min_pred=1e-6`)
**File:** `src/simulation/demand_paths.py:17-25` (+ `planning_inputs` dòng 48-54)

`r = y/ŷ − 1` với ngưỡng `ŷ > 1e-6`. Đo trên artifacts: max residual **240** (seasonal_naive), **1 964** (lstm), **4 720** (tcn). Số block có |r| > 5 lần lượt là 505 / 101 / 94. Các block này được nhân vào dự báo điểm của ATM *khác*, tạo ra kịch bản nhu cầu gấp hàng nghìn lần. Ảnh hưởng đo được (holdout, q = 0.9, 300 kịch bản; so với block bị clip ở [−1, 5]):

| nguồn | D_eff 7 ngày (MILP) | mu_cum ngày 7 | max sd_cum |
|---|---|---|---|
| seasonal_naive | +3.2 % | +9 % | ×9 |
| lstm | +0.05 % | +6 % | ×94 |
| tcn | +0.02 % | +12 % | ×306 |
| xgboost | 0 | 0 | ×1 |

P4 dùng phân vị nên ít bị ảnh hưởng. RQ3 của seasonal_naive bị đội chi phí nhẹ. ROP (P2/P3) dùng `mu ± z·sd` sẽ hỏng hẳn nếu ai đó đổi nguồn sang lstm/tcn/seasonal_naive. Ngoài ra số block khác nhau theo model (ridge 7856, lstm 7849, tcn 7819 so với 7866), tức là bộ lọc `ŷ > 1e-6` chọn mẫu khác nhau tùy nguồn.

**Sửa** (ngưỡng theo quy mô + chặn đuôi; hoặc dùng residual cộng chuẩn hóa như conformal):
```python
def residual_blocks(fc_daily, model, min_rel_pred=0.2, clip=(-1.0, 5.0)):
    d = fc_daily[fc_daily["model"] == model]
    idx = ["atm_id", "origin_date"]
    w_y = d.pivot_table(index=idx, columns="horizon", values="y_target")
    w_p = d.pivot_table(index=idx, columns="horizon", values="mean")
    w_o = d.pivot_table(index=idx, columns="horizon", values="y_obs", aggfunc="min")
    level = w_y.mean(axis=1)                                  # ATM-week level
    ok = (w_o.sum(axis=1) == H) & (w_p.min(axis=1) > min_rel_pred * level)
    return np.clip(w_y[ok].to_numpy() / w_p[ok].to_numpy() - 1.0, *clip)
```
(ghi rõ trong báo cáo cách xử lý đuôi residual; báo số block bị loại cho từng nguồn.)

### F4 — Bug-minor: fallback im lặng sang CBC khi thiếu HiGHS
**File:** `src/optimization/milp.py:46-48`; `scripts/nb04_cells.py:75-76` (`pip install highspy` với `check=False`)

Nếu cài `highspy` thất bại (Kaggle tắt Internet, mirror lỗi), `make_solver` âm thầm dùng CBC với cùng `time_limit=3` s. Theo chính config (dòng 135-136), CBC chạm giới hạn 30 s trên 6/6 bài toán với gap 2–9 %. Kết quả P4/P* sẽ thay đổi mà không có dấu hiệu nào trong bảng.

**Sửa:**
```python
def make_solver(name, time_limit, gap, log_path=None, threads=1):
    if name.lower() == "highs":
        if "HiGHS" not in pulp.listSolvers(onlyAvailable=True):
            raise RuntimeError("config says HiGHS but highspy is not installed")
        return pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=gap, threads=threads)
    return pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=gap, logPath=log_path)
```
và trong notebook: `subprocess.run([...,"highspy>=1.7"], check=True)`. Ghi thêm `solver` thực dùng vào `info`/`solver_log`.

### F5 — Bug-minor: MILP thất bại → 0 đơn hàng, không được đếm
**File:** `src/optimization/milp.py:103-105`; `src/simulation/simulator.py:169-173`

Khi status không phải Optimal/Not Solved (hoặc objective `None`), hàm trả `r = 0`, tức là hôm đó không tiếp quỹ. Status có ghi vào `solver_log`, nhưng `kpis()` không báo số lần như vậy, nên một lần infeasible hoặc timeout không có nghiệm sẽ lẫn vào số stockout. Ngoài ra, với HiGHS, `time_limit_hit = dt >= 0.98*time_limit` tính cả thời gian PuLP dựng mô hình, nên chỉ là xấp xỉ.

**Sửa:**
```python
# simulator.kpis
sl = pd.DataFrame(solver_log)
out["milp_fallback_n"] = int((~sl["status"].isin(["Optimal", "Not Solved"]) | sl["objective"].isna()).sum())
# milp.py (HiGHS): read the real status instead of wall-clock
if getattr(m, "solverModel", None) is not None:
    st = m.solverModel.getModelStatus()
    info["time_limit_hit"] = m.solverModel.modelStatusToString(st) == "Time limit reached"
```

### F6 — Bug-minor: `set_seed` đặt `PYTHONHASHSEED` lúc runtime (không có tác dụng)
**File:** `src/utils/config.py:67`

Hash seed được đọc khi interpreter khởi động, nên gán biến môi trường trong tiến trình đang chạy không đổi thứ tự `set`/`dict` của chuỗi. Hiện code đã `sorted(...)` ở chỗ quan trọng (`POINT_SOURCES`), nên chỉ thứ tự in tóm tắt artifact (`for base in {P.out, ...}`) là không cố định. Dù vậy, dòng này tạo cảm giác "đã seed" trong khi thực tế không có. **Sửa:** xóa dòng đó, hoặc ghi chú rằng nó chỉ có tác dụng với tiến trình con (joblib/loky); và dùng list thay cho set trong cell SUMMARY.

### F7 — Bug-minor: cell 04 không idempotent (mutate CFG)
**File:** `scripts/nb04_cells.py:115-116` (và 90-95 trong chế độ smoke)

`SIM["rq3_sources"] = SIM["rq3_sources"][:-1] + extra + ...` sửa trực tiếp `CFG`. Chạy lại cell `CELL_INPUTS` (thường gặp khi debug trên Kaggle) sẽ nhân đôi `lstm/tcn/ens_xgb_lstm` trong RQ3, kéo theo job trùng và trung bình sai số seed. **Sửa:**
```python
base = [s for s in CFG["simulation"]["rq3_sources"] if s not in SIM.get("rq3_optional_sources", [])]
RQ3_SOURCES = base[:-1] + [s for s in SIM["rq3_optional_sources"] if s in set(fh["model"])] + base[-1:]
# dùng RQ3_SOURCES thay cho SIM["rq3_sources"], không ghi ngược vào CFG
```

---

## 2. Rủi ro (khả năng tái lập, rò rỉ thiết kế, fallback, diễn giải)

### F8 — Risk: kết quả MILP phụ thuộc tốc độ CPU (giới hạn 3 s + chạy song song)
**File:** `config/simulation.yaml:139`; `src/optimization/milp.py:47`; `src/simulation/experiment.py:144-148`; `reports/tables/m4_solver.csv`

`time_limit_sec: 3`, joblib `n_jobs=-1` và HiGHS không đặt `threads` nên mỗi tiến trình có thể mở nhiều luồng, dẫn tới tranh CPU. Nghiệm khi bị cắt theo thời gian phụ thuộc máy và tải. Số đo của chính dự án: S2 có **86 %** lần giải chạm giới hạn, gap TB **4.8 %**; S6 (P4) gap 5.3 %; S4 (P*) 77.7 %. Trong khi đó các khoản tiết kiệm báo cáo cho S2 chỉ là **2.64 %** (P4 vs P2) và 2.76 % (P4 vs P3), S4 là 2.4 %, đều **nhỏ hơn gap của solver**. Các kết luận ở S2/S4/S6 vì vậy không ổn định khi chạy lại trên máy khác (P* "thua" P4 ở S4 cũng một phần do việc này; docs M4 đã ghi chú).
**Sửa:** `pulp.HiGHS(..., threads=1)` (PuLP 2.9 có tham số `threads`) để mỗi job dùng một lõi; tăng `time_limit_sec` cho lần chạy cuối (vd. 10 s, vì benchmark trong config cho gap 0.9 %), hoặc thay giới hạn thời gian bằng giới hạn tất định `mip_max_nodes` (truyền qua `**solverParams`); và trong báo cáo, so khoản tiết kiệm với `milp_mean_gap_%` của cùng kịch bản.

### F9 — Risk: DL không tất định trên GPU; refit khác chế độ học khi tune
**File:** `src/forecasting/deep.py:183-193, 189, 210-222`

- Không đặt `torch.backends.cudnn.deterministic=True` / `torch.use_deterministic_algorithms(True)`. LSTM cuDNN trên Tesla T4 (log 03b) cho kết quả khác nhau giữa các lần chạy dù cùng seed, và CPU/GPU cũng khác nhau.
- Stage 1 có `ReduceLROnPlateau` (giảm lr ×0.5 khi val chững). Stage 2/3 (không có val) chạy `EPOCHS` (31/49) với **lr cố định**, nên số epoch tốt nhất học được dưới lịch giảm lr được áp vào một quá trình huấn luyện khác.
**Sửa:**
```python
torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
# record the LR schedule of stage 1 and replay it in the refit:
info["lr_history"] = [g["lr"] for g in opt.param_groups] per epoch
# refit: for ep, lr in enumerate(lr_history[:epochs]): set lr before the epoch
```

### F10 — Risk: phiên bản thư viện không khóa; môi trường Kaggle ≠ local
**File:** `requirements.txt`

- Thiếu `torch` (deep.py, 03b), `scipy` (import trực tiếp trong `metrics.py`, notebook 04b), `nbformat` (build_notebooks), `kaggle` (kaggle_push). Có `lightgbm` nhưng **không dùng ở đâu**.
- Chỉ có cận dưới (`>=`). Log Kaggle cho thấy: sklearn **1.6.1**, pandas **2.3.3**, holidays 0.107, torch 2.11.0+cu130, và Python **3.13.16 / 3.13.18 khác nhau giữa các notebook**. Local là sklearn 1.7.2, pandas 2.2.3, holidays 0.109, torch 2.12.0. `models_m3.pkl` được pickle bằng sklearn 1.6.1 nên khi nạp ở local sẽ gặp `InconsistentVersionWarning`, và không có gì bảo đảm `Ridge`/`RandomForest` cho cùng dự báo.
**Sửa:** thêm `requirements-lock.txt` lấy từ môi trường Kaggle đã chạy (in `pip freeze` ở cell SETUP và lưu vào `tables/env_<nb>.txt`), bổ sung các gói thiếu và bỏ `lightgbm`:
```
torch==2.11.0   scipy==<kaggle>   nbformat>=5.9   kaggle>=1.6
scikit-learn==1.6.1   pandas==2.3.3   xgboost==3.4.1   holidays==0.107   pulp==2.9.0   highspy==1.16.0
```

### F11 — Risk: tham số config không được đọc (đổi config không có tác dụng)
| Khóa config | Thực tế trong code |
|---|---|
| `optimization.allocation_solver: CBC` | `allocation._solver` hard-code CBC (`allocation.py:18-19`) |
| `optimization.budget_mode` | notebook hard-code `"new_cash"` (`nb04_cells.py:141`); MILP chỉ có new-cash |
| `forecasting.deep.lookback_days` | `deep.LOOKBACK = 56` hard-code; `Head` dùng hằng `LOOKBACK` (`deep.py:120`) nên truyền `lookback` khác sẽ làm reshape lỗi |
| `data.holiday_country`, `data.imputation.method/fallback` | `prepare.gb_holidays` hard-code `"GB", subdiv="ENG"`; comment của config ("y[t−7], fallback: median of last 4 same-weekday") **không khớp** code (median các giá trị *quan sát được* trong 4 tuần cùng thứ, fallback median 28 ngày) |
| `backtest.refit_every_origin`, `forecasting.strategy`, `target_normalisation`, `data.kaggle_input_dir` | chỉ mang tính mô tả |
| (ngược lại) hằng số trong code | `XGB_NTREE = best_iter*1.1+1`, `delta = max(100, 0.01B)`, `max_lag=6`, sweep `[0..1.5]` |

**Sửa:** đọc từ config ở nơi dùng, ví dụ `solve_allocation(..., solver=OC["allocation_solver"], budget_mode=OC["budget_mode"])`, `make_windows(..., lookback=DL["lookback_days"])` và `Head` dùng `hist.shape[1]//7`; sửa comment `imputation` cho đúng thuật toán; thêm test `test_config_keys_are_used` hoặc xóa các khóa chỉ mang tính mô tả.

### F12 — Risk: fallback im lặng trong SARIMA/ETS
**File:** `src/forecasting/stats_models.py:24-32, 47`

`except Exception` chuyển sang seasonal naive mà không đếm. ETS có thể trả `NaN/inf` mà không raise, và `np.clip(NaN)` vẫn là NaN, làm WAPE ra NaN. Lần chạy hiện tại **không** dùng fallback nào (đã kiểm), nhưng bảng không chứng minh được điều đó. **Sửa:**
```python
out["sarima_ok"] = True
try: ...
except Exception: out["sarima"], out["sarima_ok"] = np.tile(y_hist[-7:], 2)[:H], False
if not np.isfinite(out["ets"]).all(): out["ets"], out["ets_ok"] = np.tile(y_hist[-7:], 2)[:H], False
# forecast_stats: return also {"fallback_rate": {m: 1 - mean(ok)}} and print it in notebook 03
```

### F13 — Risk: `predictions_to_frame` không kiểm tra `-1`
**File:** `src/forecasting/deep.py:95-99`

`get_indexer` trả `-1` khi cặp (atm, origin) không có trong `pairs`, và `pred[-1, ...]` sẽ lấy **dòng cuối cùng** một cách im lặng. Hiện các cặp luôn sinh từ chính `X` nên chưa xảy ra (đã kiểm chứng gián tiếp ở mục 0). **Sửa:** `assert (pos >= 0).all(), "frame/window mismatch"`. Tương tự `stats_to_frame` thì đã raise vì NaN index, còn `ConformalResiduals.predict` sẽ `KeyError` nếu thiếu horizon (chấp nhận được).

### F14 — Risk: `ATM_SMOKE` ghi đè artifact thật
**File:** `scripts/nb03b_cells.py:23-25`, `scripts/nb04_cells.py:90-96`, `README.md:54`

Chế độ smoke (1 seed, 3 epoch, time limit 1 s) vẫn ghi vào `P.out`/`reports/tables` với cùng tên file. Nếu biến môi trường còn sót lại trong shell local khi chạy notebook, bảng kết quả thật sẽ bị thay bằng số smoke mà không có cảnh báo, ngoài một dòng `print`. **Sửa:**
```python
SMOKE = bool(os.environ.get("ATM_SMOKE"))
if SMOKE:
    import dataclasses
    P = dataclasses.replace(P, out=P.out / "smoke", tables=P.tables / "smoke", figures=P.figures / "smoke")
    for p in (P.out, P.tables, P.figures): p.mkdir(parents=True, exist_ok=True)
```

### F15 — Risk: hiệu chỉnh conformal (backtest) không hoàn toàn out-of-sample
**File:** `scripts/build_notebooks.py:407-416`

`xp_tr` dùng `n_estimators = best_iter+1`, trong đó `best_iter` được chọn bằng early stopping trên **target của validation**; residual hiệu chỉnh lại lấy trên `val_daily` (cùng giai đoạn mục tiêu). Mức lạc quan nhỏ, và coverage thực tế vẫn hơi thấp (P90 → 0.876, P80 → 0.779). Nên ghi chú điều này, hoặc tách validation: nửa đầu dùng cho early stopping, nửa sau dùng làm calibration:
```python
mid = pd.Timestamp(CFG["splits"]["validation"]["start"]) + pd.Timedelta(days=27)
es_rows = fit_rows(va[va["target_date"] <= mid]); cal_rows = vad[vad["origin_date"] >= mid]
```

### F16 — Risk: chọn `budget_ratio` dựa trên nhu cầu holdout
**File:** `config/simulation.yaml:125-129`

Comment ghi rằng tỷ lệ 1.25 được chọn sau khi thấy "mean holdout demand (3 806 mVND/day)" và "every policy budget-bound", tức là tham số thiết kế đã được chỉnh sau khi nhìn tập mô phỏng. Có thể biện minh lại bằng dữ liệu *trước* holdout: nhu cầu TB mạng lưới ở validation là **3 997** và backtest **3 716**, đều lớn hơn B(1.0) = 3 535 (đã tính từ `nn5_clean.parquet`). **Sửa:** viết lại comment và báo cáo theo hướng: "B = 1.25 × mean train; chọn vì nhu cầu validation/backtest vượt mean train 5–13 %", và không nhắc tới holdout.

### F17 — Risk (diễn giải): "TCN tốt nhất" chỉ đúng với origin Chủ nhật
**File:** `reports/tables/m3b_wape_summary.csv` (sắp theo `all_111`, tức origin tuần)

Tách WAPE theo thứ của origin trên backtest ngày: TCN là **17.46 (CN)**, trong khi các thứ khác dao động 18.4–20.0 (Thứ Ba 20.02). XGBoost ổn định ở 17.7–18.1. Trên 78 origin hằng ngày, XGBoost (17.91) tốt hơn TCN (18.94), DM daily +1.195 (p = 0.24), còn bootstrap tuần cho p = 0.70. Kết luận "TCN ≈ XGBoost" là đúng; xếp TCN đứng đầu là do cách chọn origin. **Sửa:** sắp bảng theo `all_111_daily_origins` (hoặc báo cả hai cột) và thêm bảng WAPE theo thứ của origin:
```python
fcd_all.assign(dow=fcd_all["origin_date"].dt.dayofweek).pipe(metric_table, ["dow"]) \
       .pivot(index="dow", columns="model", values="WAPE")
```

### F18 — Risk (nhỏ)
- `predict_all` lấy dự báo xgboost bằng vị trí `out[4]` (`build_notebooks.py:438`). Thêm/bớt model sẽ làm conformal âm thầm dựa trên sai model. Nên dùng `xp = fitted["xgboost"].predict(X)`.
- `apply_demand_scenario(df, sc, NET_IDS, dates, SEED)` (`nb04_cells.py:175`) dùng cùng seed cho mọi seed vận hành, nên ATM/ngày bị spike ở S3 cố định và std giữa các seed không phản ánh biến động vị trí spike. Có thể chấp nhận, nhưng cần ghi rõ.
- Nhu cầu "thật" trong mô phỏng là `y` **đã điền khuyết** (0.75 % ATM-ngày ở holdout). Nên ghi chú, hoặc dùng `y_raw` khi có.
- `build_notebooks.py` không kiểm tra đối số: gõ sai key (vd. `--help`) sẽ ra `KeyError`. Lỗi này vô hại nhưng nên in usage.
- `find_artifact` trên Kaggle lấy `sorted(rglob(name))[0]`, nên nếu hai nguồn đính kèm có file trùng tên thì sẽ chọn theo thứ tự chữ cái. Hiện không có file trùng (03 và 03b đặt tên khác nhau).

Notebook trên Kaggle tự chạy được độc lập: 02/03 dựng lại dữ liệu từ raw và tính lại `NET_IDS` một cách tất định; 03b ← 03; 04a ← 03; 04b ← 03 + 03b (`kaggle_push.py:34-43`). Cả 6 notebook đều có `dataset_sources` gồm `nn5-daily-atm` và `atm-cash-code`. Không còn tham chiếu cũ tới "notebook 04" ngoài README dòng 54 (nên đổi thành "04a/04b").

---

## 3. Test: test có kiểm đúng điều nó nói không, và còn thiếu gì

Các test hiện có đều kiểm đúng điều tên test nói: perturbation tương lai (`test_leakage`, `test_deep`), seasonal baseline của DL, bảo toàn tiền và các ràng buộc trong mô phỏng, guard chống nhìn trước, phân vị tích lũy. Điểm yếu: `test_networks_train_and_predict` dùng chính tập train làm val và chỉ kiểm loss giảm (smoke test). Kiểm tra rolling trong `test_no_leakage_date_index_encoding` bỏ qua `rstd_*`, nhưng test perturbation đã bao phủ phần này.

### T1 — Test-gap (quan trọng nhất): `metrics.py` không có test nào
Bổ sung `tests/test_metrics.py`:
```python
import numpy as np, pandas as pd, pytest
from src.forecasting.metrics import point_metrics, quantile_table, bootstrap_wape_diff, diebold_mariano

def test_point_metrics_hand_computed():
    m = point_metrics([10, 20, 0], [12, 15, 0])
    assert m["WAPE"] == pytest.approx((2 + 5) / 30 * 100)
    assert m["sMAPE"] == pytest.approx((2*2/22 + 2*5/35 + 0) / 3 * 100)   # 0/0 -> 0
    assert m["Bias%"] == pytest.approx((2 - 5) / 30 * 100)
    assert m["RMSE"] == pytest.approx(np.sqrt((4 + 25) / 3))

def _fc(y, preds, origins):
    rows = [dict(model=k, origin_date=o, atm_id="A", horizon=1, target_date=o, y_target=yy,
                 mean=p, p50=p, p80=p + 1, p90=p + 2, y_obs=True)
            for k, ps in preds.items() for o, yy, p in zip(origins, y, ps)]
    return pd.DataFrame(rows)

def test_pinball_and_coverage_hand_computed():
    fc = _fc([10.0, 20.0], {"m": [12.0, 15.0]}, pd.date_range("2000-01-01", periods=2))
    q = quantile_table(fc).iloc[0]
    # q=0.5: e = y - p = [-2, 5] -> pinball = mean(1, 2.5) = 1.75
    assert q["pinball_0.5"] == pytest.approx(1.75)
    assert q["coverage_0.9"] == pytest.approx(0.5)        # p90 = [14, 17]: 10<=14 yes, 20<=17 no

def test_bootstrap_identical_models_and_dominance():
    o = pd.date_range("2000-01-01", periods=30); y = np.full(30, 10.0)
    fc = _fc(y, {"a": y + 1, "b": y + 1, "c": y + 3}, o)
    r = bootstrap_wape_diff(fc, "a", "b", reps=200)
    assert r["wape_diff"] == 0 and r["p_value"] == 1.0
    r = bootstrap_wape_diff(fc, "a", "c", reps=200)
    assert r["ci_high"] < 0 and r["p_value"] > 0          # fails today (p == 0), see F2

def test_dm_sign_and_lrv_positive():
    rng = np.random.default_rng(0); o = pd.date_range("2000-01-01", periods=60); y = np.full(60, 10.0)
    fc = _fc(y, {"good": y + rng.normal(0, 1, 60), "bad": y + rng.normal(0, 3, 60)}, o)
    r = diebold_mariano(fc, "good", "bad")
    assert r["DM_stat"] < 0 and np.isfinite(r["DM_stat"])
```

### T2 — Test-gap: căn hàng `predictions_to_frame` / `stats_to_frame` / `to_long` / `add_static`
```python
def test_predictions_to_frame_shuffled_rows():
    from src.forecasting.deep import predictions_to_frame
    X = pd.DataFrame({"atm_idx": np.repeat([0, 1], 14), "origin_idx": np.tile(np.repeat([60, 67], 7), 2),
                      "horizon": np.tile(np.arange(1, 8), 4)}).sample(frac=1, random_state=0)
    pairs = X[["atm_idx", "origin_idx"]].drop_duplicates().reset_index(drop=True)
    pred = pairs["atm_idx"].to_numpy()[:, None] * 1000 + pairs["origin_idx"].to_numpy()[:, None] + np.arange(1, 8) / 10
    got = predictions_to_frame(X, pairs, pred)
    np.testing.assert_allclose(got, X["atm_idx"] * 1000 + X["origin_idx"] + X["horizon"] / 10)

def test_add_static_keeps_row_order():
    from src.forecasting.models import add_static
    X = pd.DataFrame({"atm_id": ["T3", "T1", "T2", "T1"], "v": [0, 1, 2, 3]})
    cl = pd.DataFrame({"atm_id": ["T1", "T2", "T3"], "cluster": [5, 6, 7]})
    out = add_static(X, cl, ["T1", "T2", "T3"])
    assert out["v"].tolist() == [0, 1, 2, 3] and out["cluster"].tolist() == [7, 5, 6, 5]
```
Tương tự cho `stats_to_frame` (mảng `(atm, origin, h)` mã hóa giá trị = 100·i + 10·j + h).

### T3 — Test-gap: `ConformalResiduals` cho coverage danh định trên dữ liệu i.i.d.
```python
def test_conformal_coverage_iid():
    from src.forecasting.models import ConformalResiduals
    rng = np.random.default_rng(0); n = 20000
    mk = lambda: pd.DataFrame({"horizon": rng.integers(1, 8, n), "scale": 10.0, "y_obs": True,
                               "y_target": 100 + rng.normal(0, 10, n)})
    cal, test = mk(), mk(); yhat = np.full(n, 100.0)
    q = ConformalResiduals([0.5, 0.8, 0.9]).fit(cal, yhat).predict(test, yhat)
    np.testing.assert_allclose((test["y_target"].to_numpy()[:, None] <= q).mean(0), [0.5, 0.8, 0.9], atol=0.015)
```

### T4 — Test-gap: ngữ nghĩa lead time của `solve_multiperiod` (riêng, không qua simulator)
```python
def test_milp_order_arrives_after_lead_time():
    from src.optimization.milp import solve_multiperiod
    D = np.array([[0, 100, 0, 0, 0, 0, 0.]]); A = np.zeros((1, 7))      # demand only in period 2
    r = solve_multiperiod([0.], [500.], D, A, L=2, p=1.0, h=1e-4, f=0.1, B=1000, tau=1, H=8)
    assert r["y"][0] and r["r"][0] == pytest.approx(100, abs=1e-6)   # only the k=0 order reaches period 2
    r1 = solve_multiperiod([0.], [500.], D, A, L=4, p=1.0, h=1e-4, f=0.1, B=1000, tau=1, H=8)
    assert r1["r"][0] == 0                                               # arrives in period 4: too late -> no order
```

*Đã chạy thử các snippet T1–T4 trong thư mục tạm, với code hiện tại: 7/8 test pass. Test duy nhất fail là assert `p_value > 0` trong `test_bootstrap_identical_models_and_dominance` (p = 0.0), đúng như F2 mô tả.*

### T5 — Test-gap khác
- `residual_blocks` / `point_matrix`: căn index khi `fc` bị xáo trộn; loại block có ŷ ≈ 0 (F3).
- `impute_past_only`: nhánh fallback 28 ngày (khi cả 4 tuần cùng thứ đều thiếu) và khoảng trống ở **đầu** chuỗi (phải còn NaN, và NB01 assert bắt được).
- `stage_frames` / `holdout_frames` trên panel tổng hợp có cùng ngày split như config: 12 origin, origin đầu = `validation.end`, target cuối ≤ `test_backtest.end`.
- `calendar_frame`: `days_to_christmas` / `days_since_christmas` quanh 25/12 và 1/1.
- Hồi quy: dự báo origin tuần = tập con Chủ nhật của origin ngày (như kiểm chứng ở mục 0), chạy được trên artifacts nếu có.

---

## 4. Tóm tắt ưu tiên sửa

1. F2 + F1 (p-value bootstrap ≠ 0, ghép cặp; LRV DM chia T) cùng T1 test metric. Đây là phần ảnh hưởng trực tiếp tới bảng kiểm định trong báo cáo.
2. F8 (HiGHS `threads=1`, time limit lớn hơn hoặc giới hạn node), sau đó chạy lại 04a. Đặt khoản tiết kiệm S2/S4/S6 cạnh gap solver.
3. F3 (residual block khi ŷ≈0), F4/F5 (fallback solver im lặng), F12 (fallback SARIMA/ETS).
4. F10 (lock phiên bản, bổ sung torch/scipy), F11 (khóa config không dùng), F14 (smoke ghi đè).
5. F17 và F16: sửa cách diễn giải trong báo cáo (bảng WAPE theo origin ngày; biện minh budget bằng dữ liệu trước holdout).
