# نتائج v3 مربوطة بملاحظات المشرفة

كل الأرقام هنا تولّدها السكربتات في هذا المجلد، وملفاتها في `results/` و `figures/`.
الوحدة **pp** تعني نقطة مئوية (percentage points) من نسبة الإيجابية.

---

## 0. أهم تغيير: نتيجة النسخة السابقة كانت متفائلة

في v2 كان "أفضل نموذج" يُختار من نتائج الـ **Test** نفسها، وهذه هي ملاحظة المشرفة.
في v3 أصبح التقسيم كالتالي:
- **Train:** حتى نهاية 2022.
- **Validation:** سنة 2023، وفيها وحدها يُختار النموذج والميزات والـ Hyperparameters ومعالجة COVID.
- **Test:** من 2024 حتى 2026-07، ويُقيَّم مرة واحدة فقط.

| h | النموذج المختار على Validation | Test MAE | Persistence MAE | Skill | Bootstrap 95% CI للفرق (pp) | p |
|---|---|---|---|---|---|---|
| 1 | ARIMA(2,0,1) | 1.92 | 1.80 | -6.3% | [-0.05, +0.28] | 0.17 |
| 2 | ARIMA(2,0,1) | 3.03 | 2.57 | -17.7% | [+0.13, +0.79] | 0.006 |
| 4 | ARIMA(2,0,1) | 4.80 | 4.25 | -12.8% | [-0.49, +1.44] | 0.27 |

- **أفضل Ridge عند h=4** (اختيرت إعداداته على Validation: F2، α=100): MAE 4.21 مقابل 4.25، أي Skill **+1.0%**. الـ CI هو [-1.01, +0.76] و p=0.92، فالفرق **غير ذي دلالة إحصائية**.
- **للمقارنة فقط:** لو اخترنا من الـ Test كما في v2 لظهر Ridge h=4 بـ Skill **+8.7%**. هذا الفرق (8.7% مقابل 1.0%) هو مقدار **التحيز الناتج عن الاختيار على الـ Test** (selection bias)، ويجب ذكره صراحة في التقرير.
- **على الـ Validation تفوّق ARIMA على Persistence** بنسبة 3% و 7% و 21% (عند h=4 الفرق دال: p=0.023)، لكن هذا التفوق **لم يستمر على الـ Test**. تفسير ذلك في قسم الـ Discussion أدناه.

ملفات هذا القسم: `metrics_validation.csv`، `selection.csv`، `metrics_test.csv`، `bootstrap_test.csv`، `metrics_test_all_candidates_EXPLORATORY.csv`.

---

## 1. جدول الملاحظات ← ما تم ← أين

| الملاحظة | الحالة | الملف أو الرسمة |
|---|---|---|
| Abstract: عدم المبالغة | نص جاهز في §2 | — |
| Fig 2.3 تعكس الـ Architecture الفعلية | ✅ | `figures/fig_framework.png` |
| Type of Study | نص جاهز في §3 | — |
| Mathematical formulation | نص جاهز في §3 | — |
| رسمة Train/Val/Test | ✅ | `figures/fig_split_timeline.png` |
| منع الـ Leakage + Reporting delay | ✅ 10 اختبارات آلية + فحص | `test_no_leakage.py`، `results/reporting_delay.json` |
| تبرير حد 10 فحوصات + Sensitivity | ✅ | `results/sensitivity_min_specimens.csv` |
| قيود NOAA و Open-Meteo | نص في §4 | `results/data_quality_v2.json` |
| Leakage في الـ Climatology خلال Val/Calibration | ✅ أُصلح: النافذة أصبحت 2019–2022 بدل 2019–2023، مع اختبار | `config.py`، `weather.py` |
| Final System Architecture | ✅ | `figures/fig_system_architecture.png` |
| LSTM Architecture | ✅ | `figures/fig_lstm_architecture.png` |
| Model selection و Hyperparameters | ✅ على Validation فقط، مع اختبار | `selection.csv` |
| مرجع Conformal ومحدوديته | نص + مراجع في §5 | — |
| بيئة العمل و Reproducibility | ✅ | `requirements.txt`، `README.md` |
| تحليل الـ Ablation وسبب فشل الطقس | ✅ | `ablation.csv/png`، `weather_diagnostics.csv` |
| فصل Validation-selected عن Best-on-test | ✅ | `metrics_test.csv` مقابل `*_EXPLORATORY.csv` |
| Block Bootstrap | ✅ مع DM test وحساسية طول الـ block | `bootstrap_test.csv`، `bootstrap_block_sensitivity.csv` |
| Peak timing و Peak magnitude | ✅ | `peaks.csv/png`، `lag_analysis.csv` |
| Prediction Intervals للنماذج المختارة | ✅ | `conformal_coverage.csv`، `intervals.png` |
| SHAP و Feature importance | ✅ | `shap_h*.png`، `grouped_importance.csv`، `importance_grouped.png` |
| Discussion | نقاط جاهزة في §6 | — |
| Chapter 7 | نقاط جاهزة في §7 | — |
| Dashboard screenshots | ✅ | `dashboard/screenshots/*.png` |
| Appendix | ✅ | رابط GitHub، `Data Set/v2/flu_weekly_v2.csv`، `requirements.txt`، مخرجات pytest |

---

## 2. Abstract: الفقرة الأخيرة (جاهزة للنسخ)

> Using a strictly chronological design (training to 2022, model selection on 2023, a single evaluation on
> January 2024 to July 2026) with rolling-origin refits and automated data-leakage tests, no model was significantly
> more accurate than the naive persistence forecast. The configuration selected on validation (ARIMA) had test MAEs of
> 1.92, 3.03 and 4.80 percentage points at 1, 2 and 4 weeks, against 1.80, 2.57 and 4.25 for persistence. The best
> regularised linear model reached a 1% MAE reduction at 4 weeks (moving-block bootstrap p = 0.92). Selecting models
> on the test period instead would have suggested an 8.7% gain, which shows how much the evaluation protocol matters.
> Adding temperature and humidity anomalies did not improve accuracy and worsened it significantly at 2 and 4 weeks.
> All models reproduced epidemic peaks about h weeks late and under-estimated their height. Conformal prediction
> intervals achieved close to nominal coverage overall (84% for a nominal 80% at 1 week) but under-covered peak weeks.
> The main contribution is therefore a transparent, leakage-controlled forecasting and evaluation framework for
> Saudi influenza surveillance, together with evidence that short-horizon gains over persistence are limited with
> national weekly data.

---

## 3. Chapter 3: نصوص جاهزة

**Type of study.** This is a *retrospective quantitative time-series forecasting study* based on secondary,
aggregated national surveillance data (WHO FluNet, Saudi Arabia, ISO weeks 2017-W01 to 2026-W29) and weather
reanalysis/station data. No individual patient data are used.

**Mathematical formulation.** For ISO week *t*:

- Number of processed specimens: $N_t$. Number of influenza positives: $P_t = A_t + B_t$, where $A_t$ and $B_t$ are influenza A and B.
- Target, the positivity rate: $y_t = P_t / N_t$. It is defined only if $N_t \ge 10$ and $P_t, N_t$ are reported; otherwise $y_t$ = missing (never 0).
- Forecast target at horizon $h \in \{1,2,4\}$: $y_{t+h}$, given information up to week *t*.
- Lag features: $\ell_{k,t} = y_{t-k}$ for $k = 0,\dots,3$. The difference feature is $\Delta y_t = y_t - y_{t-1}$.
- Rolling mean: $\bar y^{(4)}_t = \frac{1}{m}\sum_{k=0}^{3} y_{t-k}$, averaging only the observed values, with $m \ge 2$. The window is trailing, not centred.
- Influenza A share: $s_t = A_t / P_t$, defined when $P_t > 0$, together with its 4-week trailing mean.
- Testing volume: $\log(1+N_t)$ and its weekly growth.
- Weather anomaly: $\tilde T_t = T_t - \bar T^{\,src}_{w(t)}$, where $\bar T^{\,src}_{w}$ is the mean for calendar week *w* over the climatology years of the same source (NOAA 2010–2018, Open-Meteo 2019–2022). Humidity is treated the same way.
- Seasonality of the target week: $\sin(2\pi\, w(t+h)/52.18)$ and $\cos(2\pi\, w(t+h)/52.18)$.

**Missing values.**
- Missing weeks (2020-W32, W34, W35) and unknown weeks (2020-W30, W31) stay missing; they are never interpolated.
- A blank positive count becomes 0 only when negatives equal specimens processed, which happened in 42 weeks; these are flagged.
- Missing feature values are imputed with the training-fold mean, together with a missingness indicator.
- Rows whose target is missing are dropped from both training and scoring.

**Split.** See `fig_split_timeline.png`.
- Training uses targets before 2023-01-01.
- Validation and calibration use 2023 (52 weeks).
- The test period runs from 2024-01-01 to 2026-07-13 (133 weekly targets per horizon).
- Within validation and test, every forecast from origin *t* uses models refitted only on targets ≤ *t*.

**Leakage prevention.** Ten automated tests (`test_no_leakage.py`) check the following:
1. Scrambling all data after a cut-off leaves earlier features unchanged.
2. Values of the target week never enter the feature row.
3. Training folds contain only already-observed targets.
4. Seasonal terms are calendar-only.
5. The weather climatology ends before validation, and scrambling 2023+ weather leaves the climatology bit-identical.
6. Missing values are not silently zero.
7. Scalers and imputers are fitted inside the fold.
8. Selection uses validation metrics only.
9. Conformal intervals use only realised residuals.

**Reporting delay.** The FluNet data are a single snapshot that already contains finally reported (backfilled) values.
In real time, the most recent weeks may be incomplete, so the retrospective accuracy reported here is an upper
bound on what a real-time system would achieve. A check of the last 8 weeks of the snapshot found specimen counts
at 0.98–1.84 times the same weeks a year earlier (`reporting_delay.json`), so there is no sign of an incomplete tail.
Vintage data would be needed to quantify revisions, and this is listed as a limitation.

---

## 4. Chapter 4: نصوص جاهزة

**Why 10 specimens.** Below about 10 processed specimens a single positive changes positivity by 10 pp or more, and a
week with 1 specimen can only be 0% or 100%. The rule removes 24 weeks, all of them before 2023. The sensitivity
analysis used thresholds of 1, 5, 10, 20, 30 and 50 (`sensitivity_min_specimens.csv`):
- Because every week since 2023 has at least 30 specimens, the scored weeks are identical across thresholds.
- Test MAE of the selected ARIMA varies between 1.87 and 2.06 pp at h=1 and between 4.46 and 4.94 at h=4. Persistence stays at 1.80 and 4.25.
- No threshold makes any model significantly better than persistence.
- Thresholds of 5–20 give almost identical results, so the conclusions do not depend on the choice of 10.

**Two weather sources.** NOAA station data cover the period to 2019-W21, and the Open-Meteo 8-city archive covers
2019-W22 onwards. The two differ in spatial coverage (stations versus population-centre grid points) and in level:
Open-Meteo minus NOAA is -1.0 °C in temperature and +4.5% in humidity over the climatology windows. Per-source
week-of-year anomalies remove the level shift but not differences in variability or representativeness. In addition,
national averages hide regional climates (humid Jeddah versus dry Riyadh).

**Climatology leakage check.** The climatology window was shortened to 2019–2022 so that neither the
validation/calibration year (2023) nor the test period (2024+) contributes. A test scrambles all weather data from
2023 onwards and confirms that the climatology and all earlier anomalies are unchanged.

---

## 5. Chapter 5: نصوص جاهزة

**Model selection.** The candidate grid has 42 configurations per horizon:
- 3 feature sets × 2 COVID handling options × (4 Ridge α values + 2 gradient-boosting settings);
- LSTM with hidden size 16 or 32;
- ARIMA;
- 3 baselines.

Every candidate is scored on 2023 with rolling-origin forecasts. Per horizon, the learned model with the lowest
validation MAE is selected; baselines are reference points, not candidates. Test results are computed afterwards and
play no part in the choice, which a unit test enforces. ARIMA(2,0,1) was selected at all three horizons.

**LSTM (as implemented).** The architecture is shown in `fig_lstm_architecture.png`:
- Input: 8 weeks × 14 features.
- One LSTM layer with 16 hidden units (chosen on validation from {16, 32}).
- Dropout 0.2, then a linear layer that outputs the forecast at *t+h*.
- Training: Adam (learning rate 3e-3), MSE loss, early stopping on the last 15% of the training fold, ensemble of 3 seeds, refit every 13 weeks.

**Conformal prediction intervals.** The interval at origin *t* is $\hat y_{t+h} \pm q_t$, where $q_t$ is the
$\lceil (n+1)(1-\alpha) \rceil$-th smallest absolute error among the $n \le 52$ most recent forecasts whose target is
already observed at *t* (split conformal, Vovk et al., 2005; Angelopoulos & Bates, 2023). A static variant calibrated
only on 2023 is also reported.

*Limitation:* the coverage guarantee assumes exchangeable errors. Influenza errors are autocorrelated and much
larger at epidemic peaks, so the guarantee holds only approximately (Barber et al., 2023). The sliding window adapts
to distribution shift in the spirit of adaptive conformal inference (Gibbs & Candès, 2021). Coverage results are in §6.

**Environment.** Python 3.13.18, Linux x86_64, CPU only. Library versions are pinned in `requirements.txt`. The
`README.md` gives the full run order (about 15 minutes on 4 cores).

### References to add (check each DOI before using)
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer. https://doi.org/10.1007/b106715
- Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning, 16*(4), 494–591. https://doi.org/10.1561/2200000101
- Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2023). Conformal prediction beyond exchangeability. *The Annals of Statistics, 51*(2), 816–845. https://doi.org/10.1214/23-AOS2276
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *Advances in Neural Information Processing Systems, 34*. arXiv:2106.00170
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *The Annals of Statistics, 17*(3), 1217–1241. https://doi.org/10.1214/aos/1176347265
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting, 13*(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting, 16*(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0
- Bergmeir, C., Hyndman, R. J., & Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. *Computational Statistics & Data Analysis, 120*, 70–83. https://doi.org/10.1016/j.csda.2017.11.003
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2018). Statistical and machine learning forecasting methods: Concerns and ways forward. *PLoS ONE, 13*(3), e0194889. https://doi.org/10.1371/journal.pone.0194889
- Reich, N. G., et al. (2019). A collaborative multiyear, multimodel assessment of seasonal influenza forecasting in the United States. *PNAS, 116*(8), 3146–3154. https://doi.org/10.1073/pnas.1812594116
- Tamerius, J. D., et al. (2013). Environmental predictors of seasonal influenza epidemics across temperate and tropical climates. *PLoS Pathogens, 9*(3), e1003194. https://doi.org/10.1371/journal.ppat.1003194
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*.
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.). OTexts. https://otexts.com/fpp3/

---

## 6. Chapter 6: النتائج ونقاط الـ Discussion

### 6.1 Block bootstrap: لماذا لا يوجد تحسن دال؟
الاختبار مبني على الفرق في الخطأ $d_t = |e^{model}_t| - |e^{pers}_t|$ عبر 133 أسبوعاً، باستخدام Moving block bootstrap بطول block 8 أسابيع و 5000 تكرار، مع اختبار Diebold–Mariano (تصحيح HLN).
- النموذج المختار **أسوأ** من Persistence عند كل الآفاق، والفرق دال عند h=2 (p=0.006).
- أفضل Ridge عند h=4 أفضل بـ 1% فقط (p=0.92).
- النتيجة ثابتة مع block بطول 4 و 8 و 12 أسبوعاً.

أسباب عدم وجود تحسن دال:
1. **الارتباط الذاتي قوي جداً:** الارتباط بين قيمة الأسبوع والأسبوع التالي 0.94، فقيمة الأسبوع الحالي تحمل معظم المعلومة.
2. **عينة صغيرة:** 133 أسبوعاً، وفيها ذروتان فقط، ومعظم الأخطاء الكبيرة تحدث في حوالي 10 أسابيع حول كل ذروة.
3. **تغيّر الديناميكية بين 2023 و 2024+:** ما تعلّمه ARIMA من فترة Validation (تفوّق بـ 21% عند h=4) لم يتكرر، وهذا مثال على Distribution shift.

### 6.2 الـ Ablation: لماذا لم يساعد الطقس؟
| h | Ridge: الفرق F3−F2 في Test MAE (pp) | p | HistGBM | p |
|---|---|---|---|---|
| 1 | +0.00 | 0.98 | +0.05 | 0.71 |
| 2 | **+0.46** | 0.013 | **+0.34** | 0.003 |
| 4 | **+0.19** | 0.023 | +0.31 | 0.26 |

الرقم الموجب يعني أن إضافة الطقس **زادت الخطأ**.

الأسباب المحتملة، وكلها مدعومة بملف `weather_diagnostics.csv`:
- **الأثر الموسمي ممثّل أصلاً:** درجة الحرارة الخام مرتبطة بمستوى الإيجابية (r=-0.28)، لأن الاثنين موسميان، لكن هذا الأثر تلتقطه ميزتا sin/cos.
- **الـ anomalies ضعيفة الارتباط:** ارتباطها مع التغيّر القادم ومع بواقي نموذج F2 أقل من 0.15 في كل الحالات.
- **المتوسط الوطني يخفي التباين:** 8 مدن بمناخات مختلفة جداً.
- **انتقال المصدر من NOAA إلى Open-Meteo** في 2019 يضيف ضجيجاً.
- **المناخ الحار الجاف:** في المناطق المدارية والجافة تكون العلاقة بين الطقس والإنفلونزا أضعف وغير خطية (Tamerius et al., 2013).
- **إفراط في التعلّم (Overfitting):** في SHAP يستخدم HistGBM ميزة `temp_anom_roll4` بوزن 1.28 pp عند h=4، لكن الـ Permutation importance للطقس **سالبة** (-0.12 pp). أي أن النموذج تعلّم أنماطاً من الطقس لم تتكرر في فترة الـ Test.

### 6.3 Feature importance (Grouped permutation على الـ Test)
- **Positivity lags** هي الأهم بفارق كبير: إزالتها تزيد MAE بـ 4.4 و 2.6 و 1.2 pp عند h=1 و 2 و 4.
- **Seasonality** في المرتبة الثانية، وأهميتها تزيد مع الأفق: من 0.08 إلى 0.68 pp.
- **A/B composition:** أثر صغير، 0.1–0.2 pp عند h=2 و h=4 في Ridge.
- **Weather و testing volume:** قريبة من الصفر أو سالبة.

### 6.4 الذروة: Peak timing و Peak magnitude
- **التوقيت:** كل النماذج تضع الذروة المتوقعة متأخرة بـ **h أسابيع بالضبط**، عبر المواسم 2023/24 و 2024/25 و 2025/26 (`peaks.csv`). تحليل الـ lag يؤكد ذلك: أعلى ارتباط بين التوقع والقيمة الفعلية يحدث عند إزاحة h أسابيع (`lag_analysis.csv`). المعنى أن النماذج **تتبع** المنحنى ولا **تستبقه**.
- **الحجم:** ARIMA يقلل من ارتفاع الذروة بـ 2.5–3.1 pp عند h=1، وبـ 8.8–11 pp عند h=4. الـ LSTM يقلل أكثر (6–17 pp). عند أسبوع الذروة الفعلي نفسه يصل الخطأ إلى 7–25 pp.
- **السبب:** لا توجد ميزة تعطي إنذاراً مبكراً بالارتفاع. الـ lags تتأخر بطبيعتها، والـ regularization يدفع التوقعات نحو المتوسط، والبيانات الوطنية الأسبوعية لا تحمل مؤشراً سابقاً للذروة.
- **الحل المقترح:** بيانات أسرع، مثل زيارات الطوارئ لأمراض شبيهة بالإنفلونزا (ILI) أو بيانات بحث Google أو بيانات مناطقية. هذا مكانه في Future Work.

### 6.5 Prediction intervals (للنماذج المختارة فقط، Rolling conformal)
| h | 80%: التغطية / العرض | 95%: التغطية / العرض | تغطية أسابيع الذروة (الربع الأعلى) عند 80% |
|---|---|---|---|
| 1 | 84% / 6.6 pp | 97% / 12.9 pp | 59% |
| 2 | 84% / 9.9 pp | 93% / 17.6 pp | 53% |
| 4 | 83% / 13.1 pp | 90% / 25.0 pp | 53% |

- التغطية الإجمالية قريبة من المستوى الاسمي (nominal).
- لكن الفترات **ضيقة أكثر من اللازم عند الذروة** وواسعة أكثر من اللازم في الصيف، لأن عرضها ثابت لا يتغير مع مستوى الإيجابية. هذه هي محدودية الـ Conformal مع السلاسل الزمنية.
- الحل المقترح لاحقاً: Conformal نسبي (normalized) أو Quantile regression.

### 6.6 Discussion (مهم جداً): لماذا تفوقت النماذج البسيطة على Deep Learning؟
1. **حجم البيانات:** حوالي 290 أسبوعاً للتدريب قبل 2023، وجزء كبير منها فترة COVID الشاذة، بينما الـ LSTM فيه آلاف المعاملات. هذا يتفق مع Makridakis et al. (2018) الذين وجدوا أن الطرق الإحصائية البسيطة تتفوق في السلاسل القصيرة.
2. **الارتباط الذاتي القوي** يجعل Persistence و ARIMA قريبين من الحد الأمثل على المدى القصير، وهذا يتفق مع ما وجده Reich et al. (2019) في مسابقات CDC: صعوبة التفوق على Baselines بفارق كبير.
3. **عدم الاستقرار (Non-stationarity):** شكل المواسم تغيّر قبل COVID وبعده، وحجم الفحوصات تضاعف حوالي 5 مرات بعد 2022.
4. **تقييم صارم:** كثير من الدراسات السابقة تذكر R² مرتفعاً أو تتفوق على Baseline ضعيف لأنها تستخدم Random split أو Scaling على كامل البيانات أو اختيار على الـ Test، وكلها أشكال Leakage (Kapoor & Narayanan, 2023). عند إزالة هذه الأشكال تختفي معظم المكاسب.
5. **أثر البروتوكول نفسه:** نفس Ridge يبدو أفضل بـ 8.7% إذا اخترناه على الـ Test، وبـ 1% فقط إذا اخترناه على الـ Validation.

---

## 7. Chapter 7: نقاط جاهزة

**Conclusion.** The study built a leakage-controlled framework to forecast Saudi influenza positivity 1, 2 and 4 weeks
ahead, with uncertainty intervals and a dashboard. With national weekly data, the gains over persistence are small
and not statistically significant, and weather data add no predictive value.

**Contributions.**
1. A cleaned, documented dataset (v2) with explicit missingness flags.
2. An evaluation protocol with chronological train, validation and test periods, rolling origin, and selection on validation only.
3. 10 automated leakage tests.
4. A head-to-head comparison of baselines, ARIMA, Ridge, gradient boosting and LSTM, with significance tests.
5. Evidence on the (lack of) value of weather features in Saudi Arabia.
6. Conformal prediction intervals.
7. A reproducible code base and dashboard.

**Limitations.**
- Only national aggregates are available.
- The test period is short: 2.5 seasons and 2 peaks.
- The FluNet data are one snapshot, with no vintages and no modelling of reporting delay.
- Weather comes from two sources with different coverage.
- The conformal intervals have constant width and under-cover peaks.
- The hyperparameter grid is small, especially for the LSTM.
- COVID disrupted the training history.

**Future work.**
- Regional data.
- Faster signals: ILI visits, laboratory volumes, internet search.
- Nowcasting with reporting-delay correction.
- Probabilistic forecasts scored with WIS/CRPS.
- Adaptive or normalised conformal intervals.
- Peak-onset classification.
- Hierarchical models across regions.
- Real-time prospective evaluation.

**Achievement of objectives.** Write each objective from Chapter 1 against its result in a table:
- Forecasting system built: ✅
- Comparison of models: ✅
- Effect of weather: ✅ (negative result)
- Uncertainty: ✅
- Dashboard: ✅
- Outperforming the baseline: ❌ (no significant gain)
