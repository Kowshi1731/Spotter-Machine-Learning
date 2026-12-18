import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether

ss = getSampleStyleSheet()
B = ParagraphStyle('b', parent=ss['BodyText'], fontSize=10, leading=14)
H = ParagraphStyle('h', parent=ss['Heading2'], textColor=colors.HexColor('#064A56'), spaceBefore=10)
bul = lambda t: Paragraph('&bull; ' + t, ParagraphStyle('bl', parent=B, leftIndent=12, firstLineIndent=-8))
def tbl(data, widths=None):
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([('BACKGROUND', (0,0), (-1,0), colors.HexColor('#064A56')), ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTSIZE', (0,0), (-1,-1), 8.5), ('GRID', (0,0), (-1,-1), .4, colors.grey), ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#EEF3F4')])]))
    return t

cv = pd.read_csv('outputs/cv_results.csv'); sm = pd.read_csv('outputs/cv_summary.csv')
s = []
s += [Paragraph('Freight Rate Prediction &ndash; Validation &amp; Approach Report', ss['Title'])]
s += [Paragraph('1. Problem and split strategy', H),
 Paragraph('train_test.csv holds 48,000 loads from 2025-01-01 to 2025-10-31. validation.csv (12,000 loads) covers 2025-11-01 to 2025-12-31, i.e. it is entirely in the <b>future</b> of the training data. '
 'The assignment is therefore a forecasting problem, and I validated it that way: <b>rolling-origin (expanding window) validation</b>, where each fold trains only on earlier dates and tests on the following two months, '
 'matching the 2-month horizon of the real test. Random K-fold was rejected: loads on the same day share a market level, so random folds leak that level and overstate accuracy.', B),
 Spacer(1,4), tbl([['Fold','Train window','Test window','Train rows','Test rows']] +
   [[int(r.fold), 'Jan 1 to ' + pd.Timestamp(r.test_window.split(' to ')[0]).strftime('%b %d').replace(' 0',' ') + ' (excl.)', r.test_window, f'{r.train_rows:,}', f'{r.test_rows:,}'] for r in cv[cv.model.str.contains('final')].itertuples()])]
s += [Paragraph('2. Data exploration and quality issues', H),
 bul('<b>Corrupted labels (~1.4%, 677 rows):</b> for these rows posted_rate is about 5.5x higher or lower than the rate implied by distance and equipment (log residual about +/-1.7, evenly split up/down). They do not correlate with any feature, month, lane or equipment, so they look like entry errors and are unpredictable. They are removed from <i>training</i> only (two-pass: fit, drop |log residual| &gt; 0.5, refit). Evaluation always reports both all rows and non-corrupted rows.'),
 bul('<b>Negative weights (0.6%):</b> the real range is 5,000 to 47,500 lb, so these are sign flips; fixed with abs().'),
 bul('<b>Missing values:</b> weight (0.6%) filled with the median (its effect on rate is tiny); market_index (0.8%) is date-level with row noise of about 0.025, so it is replaced by the daily mean.'),
 bul('<b>Distance:</b> about 1% noise around each lane\'s typical distance and no gross errors, so raw distance is used (repairing to the lane median did not help in CV). City coordinates are constant per city, so they add nothing beyond distance.'),
 bul('<b>Structure:</b> log(rate) is almost a cubic in log(distance) with a different curve per equipment (Reefer &gt; Flatbed &gt; Dry Van per mile); that alone gives R-squared of 0.94. Rate per mile falls with distance (about $2.7/mi under 200 mi vs $1.9/mi over 2,000 mi).'),
 bul('<b>market_index and temporal drift:</b> it is a daily signal with a weekly cycle (about +/-0.1) and a seasonal level (peaking at about 1.3 in May to June). A plain linear use fits Jan to Aug well but extrapolates badly into Sep to Oct (MAPE rose from about 5% to 6.9%). Rate responds to it mostly above about 1.15, so I use the weekly component plus a hinge max(trend - 1.15, 0).')]
s += [Paragraph('3. Model and why', H),
 Paragraph('Stage 1 is a ridge regression on log(rate) with equipment x cubic(log distance), weight, quote_signal (with a quadratic term) and the market features. Stage 2 is a small gradient-boosting model (150 trees, 8 leaves) fitted on the ridge residuals to capture residual interactions. '
 'A plain tree model on the raw market index cannot extrapolate to unseen index levels, which is why the structure is parametric and the trees only refine it. The hinge threshold (1.15) and the model form were chosen by the rolling CV above, not on the test months alone.', B)]
t = [['Model','MAE ($)','RMSE ($)','MAPE','Median APE','MAPE excl. corrupted']] + [[r.model, f'{r.MAE:.1f}', f'{r.RMSE:.1f}', f'{r.MAPE:.2%}', f'{r.MedAPE:.2%}', f'{r.MAPE_excl_outliers:.2%}'] for r in sm.itertuples()]
s += [PageBreak(), KeepTogether([Paragraph('<b>Mean over the 3 folds</b>', B), tbl(t, [150,50,55,45,60,90])])]
per = [['Fold','Test window','MAE ($)','MAPE','Median APE']] + [[int(r.fold), r.test_window, f'{r.MAE:.1f}', f'{r.MAPE:.2%}', f'{r.MedAPE:.2%}'] for r in cv[cv.model.str.contains('final')].itertuples()]
s += [Spacer(1,6), Paragraph('<b>Final model, per fold</b>', B), tbl(per, [40,140,60,60,70]),
 Spacer(1,4), Paragraph('RMSE is dominated by the ~1.4% corrupted labels (a single bad row can be off by $10,000+), so MAE, median APE and MAPE excluding corrupted rows are more informative about real model quality. '
 'Typical (median) error is about 2.6%.', B)]
s += [Paragraph('4. Fixed December 2025 prediction chart (produced by score.py)', H),
 Image('scorer_results/candidate_december.png', width=6.8*inch, height=6.8*inch*0.4444*1.0),
 Spacer(1,6), Paragraph('Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb. Only the date varies. The prediction stays in a narrow $806 to $834 band: no seasonal trend in December is assumed beyond what the market-index features imply, and the day-to-day wiggle is the weekly market cycle. '
 'This is in line with similar loads (Dry Van, 320 to 400 mi) in Sep to Oct, which had a median of about $838.', B),
 Paragraph('5. Caveats', H),
 bul('Only 10 months of history: a full yearly seasonal pattern cannot be learned, so December seasonality (holiday demand) is not modelled explicitly.'),
 bul('December market features use the daily market_index in validation.csv (features only, no labels). quote_signal is set to the training median for the chart because it is not given.'),
 bul('The ~1.4% corrupted labels in validation, if present, cannot be predicted and will inflate any squared-error metric for every model.')]
SimpleDocTemplate('report.pdf', pagesize=letter, leftMargin=.7*inch, rightMargin=.7*inch, topMargin=.7*inch, bottomMargin=.7*inch).build(s)
