// Built by `just` (scripts/build_report.py). Every number and figure is read from the
// pipeline outputs; sentences that depend on a result are chosen from the result,
// so the text stays true when the data or the model change.
#let data = sys.inputs.at("data", default: "/data")
#let r = json(data + "/model/results.json")
#let a = json(data + "/model/analysis.json")
#let db = json(data + "/validation.json")
#let tv = json(data + "/inputs/tensors_validation.json")
#let t = r.test
#let u = t.unet

// Fixed decimals, so 0.5 prints as 0.500 next to 0.921.
#let f(x, digits: 3) = if x == none { "–" } else {
  let s = str(calc.round(x, digits: digits))
  if digits > 0 and not s.contains(".") { s += "." }
  let have = if s.contains(".") { s.split(".").at(1).len() } else { 0 }
  s + "0" * (digits - have)
}
#let pct(x) = if x == none { "–" } else { str(calc.round(100 * x, digits: 1)) + "%" }
#let mean(xs) = if xs.len() == 0 { none } else { xs.sum() / xs.len() }
#let names = (emps: "EMPS", hrtem: "HRTEM", cobalt: "Co3O4")
#let sources = ("emps", "hrtem", "cobalt")
#let tested = sources.filter(s => s in u.per_source_auc)
#let fg-mean(s) = mean(a.features.filter(x => x.source == s).map(x => x.foreground_fraction))
#let n-images = db.source_counts.values().sum()
#let shap-ok = not ("skipped" in a.shap)
#let pva = a.pred_vs_actual

#set document(title: "Segmenting nanoparticles across three electron-microscopy datasets")
#set page(margin: 2cm, numbering: "1")
#set text(size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#show figure.caption: set text(size: 9pt)
#show table: set par(justify: false)
#show table: set text(size: 9pt)

#align(center)[
  #text(15pt, weight: "bold")[Segmenting nanoparticles across three electron-microscopy datasets with one reproducible pipeline]
  #v(4pt)
  Junyoung · EMA 5937 Special Topic · Final report (Model & Report Part II)
]

#block(inset: (x: 1.2cm))[
  #set par(justify: true)
  *Abstract.* Particle size and shape statistics from electron micrographs need
  pixel-accurate segmentation, and networks trained on one dataset often fail on
  another. We combined three public labelled datasets (EMPS, HRTEM and Co3O4;
  #n-images images) into one checksummed SQLite database, split them by source
  paper or acquisition folder so related images never cross partitions, and trained
  a small U-Net on 256 × 256 inputs. On #r.split_sizes.test held-out test images the
  model reached a pixel ROC AUC of *#f(u.auc)*, against #f(t.dummy.auc) for a constant
  "dummy" negative control and #f(t.positive_control.auc) for a noisy-truth positive
  control. Averaged per source, the AUC was #f(u.macro_auc), and the Dice score at
  threshold 0.5 was #f(u.at("dice_at_0.5")).
  #if pva.pooled != none and pva.pooled.r2 != none [
    Predicted and true foreground fractions per image agreed with $R^2$ = #f(pva.pooled.r2, digits: 2).
  ]
  #if shap-ok and a.shap.cv_r2 > 0.2 [
    A SHAP analysis linked per-image Dice most strongly to "#a.shap.features.at(0)".
  ] else if shap-ok [
    Simple image descriptors explained little of the variation in per-image Dice (cross-validated $R^2$ = #f(a.shap.cv_r2, digits: 2)).
  ]
  The whole study, from download to this PDF, runs from one `just` command.
]

= Introduction

Transmission electron microscopy (TEM) is the standard way to measure the size and
shape of nanoparticles, and those statistics need many particles to be
segmented, i.e. every pixel labelled as particle or background. Manual labelling
does not scale, so convolutional networks such as the U-Net
@ronneberger2015 are now common for this task @yildirim2021 @cho2024. These networks
are known to generalize poorly outside the conditions they were trained on:
magnification, dose, support and material all shift performance @sytwu2024.

Most published models are trained and tested within one dataset. Here we ask how
one model behaves when trained on three heterogeneous public datasets at once, and
how much of its apparent accuracy survives an honest evaluation: held-out
acquisition groups, metrics checked by controls, and per-source breakdowns. The
contributions are:

+ a reproducible ETL that builds one SQLite database from three datasets with
  different file formats and label types, and exports group-isolated tensors;
+ a U-Net baseline evaluated on held-out groups next to a negative and a positive
  control;
+ an error analysis (confusion matrices, per-image predicted vs actual coverage,
  UMAP of the network's features and SHAP attributions) showing where it fails.

= Methods

== Data sources and database

#figure(
  table(
    columns: 5, align: (left, right, left, left, left),
    [*Source*], [*Images*], [*Native files*], [*Labels*], [*Pixel size*],
    [EMPS @yildirim2021], [#db.source_counts.at("emps", default: 0)], [PNG], [particle instances], [not stored (scale bars)],
    [HRTEM @sytwu2024], [#db.source_counts.at("hrtem", default: 0)], [DM3], [binary], [DM3 header],
    [Co3O4 @cho2024], [#db.source_counts.at("cobalt", default: 0)], [HDF5 patches], [binary (one-hot)], [range only],
  ),
  caption: [The three public datasets. HRTEM data: doi 10.7941/D1SP93; Co3O4 data: doi 10.5281/zenodo.14927582.],
) <tab-sources>

All #n-images images (@tab-sources) were downloaded from pinned sources whose byte
counts and checksums are recorded in a lock file. A Python ETL parses each native
format without resizing or clipping and writes a database with four tables
(`sources`, `assets`, `images`, `objects`) linked by primary and foreign keys. The
`objects` table holds #db.objects measured particle instances (EMPS) or connected
components (HRTEM, Co3O4), with area and equivalent-circle diameter. The database
is rebuilt in a temporary file and published only after integrity checks; two
rebuilds give the same logical fingerprint
(#raw(db.database_fingerprint.slice(0, 12))…).

== Splits and model inputs

Images were grouped by source paper (EMPS) or acquisition folder (HRTEM), and whole
groups were assigned to train, validation or test (about 70/15/15 by group). The
Co3O4 patches have no published mapping to their parent images, so they form one
group and stay in training; there is no Co3O4 test set. Each image was z-scored,
area-averaged to #r.config.image_size × #r.config.image_size and stored as safetensors;
masks were area-averaged and thresholded at 0.5. The training file carries
five group folds, and fold #r.config.val_fold served as validation.

#figure(
  table(
    columns: 5, align: (left, right, right, right, right),
    [*Partition*], [*Images*], [*EMPS*], [*HRTEM*], [*Co3O4*],
    [fit + validation], [#tv.files.train.images], ..sources.map(s => [#tv.files.train.per_source.at(s)]),
    [held-out test], [#tv.files.eval.images], ..sources.map(s => [#tv.files.eval.per_source.at(s)]),
  ),
  caption: [Images per partition and source. Of the training file, #r.split_sizes.fit images were used for fitting and #r.split_sizes.validation for epoch selection.],
) <tab-splits>

== Model and training

The network is a three-level U-Net @ronneberger2015 with base width
#r.config.width and nearest-neighbour upsampling, trained on CPU with the sum of
binary cross-entropy and soft Dice loss @milletari2016, Adam @kingma2015 (learning
rate #r.config.lr), batch size #r.config.batch_size, #r.config.epochs epochs and seed
#r.config.seed, with deterministic algorithms enforced. The epoch with the best
validation AUC was kept.

== Evaluation and controls

The primary metric is pixel ROC AUC on the held-out test images @fawcett2006,
computed exactly from ranks. Because sources differ strongly in foreground
fraction, a model can raise the pooled AUC just by scoring whole sources
differently; we therefore also report the unweighted mean of per-source AUCs
("macro AUC") and the Dice score at threshold 0.5.

Two controls test the metric code itself. The *negative control* predicts the
training foreground fraction (#f(r.train_foreground_fraction)) for every pixel; it
cannot rank pixels, so its AUC must be exactly 0.5. The *positive control* is the
true mask plus Gaussian noise with $sigma$ = #r.controls.sigma, whose expected AUC is
$Phi(1 \/ (sigma sqrt(2)))$ = #f(r.controls.positive_expected_auc). The pipeline stops
if either control misses its value.

== Error analysis and interpretability

We report pixel confusion matrices per source, and for each test image the
predicted versus true foreground fraction. Five per-image descriptors (foreground
fraction, object count, mean object diameter rescaled to model pixels, fraction of
objects touching the border and native image size) were computed for every image
from the database and shown as a pairplot. The U-Net's bottleneck activations,
averaged over space, give a #(a.embedding.dimensions)-dimensional feature vector per
image; we projected them with UMAP @mcinnes2018 and measured how strongly they
cluster by source with the silhouette score. Finally, a gradient-boosted regression
model predicted each test image's Dice from the descriptors, and exact TreeSHAP
values @lundberg2017 @lundberg2020 attributed the prediction to each descriptor. Its
accuracy was measured with group-wise cross-validation, so the attributions can be
judged against it.

= Results

== Data exploration

#figure(image(data + "/figures/dataset_overview.png", width: 92%),
  caption: [Images per source and split (left) and the distribution of per-image foreground fraction (right).]) <fig-overview>

The sources differ most in how much of each image is particle (@fig-overview,
@fig-pairplot): the mean foreground fraction is
#tested.map(s => [#pct(fg-mean(s)) for #names.at(s)]).join(", ", last: " and ")#if "cobalt" in db.source_counts [, and #pct(fg-mean("cobalt")) for Co3O4 (training only)].
Object counts, object sizes after resizing and image sizes also separate the
sources, so they are not interchangeable samples of one distribution.

#figure(image(data + "/model/figures/pairplot.png", width: 88%),
  caption: [Pairplot of per-image descriptors for every database image, coloured by source.]) <fig-pairplot>

== Training

#figure(image(data + "/model/figures/training_curve.png", width: 92%),
  caption: [Training and validation loss, and validation pixel AUC per epoch. The dashed line marks the selected epoch.]) <fig-training>

The validation AUC was highest at epoch #r.best_epoch
(#f(r.history.at(r.best_epoch - 1).at("val_auc", default: none))), and that model was kept
(@fig-training).

== Held-out test performance

#figure(
  table(
    columns: 7, align: (left, right, right, right, right, right, right),
    [*Model*], [*Pixel AUC*], [*Macro AUC*], [*EMPS AUC*], [*HRTEM AUC*], [*Co3O4 AUC*], [*Dice\@0.5*],
    ..for (key, label) in (("unet", "U-Net"), ("dummy", "Negative control (dummy)"), ("positive_control", "Positive control (noisy truth)")) {
      let m = t.at(key)
      let s = m.per_source_auc
      (label, f(m.auc), f(m.at("macro_auc", default: none)), f(s.at("emps", default: none)), f(s.at("hrtem", default: none)),
       f(s.at("cobalt", default: none)), f(m.at("dice_at_0.5", default: none)))
    },
  ),
  caption: [Held-out test metrics (#r.split_sizes.test images). The positive control checks the metric code; it is not an upper bound for the model. Co3O4 has no test images.],
) <tab-results>

The U-Net's pixel AUC on held-out groups was #f(u.auc), compared with
#f(t.dummy.auc) for the negative control (@tab-results, @fig-roc).
#if u.macro_auc != none and u.auc > u.macro_auc + 0.005 [
  Its macro AUC was lower, #f(u.macro_auc): part of the pooled AUC comes from ranking
  pixels of high-coverage sources above those of low-coverage sources, not from
  finding particles within an image.
] else if u.macro_auc != none [
  Its macro AUC was similar, #f(u.macro_auc), so the pooled value is not driven by
  differences between sources.
]
#let best = tested.sorted(key: s => u.per_source_auc.at(s)).last()
#let worst = tested.sorted(key: s => u.per_source_auc.at(s)).first()
#if tested.len() > 1 [
  Per source, the model did best on #names.at(best) (AUC #f(u.per_source_auc.at(best))) and
  worst on #names.at(worst) (#f(u.per_source_auc.at(worst))).
]
At threshold 0.5 the Dice score was #f(u.at("dice_at_0.5")); the confusion matrices
(@fig-confusion) show the
#let c = a.confusion.pooled
#let fnr = if c.tp + c.fn > 0 { c.fn / (c.tp + c.fn) } else { none }
#let fpr = if c.fp + c.tn > 0 { c.fp / (c.fp + c.tn) } else { none }
particle pixels missed (#pct(fnr) of true particle pixels) and background
pixels called particle (#pct(fpr) of background).

#figure(image(data + "/model/figures/roc.png", width: 50%),
  caption: [ROC curves on held-out test pixels.]) <fig-roc>

#figure(image(data + "/model/figures/confusion.png", width: 95%),
  caption: [Pixel confusion matrices at threshold 0.5, per source and pooled.]) <fig-confusion>

== Per-image agreement

#figure(image(data + "/model/figures/pred_vs_actual.png", width: 52%),
  caption: [Predicted versus true foreground fraction for each held-out image.]) <fig-pva>

Per held-out image, predicted and true foreground fractions
#if pva.pooled != none and pva.pooled.r2 != none [
  agreed with $R^2$ = #f(pva.pooled.r2, digits: 2) and a mean absolute error of
  #pct(pva.pooled.mae) of the image area
] else [could not be compared]
(@fig-pva)#for s in tested.filter(s => pva.at(s, default: none) != none and pva.at(s).r2 != none) [; for #names.at(s), $R^2$ = #f(pva.at(s).r2, digits: 2)].
The per-image Dice had median #f(a.per_image_dice.median) and mean
#f(a.per_image_dice.mean) over #a.per_image_dice.n images with any particle pixels
predicted or labelled. @fig-examples shows two test images per source.

#figure(image(data + "/model/figures/examples.png", width: 62%),
  caption: [Held-out test examples: input, true mask and predicted probability.]) <fig-examples>

== What the network encodes and where it fails

#figure(image(data + "/model/figures/umap.png", width: 92%),
  caption: [UMAP of the U-Net bottleneck features of every image, coloured by source (left) and partition (right).]) <fig-umap>

#let sil = a.embedding.silhouette_by_source
#if sil != none [
  The silhouette score of the network's features by source is #f(sil, digits: 2) (@fig-umap)#if sil > 0.25 [: a clear separation, so the network represents which dataset an image comes from.] else if sil > 0 [: a weak but positive separation by source.] else [: no separation by source.]
] else [
  Only one source is present, so source clustering was not measured.
]

#if shap-ok [
  #figure(image(data + "/model/figures/shap.png", width: 80%),
    caption: [SHAP values of a gradient-boosted model of per-image Dice on held-out images. Each point is an image; colour is the feature's value. Mean |SHAP| in parentheses.]) <fig-shap>

  The descriptor model explained per-image Dice with a grouped cross-validated
  $R^2$ of #f(a.shap.cv_r2, digits: 2)#if a.shap.cv_r2 > 0.2 [, so its attributions are informative.] else if a.shap.cv_r2 > 0 [; this is weak, so the attributions are suggestive only.] else [; this is no better than predicting the mean, so the attributions describe the fitted model, not a reliable effect.]
  The largest mean |SHAP| values belonged to "#a.shap.features.at(0)"
  (#f(a.shap.mean_abs_shap.at(0))) and "#a.shap.features.at(1)"
  (#f(a.shap.mean_abs_shap.at(1))) (@fig-shap).
] else [
  The SHAP analysis was skipped: #a.shap.skipped.
]

= Discussion

The U-Net clearly separates particle from background pixels on groups it never
saw, well above the negative control, whose AUC of exactly 0.5 confirms the metric.
#if calc.abs(u.auc - t.positive_control.auc) < 0.01 [
  Its pooled AUC is close to the positive control's, but that control only verifies
  that the AUC code reproduces a known value; it is not a ceiling, and a better model
  would exceed it.
] else if u.auc > t.positive_control.auc [
  Its pooled AUC exceeds the positive control's; that control only verifies the AUC
  code and is not a ceiling.
] else [
  It stays below the positive control, which verifies the AUC code with a known
  expected value.
]

The pooled AUC is the headline held-out metric, but it should not be read alone.
#if tested.len() > 1 [
  The tested sources differ in foreground fraction
  (#tested.map(s => [#names.at(s) #pct(fg-mean(s))]).join(", ")), and pooling
  rewards a model for knowing the source, so the macro AUC and per-source values in
  @tab-results are the fairer comparison.
]
Dice and the per-image coverage error (@fig-pva) are closer to what a
microscopist needs: correct particle areas.
#if sil != none and sil > 0 [
  The network's features separate by source (@fig-umap), consistent with the
  strong dataset effects reported for HRTEM segmentation @sytwu2024; a model that
  knows the dataset may not transfer to a new microscope or material.
]

*Limitations.* (i) Co3O4 is used for training only, so nothing here measures
performance on it. (ii) Every image is resized to #r.config.image_size pixels, which
shrinks small particles to a few pixels; tiling at native resolution would avoid
this. (iii) HRTEM and Co3O4 labels are binary, so touching particles merge and
instance-level metrics are not possible; EMPS lacks pixel calibration, so no sizes
are given in nanometres. (iv) The model is small, trained for #r.config.epochs epochs
on CPU with one seed and one validation fold, and the 0.5 threshold was not tuned;
the numbers carry run-to-run variance that is not estimated here. (v) The SHAP model
is fitted to #if shap-ok [#a.shap.n] else [few] test images and describes
associations, not causes.

*Conclusion and future work.* One reproducible pipeline can combine
heterogeneous microscopy datasets and train a segmentation model whose
held-out performance is checked by controls and broken down by source. Next steps
are native-resolution tiling, instance segmentation for touching particles,
several seeds and folds for confidence intervals, and a Co3O4 test set once parent
images can be identified.

= Data and code availability

Everything above is produced by `just` in the project repository
(github.com/billalgio103-glitch/Special-Topic): download → SQLite database →
safetensors → `results.json` and `analysis.json` → this Typst report. Test inputs:
`eval.safetensors` #raw(r.inputs.eval.sha256.slice(0, 12))…; training inputs:
`train.safetensors` #raw(r.inputs.train.sha256.slice(0, 12))…; PyTorch
#r.config.torch.

#bibliography("refs.yml", style: "ieee", title: "References")
