// Final presentation, built by `just` (scripts/build_report.py) from the same outputs as
// the report. Plain Typst: no packages are downloaded at build time.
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
#let names = (emps: "EMPS", hrtem: "HRTEM", cobalt: "Co3O4")
#let sources = ("emps", "hrtem", "cobalt")
#let navy = rgb("#1f3a5f")
#let accent = rgb("#d35400")

#set document(title: "Segmenting nanoparticles across three EM datasets")
#set page(paper: "presentation-16-9", margin: (x: 1.5cm, top: 1.2cm, bottom: 1.1cm),
  footer: context [
    #set text(10pt, fill: gray)
    Junyoung · EMA 5937 Final #h(1fr) #counter(page).display()
  ])
#set text(size: 19pt)
#set par(justify: false)
#show heading: set text(fill: navy)

#let slide(title, body) = {
  pagebreak(weak: true)
  block(below: 0.5em, text(25pt, weight: "bold", fill: navy, title))
  line(length: 100%, stroke: 1pt + navy.lighten(60%))
  v(0.2em)
  body
}
#let stage(label) = box(fill: navy.lighten(88%), stroke: 0.8pt + navy, inset: (x: 9pt, y: 8pt), radius: 4pt,
  text(16pt, label))
#let arrow = box(inset: (x: 4pt), text(20pt, fill: navy, sym.arrow.r))
#let big(x) = text(30pt, weight: "bold", fill: accent, x)

// ---------------------------------------------------------------- title
#align(center + horizon)[
  #text(30pt, weight: "bold", fill: navy)[Segmenting nanoparticles across three\ electron-microscopy datasets]
  #v(0.6em)
  #text(18pt)[One reproducible pipeline: download → database → U-Net → report]
  #v(1.2em)
  #text(16pt)[Junyoung · EMA 5937 Special Topic · Final presentation]
]

#slide[Why segment nanoparticles?][
  - Size and shape statistics of nanoparticles come from TEM images, and need
    every particle outlined: thousands per sample.
  - CNNs (U-Net) do this well *within* one dataset, but generalize poorly across
    microscopes, magnifications and materials (Sytwu et al., 2024).
  #v(0.6em)
  *Question:* how well does one model trained on three public datasets do on
  held-out acquisition groups, and where does it fail?
]

#slide[Data: three public datasets, #db.source_counts.values().sum() images][
  #table(
    columns: 5, align: (left, right, left, left, left), inset: 8pt, stroke: 0.5pt + gray,
    [*Source*], [*Images*], [*Files*], [*Labels*], [*Pixel size*],
    [EMPS], [#db.source_counts.at("emps", default: 0)], [PNG], [particle instances], [not stored],
    [HRTEM], [#db.source_counts.at("hrtem", default: 0)], [DM3], [binary], [DM3 header],
    [Co3O4], [#db.source_counts.at("cobalt", default: 0)], [HDF5 patches], [binary], [range only],
  )
  #v(0.4em)
  One SQLite database: `sources`, `assets`, `images`, `objects` (#db.objects particles or
  components), every file checksummed, rebuild gives the same fingerprint.
]

#slide[The whole study runs from one command: `just`][
  #v(0.8em)
  #align(center)[
    #stage[Justfile] #arrow #stage[Containerfile\ (Podman)] #arrow #stage[Makefile] #arrow
    #stage[download\ + ETL] #arrow #stage[particles.db]
    #v(0.8em)
    #arrow #stage[safetensors\ train / eval] #arrow #stage[U-Net\ training] #arrow
    #stage[results.json\ analysis.json] #arrow #stage[report.pdf\ slides.pdf]
  ]
  #v(1em)
  - Pinned base image, pinned packages, deterministic training on CPU.
  - `make` retrains only when the tensors or model code change.
  - These slides and the report read their numbers from the JSON outputs.
]

#slide[Splits: no group crosses partitions][
  #grid(columns: (1.1fr, 1fr), gutter: 1cm,
    [
      - Groups = source paper (EMPS) or acquisition folder (HRTEM); whole groups go
        to train / validation / test.
      - Co3O4 patches have no parent-image mapping: one group, training only.
      - Validation = group fold #r.config.val_fold, used only to pick the epoch.
    ],
    [
      #table(
        columns: 4, align: (left, right, right, right), inset: 7pt, stroke: 0.5pt + gray,
        [], [*EMPS*], [*HRTEM*], [*Co3O4*],
        [train file], ..sources.map(s => [#tv.files.train.per_source.at(s)]),
        [test file], ..sources.map(s => [#tv.files.eval.per_source.at(s)]),
      )
      #text(14pt)[Fit #r.split_sizes.fit · validation #r.split_sizes.validation · test #r.split_sizes.test images]
    ],
  )
]

#slide[The sources look very different][
  #grid(columns: (1.15fr, 1fr), gutter: 0.6cm,
    image(data + "/model/figures/pairplot.png", height: 10.4cm),
    [
      #v(1em)
      - Foreground fraction, object count and object size after resizing all
        separate the sources.
      - A pooled metric can be inflated by a model that simply knows which source
        an image comes from.
    ],
  )
]

#slide[Model and training][
  #grid(columns: (1fr, 1.4fr), gutter: 0.6cm,
    [
      - 3-level U-Net, width #r.config.width
      - Input #r.config.image_size × #r.config.image_size, z-scored
      - Loss: BCE + soft Dice
      - Adam, lr #r.config.lr, batch #r.config.batch_size
      - #r.config.epochs epochs, seed #r.config.seed
      - Kept epoch #r.best_epoch (best validation AUC)
    ],
    image(data + "/model/figures/training_curve.png", width: 100%),
  )
]

#let tested = sources.filter(s => s in u.per_source_auc)
#slide[Held-out test results with controls][
  #table(
    columns: 4 + tested.len(), align: (left,) + (right,) * (3 + tested.len()), inset: 9pt, stroke: 0.5pt + gray,
    [*Model*], [*Pixel AUC*], [*Macro AUC*], ..tested.map(s => [*#names.at(s) AUC*]), [*Dice\@0.5*],
    ..for (key, label) in (("unet", "U-Net"), ("dummy", "Dummy (negative)"), ("positive_control", "Noisy truth (positive)")) {
      let m = t.at(key)
      (label, f(m.auc), f(m.at("macro_auc", default: none)),
       ..tested.map(s => f(m.per_source_auc.at(s, default: none))), f(m.at("dice_at_0.5", default: none)))
    },
  )
  #v(0.5em)
  - Negative control must give exactly 0.5; positive control must hit
    #f(r.controls.positive_expected_auc). Otherwise the pipeline stops.
  - The positive control checks the metric code. It is not a ceiling.
]

#slide[ROC curves on held-out test pixels][
  #grid(columns: (1fr, 1fr), gutter: 0.8cm, align: horizon,
    image(data + "/model/figures/roc.png", height: 10cm),
    [
      - U-Net #big[#f(u.auc)] pooled
      - #f(u.macro_auc) averaged per source
      #if u.macro_auc != none and u.auc > u.macro_auc + 0.005 [- The gap comes from ranking whole sources: their particle coverage differs.]
      - Dummy #f(t.dummy.auc), noisy truth #f(t.positive_control.auc)
    ],
  )
]

#slide[Confusion matrices at threshold 0.5][
  #v(0.6em)
  #align(center, image(data + "/model/figures/confusion.png", width: 100%))
  #v(0.4em)
  Rows sum to 100%: the share of true background and true particle pixels in each predicted class.
]

#slide[Per image: predicted vs actual coverage][
  #grid(columns: (1fr, 1fr), gutter: 0.6cm, align: horizon,
    image(data + "/model/figures/pred_vs_actual.png", height: 10cm),
    [
      #let p = a.pred_vs_actual.pooled
      #if p != none and p.r2 != none [
        #big[$R^2$ = #f(p.r2, digits: 2)] \
        mean absolute error #f(100 * p.mae, digits: 1)% of image area
      ]
      #v(0.6em)
      Per-image Dice: median #f(a.per_image_dice.median), mean #f(a.per_image_dice.mean)
      (#a.per_image_dice.n images)
    ],
  )
]

#slide[Example predictions on held-out images][
  #align(center, image(data + "/model/figures/examples.png", height: 11cm))
]

#slide[The network's features cluster by source][
  #align(center, image(data + "/model/figures/umap.png", height: 9.6cm))
  #let sil = a.embedding.silhouette_by_source
  #if sil != none [Silhouette by source #f(sil, digits: 2)#if sil > 0.25 [: the model represents which dataset an image comes from.] else [.]]
]

#slide[What drives failure? SHAP on per-image Dice][
  #if "skipped" in a.shap [
    SHAP analysis skipped: #a.shap.skipped
  ] else [
    #grid(columns: (1.5fr, 1fr), gutter: 0.6cm, align: horizon,
      image(data + "/model/figures/shap.png", width: 100%),
      [
        - Largest effect: *#a.shap.features.at(0)*
        - Then: #a.shap.features.at(1)
        - Grouped CV $R^2$ of the descriptor model: #f(a.shap.cv_r2, digits: 2)#if a.shap.cv_r2 < 0.2 [ (weak)]
        - Associations, not causes
      ],
    )
  ]
]

#slide[Limitations and next steps][
  #grid(columns: (1fr, 1fr), gutter: 1cm,
    [
      *Limitations*
      - No Co3O4 test set
      - Resizing to #r.config.image_size px shrinks small particles
      - Binary labels merge touching particles
      - One seed, one fold, small CPU model
    ],
    [
      *Next steps*
      - Tile at native resolution
      - Instance segmentation
      - Several seeds/folds → confidence intervals
      - Recover Co3O4 parent images for a test set
    ],
  )
]

#slide[Take-aways][
  #v(0.6em)
  + One `just` command rebuilds everything: data, database, model, report, slides.
  + Held-out pixel AUC #big[#f(u.auc)] vs #f(t.dummy.auc) (dummy) and #f(t.positive_control.auc) (positive control).
  + Report per-source and per-image numbers too: pooling across sources flatters the model.
  #v(1.5em)
  #align(center, text(22pt, fill: navy)[Questions?])
  #align(center, text(13pt, fill: gray)[github.com/billalgio103-glitch/Special-Topic])
]
