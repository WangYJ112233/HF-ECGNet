#!/usr/bin/env Rscript
# Supplementary figures with keys s2, s4, s5 and s8 (the number in the file name), drawn in the style of the main figures.
# Files s2, s4 and s5 are Figures S2, S4 and S5 of the paper; README lists the files that are shown in the paper.
# Style: src/pipeline/7_figures_tables/paper_style.R.
# Input:  figures/data/*.csv (aggregates). lvef_scores() can read the prediction tables under outputs/3_ef/19_predictions/predictions/ for
#         distributions; only binned or smoothed aggregates are drawn, cells below 10 are left out, and nothing patient-level is written or printed.
# Output: figures/paper/supplement/figure_s{1,5,6,8}_*.{png,pdf}, 7.2 in wide.
# Usage:  Rscript src/pipeline/7_figures_tables/53_draw_paper_supplement_1.R [figure names ... | all]
#         a name is s1, s5, s6, s8, fig_s2 ..., or the file name (figure_s2_architecture_labels ...); several names may also be joined by commas.
#         Environment variable PAPER_FIG_DIR redirects the output (trial renders): files go to $PAPER_FIG_DIR/supplement. Default figures/paper.
# Every number printed in a figure is read from the data files when the figure is drawn. Text that describes the design of the network
# (panel A of figure_s2_architecture_labels) is written here.
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr); library(readr); library(scales); library(grid); library(jsonlite)
})
file_arg <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
root <- Sys.getenv("HFECGNET_DATA_ROOT", normalizePath(file.path(dirname(file_arg), "..", "..", "..")))   # data root, see README
source(file.path(dirname(file_arg), "paper_style.R"))
dat <- file.path(root, "figures", "data")
pred_dir <- file.path(root, "outputs", "3_ef", "19_predictions", "predictions")
out_supp <- file.path(Sys.getenv("PAPER_FIG_DIR", file.path(root, "figures", "paper")), "supplement")
dir.create(out_supp, showWarnings = FALSE, recursive = TRUE)

theme_set(theme_paper())
update_geom_defaults("text", list(family = FONT, colour = INK, size = T_ANN))
rd <- function(name) rename_sets(read_csv(file.path(dat, name), show_col_types = FALSE))
# Number of unlabelled MIMIC-IV ECGs used for self-supervised pre-training, read from the pre-training cache summary of the
# preprocessing that the final HF-ECGNet-EF uses.
pretrain_ecgs <- function() {
  prep <- fromJSON(file.path(root, "outputs", "3_ef", "18_recalibration", "specification_ef.json"))$config$prep
  n <- fromJSON(file.path(root, "outputs", "3_ef", "14_cache", sprintf("summary_pretrain_%s.json", prep)))$records
  if (!is.numeric(n) || length(n) != 1 || n < 1) stop("pre-training ECG count not found", call. = FALSE)
  comma(n)
}
save_supp <- function(p, name, h, w = 7.2) save_fig(p, name, w, h, out_supp)

set_labs <- c(test = "MIMIC-Inpatient test", hf_fresh = "MIMIC-Return-visit test", ed_fresh = "MIMIC-ED test",
              echonext_test = "EchoNext test", echonext_fresh = "EchoNext train/validation", pooled = "MIMIC-Inpatient + Return-visit")
set_labs2 <- c(test = "MIMIC-\nInpatient\ntest", hf_fresh = "MIMIC-\nReturn-visit\ntest", ed_fresh = "MIMIC-\nED test",
               echonext_test = "EchoNext\ntest", echonext_fresh = "EchoNext\ntrain/validation")
lvef_sets <- c("test", "hf_fresh", "echonext_test")
# ------------------------------------------------------------------ helpers for the supplementary figures
# lvef_scores(): HF-ECGNet-EF probability (recalibrated) and echocardiographic LVEF of every evaluated ECG, for distributions only (same
# rule as in 52_draw_paper_figures.R). Returns NULL when the table is missing or its size differs from `n_expected`.
lvef_scores <- function(set, n_expected = NULL) {
  f <- c(test = "lvef_test_index", hf_fresh = "lvef_test_hf_followup", echonext_test = "lvef_echonext_test", echonext_fresh = "lvef_echonext_fresh")[[set]]
  path <- file.path(pred_dir, paste0(f, ".csv.gz")); if (!file.exists(path)) return(NULL)
  d <- suppressWarnings(read_csv(path, show_col_types = FALSE, guess_max = 1e5, progress = FALSE))
  d <- d %>% transmute(label, score = ecg_v3_recal, lvef = lvef_v2) %>% filter(!is.na(label), !is.na(score))
  if (!is.null(n_expected) && nrow(d) != n_expected) { message("prediction table of ", set, " has ", nrow(d), " rows, expected ", n_expected, ": distribution not drawn"); return(NULL) }
  d
}
# band_chart(): row_chart() of paper_style.R generalised to several plot sections on one canvas and to rows of different height.
#   rows    one row per line, top to bottom: type ("head" = group heading on a tinted band, "sub" = bold sub-heading, "row"), label,
#           optional h (relative height, default 1) and head_fill, and the columns used by `marks` and `cols`
#   sects   list of plot sections, each list(x = c(left, right) on the 0-1 canvas, limits, breaks, labels, trans = "identity" | "log10",
#           title = bold text above the section)
#   marks   function(maps, r): layers for the data rows r (r has y, ymin, ymax); maps[[i]] converts values to canvas positions of section i
#   cols    text columns: list(x, col, head, hjust, colour)
band_chart <- function(rows, sects, marks, cols = list(), label_head = NULL, xlab = NULL, indent = .014, band = TRUE, grid = TRUE, size = T_AX, xlab_hjust = NULL) {
  if (!"head_fill" %in% names(rows)) rows$head_fill <- NA_character_
  if (!"h" %in% names(rows)) rows$h <- 1
  rows$h[is.na(rows$h)] <- 1
  has_sub <- any(rows$type == "sub")
  rows <- rows %>% mutate(ymax = cumsum(h), ymin = ymax - h, y = (ymin + ymax) / 2, lx = .008 + indent * c(head = 0, sub = 1, row = if (has_sub) 2 else 1)[type],
                          run = cumsum(type != "row"), alt = ave(seq_along(y), run, type, FUN = seq_along) %% 2 == 1)
  total <- sum(rows$h)
  top <- if (length(cols) || !is.null(label_head) || any(vapply(sects, function(s) !is.null(s$title), TRUE))) 1 else 0
  maps <- lapply(sects, function(s) { force(s); tr <- if (identical(s$trans, "log10")) log10 else identity
    function(v) s$x[1] + (tr(v) - tr(s$limits[1])) / (tr(s$limits[2]) - tr(s$limits[1])) * (s$x[2] - s$x[1]) })
  r <- rows %>% filter(type == "row")
  bands <- bind_rows(rows %>% filter(type == "head") %>% transmute(ymin, ymax, fill = coalesce(head_fill, HEADBAND)), if (band) r %>% filter(alt) %>% transmute(ymin, ymax, fill = BAND))
  p <- ggplot() + geom_rect(data = bands, aes(xmin = 0, xmax = 1, ymin = ymin, ymax = ymax, fill = fill)) + scale_fill_identity()
  for (i in seq_along(sects)) {
    s <- sects[[i]]
    if (grid) p <- p + geom_segment(data = expand_grid(x = maps[[i]](s$breaks), r %>% select(ymin, ymax)), aes(x = x, xend = x, y = ymin, yend = ymax), colour = GRID, linewidth = LW_GRID)
    p <- p + annotate("segment", x = maps[[i]](min(s$breaks)), xend = maps[[i]](max(s$breaks)), y = total, yend = total, colour = INK2, linewidth = LW_AXIS)
    if (!is.null(s$title)) p <- p + annotate("text", x = s$x[1], y = -.5, label = s$title, hjust = 0, size = size, fontface = "bold", colour = INK, family = FONT)
  }
  p <- p + marks(maps, r) +
    geom_text(data = rows, aes(x = lx, y = y, label = label, fontface = c(head = "bold", sub = "bold", row = "plain")[type]), hjust = 0, size = size, colour = INK, family = FONT, lineheight = .95)
  for (cc in cols) {
    hj <- if (is.null(cc$hjust)) 0 else cc$hjust
    p <- p + annotate("text", x = cc$x, y = r$y, label = r[[cc$col]], hjust = hj, size = if (is.null(cc$size)) size else cc$size, colour = if (is.null(cc$colour)) INK else cc$colour, family = FONT, lineheight = .95)
    if (!is.null(cc$head)) p <- p + annotate("text", x = cc$x, y = -.5, label = cc$head, hjust = hj, size = size, fontface = "bold", colour = INK, family = FONT, lineheight = .95)
  }
  if (!is.null(label_head)) p <- p + annotate("text", x = .008, y = -.5, label = label_head, hjust = 0, size = size, fontface = "bold", colour = INK, family = FONT)
  br <- unlist(lapply(seq_along(sects), function(i) maps[[i]](sects[[i]]$breaks)))
  bl <- unlist(lapply(sects, function(s) if (is.null(s$labels)) as.character(s$breaks) else s$labels))
  allx <- range(unlist(lapply(sects, function(s) s$x)))
  p + scale_x_continuous(limits = c(0, 1), breaks = br, labels = bl, expand = c(0, 0)) + scale_y_reverse(limits = c(total, -top), expand = c(0, 0)) +
    labs(x = xlab, y = NULL) + coord_cartesian(clip = "off") +
    theme_paper() + theme(axis.line = element_blank(), axis.text.y = element_blank(), axis.ticks.y = element_blank(),
                          axis.title.x = element_text(hjust = if (is.null(xlab_hjust)) mean(allx) else xlab_hjust), plot.margin = margin(0, 0, 0, 0))
}
# lane_marks() is in paper_style.R (shared with Figure 2F).
# tx(): text on a schematic canvas
tx <- function(x, y, label, size = T_ANN, face = "plain", col = INK, hjust = 0, vjust = .5, lh = 1.05) annotate("text", x = x, y = y, label = label, size = size, fontface = face, colour = col, hjust = hjust, vjust = vjust, lineheight = lh, family = FONT)
head_row <- function(label, fill = NA_character_, type = "head", h = 1) tibble(type = type, label = label, head_fill = fill, h = h)
pct1 <- function(x) sprintf("%.1f%%", 100 * x)
cnt <- function(n) ifelse(is.na(n) | n < 10, "<10", comma(n))
LINK <- formals(dumbbell)$link      # the grey of the dumbbell bar in paper_style.R

# ---------------------------------------------------------------- figure_s2_architecture_labels: network architecture and events per outcome
fig_s2 <- function() {
  ds <- rd("datasets.csv")
  # A: schematic of the network, on a canvas in inches. The sizes written in the cards are the design of the network, not results.
  W <- 3.2; H <- 5.86; x0 <- .04; x1 <- W - .04; xm <- W / 2
  poly <- function(d, fill, col = NA) geom_polygon(data = d, aes(x, y, group = id), fill = fill, colour = col, linewidth = LW_AXIS)
  card <- function(xa, xb, yb, yt, title, shape, role = "ai") if (role == "in") sch_card(xa, xb, yb, yt, title, fill = "white", head = SLATE[["dark"]], border = SLATE[["light"]], sub = shape) else
    sch_card(xa, xb, yb, yt, title, fill = TINT[["ai"]], head = PAL[["ai"]], sub = shape)
  down <- function(x, ya, yb) sch_arrow(x, ya - .02, x, yb + .025)
  g <- ggplot() + coord_cartesian(xlim = c(0, W), ylim = c(0, H), expand = FALSE, clip = "off") + theme_blank() + scale_fill_identity()
  # input
  yt <- H; yb <- yt - .78
  g <- g + card(x0, x1, yb, yt, "12-lead ECG", "12 × 5,000 samples", "in")
  gx <- seq(x0 + .1, x1 - .1, length.out = 27); gy <- seq(yb + .2, yt - .28, length.out = 5)
  g <- g + annotate("segment", x = gx, xend = gx, y = min(gy), yend = max(gy), colour = TINT[["ai"]], linewidth = LW_GRID) + annotate("segment", x = min(gx), xend = max(gx), y = gy, yend = gy, colour = TINT[["ai"]], linewidth = LW_GRID)
  mb <- rd("morph_beats.csv") %>% filter(level == "P50", lead == "II") %>% arrange(time_ms)
  g <- g + annotate("path", x = min(gx) + seq(0, 1, length.out = 6 * nrow(mb)) * diff(range(gx)), y = mean(range(gy)) - .03 + rep(mb$value, 6) / max(abs(mb$value)) * .12, colour = INK, linewidth = pt_lw(.55), lineend = "round", linejoin = "round") +
    tx(x0 + .1, yb + .1, "10 s at 500 Hz; each lead standardised", col = MUTED)
  # stem
  a1 <- yb; yt <- yb - .15; yb <- yt - .46
  g <- g + down(xm, a1, yt) + card(x0, x1, yb, yt, "Stem", "32 × 2,500") + tx(x0 + .1, yb + .12, "1-D convolution, kernel 15, stride 2")
  # backbone: one bar per MBConv block, grouped by stage; height falls with the stage, channels printed under each stage
  a1 <- yb; yt <- yb - .15; yb <- yt - 1.16
  g <- g + down(xm, a1, yt) + card(x0, x1, yb, yt, "EfficientNet-1D backbone", "192 × 157")
  st <- tibble(stage = 1:6, reps = c(1, 2, 2, 3, 3, 2), ch = c(32, 48, 64, 96, 160, 192), hh = seq(.21, .09, length.out = 6))
  bw <- .105; bg <- .03; sg <- .11; cyb <- yb + .56
  blocks <- st %>% rowwise() %>% reframe(stage, ch, hh, k = seq_len(reps)) %>% mutate(first = k == 1, xs = cumsum(ifelse(row_number() == 1, 0, ifelse(first, bw + sg, bw + bg))))
  bx0 <- x0 + .78 + (x1 - .1 - (x0 + .78) - (max(blocks$xs) + bw)) / 2
  bp <- bind_rows(lapply(seq_len(nrow(blocks)), function(i) rrect(bx0 + blocks$xs[i], bx0 + blocks$xs[i] + bw, cyb - blocks$hh[i], cyb + blocks$hh[i], .025, id = i)))
  sl <- blocks %>% group_by(stage, ch) %>% summarise(cx = bx0 + mean(range(xs)) + bw / 2, .groups = "drop")
  g <- g + poly(bp, PAL[["ai"]]) + tx(sl$cx, cyb - .29, sl$ch, hjust = .5) + tx(x0 + .1, cyb - .29, "Channels", col = MUTED) + tx(x0 + .1, cyb, "Blocks by\nstage", col = MUTED) +
    tx(x0 + .1, yb + .1, sprintf("%d MBConv blocks with squeeze-excitation in %d stages", sum(st$reps), nrow(st)), col = MUTED)
  # projection
  a1 <- yb; yt <- yb - .15; yb <- yt - .46
  g <- g + down(xm, a1, yt) + card(x0, x1, yb, yt, "Projection", "192 × 157") + tx(x0 + .1, yb + .12, "1 × 1 convolution to a feature sequence")
  # two branches
  a1 <- yb; yt <- yb - .18; yb <- yt - .68; xs <- 1.06; xa <- mean(c(x0, xs)); xb <- mean(c(xs + .1, x1))
  g <- g + down(xa, a1, yt) + down(xb, a1, yt) +
    card(x0, xs, yb, yt, "Mean pooling", "192") + tx(x0 + .1, yb + .23, "average over\ntime", vjust = .5) +
    card(xs + .1, x1, yb, yt, "Transformer encoder", "192") + tx(xs + .2, yb + .23, "[CLS] token + positional embedding\n3 layers × 6 heads, pre-LN, FFN 768", vjust = .5)
  # concatenation, then the two heads
  a1 <- yb; yt <- yb - .16; yb <- yt - .24
  g <- g + down(xa, a1, yt) + down(xb, a1, yt) + poly(rrect(x0, x1, yb, yt, .07), "white", PAL[["ai"]]) + tx(xm, (yb + yt) / 2, "Concatenate, 384", T_AX, "bold", hjust = .5)
  a1 <- yb; yt <- yb - .16; yb <- yt - .62; xh <- 1.42
  g <- g + down(mean(c(x0, xh)), a1, yt) + down(mean(c(xh + .1, x1)), a1, yt) +
    card(x0, xh, yb, yt, "Classification head", NULL) + tx(x0 + .1, yb + .2, "384 → 192 → 1 logit", vjust = .5) +
    sch_card(xh + .1, x1, yb, yt, "LVEF regression head", fill = "white", head = MID[["ai"]], border = MID[["ai"]], title_col = INK) +
    tx(xh + .2, yb + .2, "HF-ECGNet-EF only: auxiliary\ninterval-censored LVEF target", vjust = .5) +
    tx(x0, yb - .15, "Final models: mean of 10 members (5 folds × 2 seeds)", col = MUTED) +
    tx(x0, yb - .245, sprintf("Encoder pre-trained by masked reconstruction\nof %s unlabelled MIMIC-IV ECGs", pretrain_ecgs()), col = MUTED, vjust = 1)
  A <- g

  # B: events / patients and event rate of every outcome in the MIMIC-IV test sets (cohorts as rows, outcomes as columns)
  sets <- c("test", "hf_fresh", "ed_fresh"); tl <- c(lvef = "LVEF <50%", mortality_90d = "90-day\ndeath", mortality_365d = "365-day\ndeath")
  bd <- expand_grid(task = names(tl), set = sets) %>% left_join(ds %>% filter(set %in% sets), by = c("task", "set")) %>%
    mutate(ok = !is.na(n) & !is.na(events) & events >= 10, rate = ifelse(ok, events / n, NA_real_), set = factor(set_labs2[set], levels = rev(set_labs2[sets])), task = factor(tl[task], levels = tl))
  B <- ggplot(bd, aes(task, set)) + geom_tile(aes(fill = rate), colour = "white", linewidth = 1.3) +
    geom_text(data = bd %>% filter(ok), aes(label = pct1(rate)), size = T_BASE, fontface = "bold", vjust = -.25) +
    geom_text(data = bd %>% filter(ok), aes(label = sprintf("%s/%s", comma(events), comma(n))), vjust = 1.5, colour = MUTED) +
    geom_text(data = bd %>% filter(!ok), aes(label = "Not\nassessed"), colour = MUTED, lineheight = .95) +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(0, max(.55, max(bd$rate, na.rm = TRUE))), na.value = BAND, guide = "none") +
    scale_x_discrete(position = "top", expand = c(0, 0)) + scale_y_discrete(expand = c(0, 0)) + labs(x = NULL, y = NULL) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x = element_text(face = "bold", size = S_AXIS, lineheight = .95), axis.text.y = element_text(hjust = 0, lineheight = .95))

  p <- (panel(A, "A", "HF-ECGNet architecture") | panel(B, "B", "Events / patients by outcome and cohort")) + plot_layout(widths = c(3.3, 3.9))
  save_supp(p, "figure_s2_architecture_labels", 6.25)
}

# ---------------------------------------------------------------- figure_s4_subgroups_sensitivity: subgroups and sensitivity analyses
fig_s4 <- function() {
  # every row: the primary comparison of the paper in that subgroup or sensitivity analysis, drawn as in Figures 2B and 5B
  # (reference model, then the model of the paper; the grey bar only shows the gap) with the paired ΔAUROC (figures/data/subgroup_contrasts.csv, step 48)
  strata <- rd("strata.csv") %>% filter(!is.na(auroc)); sens <- rd("sensitivity.csv") %>% filter(!is.na(auroc))
  perf <- rd("performance.csv") %>% filter(!is.na(auroc)); ctr <- rd("subgroup_contrasts.csv")
  # sex, age and race subgroups (figures/data/subgroup_demographics.csv, step 51); in EchoNext the conventional ECG model is the version with age, sex
  # and the 4 shared measurements (conv_reduced, as in Figure 2), drawn in the conventional-model colour
  demo <- rd("subgroup_demographics.csv") %>% filter(status == "shown")
  strata <- bind_rows(strata %>% select(analysis, task, set, model, auroc),
                      demo %>% transmute(analysis, task, set, model, auroc = auroc_model),
                      demo %>% filter(!is.na(reference)) %>% transmute(analysis, task, set, model = ifelse(reference == "conv_reduced", "conv_full", reference), auroc = auroc_reference))
  ctr <- bind_rows(ctr, demo %>% filter(!is.na(delta)) %>% select(analysis, task, set, delta, ci_low, ci_high))
  perf <- bind_rows(perf, perf %>% filter(set == "echonext_test", model == "conv_reduced") %>% mutate(model = "conv_full"))
  one_row <- function(d) d %>% mutate(analysis = sub("^S9 .*", "S9 death after discharge", analysis))     # 90-day and 365-day deaths after discharge share one row
  sens <- one_row(sens); ctr <- one_row(ctr)
  tasks <- c(lvef = "LVEF <50%", mortality_90d = "90-day death", mortality_365d = "365-day death")
  pair <- list(lvef = c(ref = "conv_full", new = "ecg_v3"), mortality_90d = c(ref = "clin_clin_e", new = "fusion_v2"), mortality_365d = c(ref = "clin_clin_e", new = "fusion_v2"))
  role <- c(conv_full = "conv", clin_clin_e = "clin", ecg_v3 = "ai", fusion_v2 = "fus")
  lv <- list(limits = c(.69, .95), breaks = c(.7, .8, .9), labels = c("0.7", "0.8", "0.9")); mo <- list(limits = c(.64, .88), breaks = c(.65, .75, .85), labels = c("0.65", "0.75", "0.85"))
  sx <- list(c(.233, .328), c(.48, .575), c(.727, .822)); tx_x <- c(.335, .582, .829)     # the ΔAUROC text sits on one line to the right of each panel
  sects <- lapply(1:3, function(i) c(list(x = sx[[i]], title = tasks[[i]]), if (i == 1) lv else mo))
  wrap <- function(x) vapply(x, function(s) if (is.na(s)) NA_character_ else paste(strwrap(s, 30), collapse = "\n"), "")
  dtxt <- function(e, l, h) dci_txt(e, l, h)
  chart <- function(d, labeller, sets, h_row) {
    d <- d %>% mutate(label = wrap(labeller(analysis))) %>% filter(!is.na(label), set %in% sets)
    rows <- bind_rows(lapply(sets, function(s_) { a <- d %>% filter(set == s_) %>% distinct(analysis, label); if (!nrow(a)) return(NULL)
      bind_rows(head_row(set_labs[[s_]]), a %>% transmute(type = "row", label, set = s_, analysis, h = ifelse(grepl("\n", label), h_row, 1))) }))
    est <- bind_rows(lapply(seq_along(tasks), function(i) { pr <- pair[[names(tasks)[i]]]
      e <- d %>% filter(task == names(tasks)[i], model %in% pr) %>% select(set, analysis, model, auroc) %>% pivot_wider(names_from = model, values_from = auroc)
      if (!pr[["ref"]] %in% names(e)) e[[pr[["ref"]]]] <- NA_real_
      e %>% transmute(sect = i, set, analysis, from = .data[[pr[["ref"]]]], to = .data[[pr[["new"]]]], rf = role[[pr[["ref"]]]], rn = role[[pr[["new"]]]]) %>%
        left_join(ctr %>% filter(task == names(tasks)[i]) %>% select(set, analysis, delta, ci_low, ci_high), by = c("set", "analysis")) %>%
        mutate(txt = ifelse(is.na(delta), "—", dtxt(delta, ci_low, ci_high))) }))
    for (i in 1:3) rows[[paste0("d", i)]] <- (rows %>% left_join(est %>% filter(sect == i) %>% select(set, analysis, txt), by = c("set", "analysis")))$txt
    for (i in 1:3) rows[[paste0("d", i)]][rows$type != "row" | is.na(rows[[paste0("d", i)]])] <- ""
    overall <- bind_rows(lapply(seq_along(tasks), function(i) { pr <- pair[[names(tasks)[i]]]
      perf %>% filter(task == names(tasks)[i], set %in% sets, model %in% pr) %>% transmute(sect = i, set, rl = role[model], all = auroc) }))
    marks <- function(maps, r) { blocks <- r %>% group_by(set) %>% summarise(ya = min(ymin), yb = max(ymax), .groups = "drop")
      out <- list()
      for (i in seq_along(tasks)) {
        e <- est %>% filter(sect == i) %>% inner_join(r %>% select(set, analysis, y), by = c("set", "analysis")) %>% mutate(xf = maps[[i]](from), xt = maps[[i]](to))     # positions computed now, not when drawn
        shown <- bind_rows(e %>% filter(!is.na(from)) %>% distinct(set, rl = rf), e %>% distinct(set, rl = rn))
        o <- overall %>% filter(sect == i) %>% inner_join(blocks, by = "set") %>% semi_join(shown, by = c("set", "rl")) %>% mutate(x = maps[[i]](all))
        out <- c(out, list(geom_segment(data = o, aes(x = x, xend = x, y = ya, yend = yb, colour = MID[rl]), linewidth = LW_THIN),
          geom_segment(data = e %>% filter(!is.na(from)), aes(x = xf, xend = xt, y = y, yend = y), colour = LINK, linewidth = pt_lw(2.2), lineend = "round"),
          geom_point(data = e %>% filter(!is.na(from)), aes(x = xf, y = y, fill = PAL[rf], shape = SHAPE[rf]), colour = "white", stroke = P_STROKE, size = P_SIZE),
          geom_point(data = e, aes(x = xt, y = y, fill = PAL[rn], shape = SHAPE[rn]), colour = "white", stroke = P_STROKE, size = P_SIZE),
          scale_colour_identity(), scale_shape_identity()))
      }
      out }
    p <- band_chart(rows, sects, marks, label_head = "Cohort, analysis", xlab = "AUROC; right of each panel, paired ΔAUROC (95% CI)",
               cols = lapply(1:3, function(i) list(x = tx_x[i], col = paste0("d", i), head = "ΔAUROC", colour = INK, size = T_ANN)), size = T_AX)
    attr(p, "units") <- sum(rows$h)
    p
  }
  sub_lab <- function(a) { what <- c(admitted_for_hf = "admitted for HF", ef_unknown = "LVEF unknown at the encounter", icu_at_ecg = "in ICU at the ECG"); key <- sub("=.*", "", a); yes <- sub(".*=", "", a) == "True"
    ifelse(key %in% names(what), paste0(ifelse(yes, "", "Not "), ifelse(yes, sub("^(.)", "\\U\\1", what[key], perl = TRUE), what[key])), NA_character_) }
  sub_lab2 <- function(a) { l <- sub_lab(a); ifelse(l == "Not LVEF unknown at the encounter", "LVEF known at the encounter", l) }
  demo_lab <- c("sex=Male" = "Men", "sex=Female" = "Women", "age=<65" = "Age <65 years", "age=65–79" = "Age 65–79 years", "age=≥80" = "Age ≥80 years",
                "race=White" = "White", "race=Black" = "Black", "race=Hispanic" = "Hispanic")
  lab_A <- function(a) ifelse(a %in% names(demo_lab), unname(demo_lab[a]), sub_lab2(a))
  A <- chart(strata, lab_A, c("test", "hf_fresh", "ed_fresh", "echonext_test"), 1.6)
  sens_lab <- function(a) case_when(a == "S3 TTE only" ~ "Transthoracic echocardiograms only", a == "S3 index-stay echo only" ~ "Echocardiogram during the enrolment admission",
    grepl("^S6", a) ~ "Excluding baseline ECGs after discharge", grepl("^S9", a) ~ "Death within 90 or 365 days of discharge", TRUE ~ NA_character_)
  B <- chart(sens, sens_lab, c("test", "ed_fresh"), 1.6)
  key <- key_row(c("Conventional ECG model", "Clinical model", "HF-ECGNet-EF", "Clinical + ECG model", "Whole cohort (line in the model's colour)"), c(PAL[c("conv", "clin", "ai", "fus")], NA),
                 kind = c("point", "point", "point", "point", "ticks"), shapes = c(SHAPE[c("conv", "clin", "ai", "fus")], 21), gap = .1, ticks = list(`5` = unname(MID[c("conv", "clin", "ai", "fus")])))
  uA <- attr(A, "units") + 4.6; uB <- attr(B, "units") + 3.6     # rows plus heading, key, column titles and axis
  p <- panel(A, "A", "Subgroups", key, key_below = TRUE) / panel(B, "B", "Sensitivity analyses") + plot_layout(heights = c(uA, uB))
  save_supp(p, "figure_s4_subgroups_sensitivity", .14 * (uA + uB))
}

# ---------------------------------------------------------------- figure_s5_ntprobnp: patients with NT-proBNP measured during the enrollment hospitalization
fig_s5 <- function() {
  d <- rd("ntprobnp.csv"); au <- d %>% filter(kind == "auroc"); dl <- d %>% filter(kind == "delta")
  dtxt <- function(task_, set_, m) { r <- dl %>% filter(task == task_, set == set_, model == m); if (!nrow(r)) "" else dci_txt(r$delta, r$delta_ci_low, r$delta_ci_high) }
  # rows: one heading per outcome, one row per cohort; three models per row, each in its own lane
  build <- function(tasks, sets, models, d1, d2) bind_rows(lapply(names(tasks), function(t_) bind_rows(head_row(tasks[[t_]]), bind_rows(lapply(sets, function(s_) { a <- au %>% filter(task == t_, set == s_); if (!nrow(a)) return(NULL)
    tibble(type = "row", label = set_labs[[s_]], task = t_, set = s_, h = 2.3, n_txt = comma(a$n[1]), ev_txt = comma(a$events[1]), d1 = dtxt(t_, s_, d1), d2 = dtxt(t_, s_, d2)) })))))
  lanes <- function(r, models, cols, shapes) bind_rows(lapply(seq_along(models), function(k) r %>% select(task, set, y, h) %>% inner_join(au %>% filter(model == models[k]), by = c("task", "set")) %>%
    transmute(y, off = seq(-.3, .3, length.out = length(models))[k] * h, est = auroc, lo = auroc_ci_low, hi = auroc_ci_high, col = cols[k], shape = shapes[k])))
  # death (drawn as panel C)
  mA <- c("clin15", "clin16", "fusion16"); cA <- unname(PAL[c("clin", "bench", "fus")]); sA <- unname(SHAPE[c("clin", "bench", "fus")])
  ra <- build(c(mortality_90d = "90-day death", mortality_365d = "365-day death"), c("test", "ed_fresh"), mA, "clin16 - clin15", "fusion16 - clin16")
  secA <- list(list(x = c(.385, .615), limits = c(.6, .86), breaks = c(.6, .7, .8), labels = c("0.6", "0.7", "0.8")))
  A <- band_chart(ra, secA, function(maps, r) lane_marks(lanes(r, mA, cA, sA), maps[[1]], secA[[1]]$limits), label_head = "Outcome, cohort", xlab = "AUROC (95% CI)",
                  cols = list(list(x = .285, col = "n_txt", head = "Patients", hjust = 1), list(x = .36, col = "ev_txt", head = "Events", hjust = 1),
                              list(x = .645, col = "d1", head = "ΔAUROC, + NT-proBNP"), list(x = .82, col = "d2", head = "ΔAUROC, + ECG")))
  keyA <- key_row(c("Clinical model", "Clinical + NT-proBNP model", "Clinical + NT-proBNP + ECG model"), cA, shapes = sA, gap = .1)
  # LVEF <50% and ≤40% (drawn as panel A)
  mB <- c("ntprobnp_model", "ecg_v3", "combined"); cB <- c(PAL[["bench"]], PAL[["ai"]], RAMP$red3[3]); sB <- c(SHAPE[["bench"]], SHAPE[["ai"]], SHAPE[["fus"]])
  rb <- build(c(lvef = "LVEF <50%", lvef40 = "LVEF ≤40%"), "test", mB, "combined - ntprobnp_model", "combined - ecg_v3")
  secB <- list(list(x = c(.385, .615), limits = c(.54, .95), breaks = seq(.6, .9, .1), labels = sprintf("%.1f", seq(.6, .9, .1))))
  B <- band_chart(rb, secB, function(maps, r) lane_marks(lanes(r, mB, cB, sB), maps[[1]], secB[[1]]$limits), label_head = "Outcome, cohort", xlab = "AUROC (95% CI)",
                  cols = list(list(x = .285, col = "n_txt", head = "Patients", hjust = 1), list(x = .36, col = "ev_txt", head = "Events", hjust = 1),
                              list(x = .645, col = "d1", head = "ΔAUROC vs NT-proBNP"), list(x = .82, col = "d2", head = "ΔAUROC vs HF-ECGNet-EF")))
  keyB <- key_row(c("NT-proBNP", "HF-ECGNet-EF", "NT-proBNP + ECG model"), cB, shapes = sB, gap = .1)
  # ROC curves in MIMIC-Inpatient test patients with NT-proBNP (LVEF <50%; drawn as panel B); AUROC (95% CI) listed beside the plot
  mC <- c(ntprobnp_model = "NT-proBNP", conv_full = "Conventional ECG model", nt_conv = "NT-proBNP + conventional ECG model",
          ecg_v3 = "HF-ECGNet-EF", combined = "NT-proBNP + ECG model")
  cC <- c(ntprobnp_model = PAL[["bench"]], conv_full = PAL[["conv"]], nt_conv = "#8C510A", ecg_v3 = PAL[["ai"]], combined = RAMP$red3[3])
  rc <- rd("ntprobnp_roc.csv") %>% filter(model %in% names(mC)) %>% mutate(model = factor(model, levels = names(mC)))
  ac <- au %>% filter(task == "lvef", set == "test", model %in% names(mC)) %>% mutate(model = factor(model, levels = names(mC))) %>% arrange(model) %>%
    mutate(y = rev(seq_along(model)), lab = sub("NT-proBNP + conventional ECG model", "NT-proBNP + conventional\nECG model", mC[as.character(model)], fixed = TRUE), ci = ci_txt(auroc, auroc_ci_low, auroc_ci_high),
           dvc = c(ecg_v3 = dtxt("lvef", "test", "ecg_v3 - nt_conv"), combined = dtxt("lvef", "test", "combined - nt_conv"))[as.character(model)], dvc = ifelse(is.na(dvc), "—", dvc))     # vs NT-proBNP + conventional ECG model
  C1 <- ggplot(rc, aes(fpr, tpr, colour = model)) + annotate("segment", x = 0, xend = 1, y = 0, yend = 1, colour = REF, linewidth = LW_REF) +
    geom_line(aes(linewidth = model == "ecg_v3"), lineend = "round") + scale_colour_manual(values = cC, guide = "none") +
    scale_linewidth_manual(values = c(`TRUE` = LW_LINE * 1.15, `FALSE` = LW_THIN * 1.3), guide = "none") +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") +
    scale_x_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1")) + scale_y_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1")) +
    labs(x = "1 − specificity", y = "Sensitivity")
  C2 <- ggplot(ac) + geom_segment(aes(x = 0, xend = .07, y = y, yend = y, colour = model), linewidth = LW_LINE) + scale_colour_manual(values = cC, guide = "none") +
    geom_text(aes(x = .09, y = y, label = lab, fontface = ifelse(model == "ecg_v3", "bold", "plain")), hjust = 0, size = T_ANN, colour = INK, family = FONT, lineheight = .95) +
    geom_text(aes(x = .70, y = y, label = ci, fontface = ifelse(model == "ecg_v3", "bold", "plain")), hjust = 1, size = T_ANN, colour = INK, family = FONT) +
    geom_text(aes(x = 1, y = y, label = dvc, colour = I(ifelse(dvc == "—", MUTED, INK))), hjust = 1, size = T_ANN, family = FONT) +
    annotate("text", x = c(.70, 1), y = max(ac$y) + .6, label = c("AUROC (95% CI)", "ΔAUROC vs NT-proBNP\n+ conventional ECG\nmodel (95% CI)"), hjust = 1, vjust = 0, size = T_ANN, colour = MUTED, family = FONT, lineheight = .95) +
    coord_cartesian(xlim = c(0, 1), ylim = c(-1.5, max(ac$y) + 1.6), expand = FALSE, clip = "off") + theme_blank()
  C <- (C1 | C2) + plot_layout(widths = c(1, 1.55))
  hC <- 17
  hA <- sum(ra$h) + 3.6; hB <- sum(rb$h) + 3.6
  # panels in the order of first citation: LVEF forest (A), LVEF ROC (B), death forest (C)
  p <- panel(B, "A", "LVEF <50% and ≤40%", keyB) /
    panel(C, "B", sprintf("LVEF <50%%, MIMIC-Inpatient test (%s patients, %s with LVEF <50%%)", comma(ac$n[1]), comma(ac$events[1]))) /
    panel(A, "C", "All-cause death at 90 and 365 days", keyA) +
    plot_layout(heights = c(hB, hC, hA))
  save_supp(p, "figure_s5_ntprobnp", .135 * (hA + hB + hC) + .25)
}


# ---------------------------------------------------------------- parts_subtypes(): waveform subtypes among positive ECGs (panels A, B, D are used in figure_s8)
parts_subtypes <- function() {     # panels used in figure_s8_subtypes_recovery_index
  K <- 5
  su <- rd("subtype_summary.csv") %>% filter(k == K); bt <- rd("subtype_beats.csv") %>% filter(k == K); fl <- rd("subtype_flags.csv") %>% filter(k == K)
  fu <- rd("subtype_followup.csv") %>% filter(k == K); km_ <- rd("subtype_km.csv") %>% filter(k == K)
  nm <- su %>% filter(set == "training") %>% arrange(subtype) %>% mutate(wide = grepl("^Wide", name))
  # narrow-QRS subtypes in blue, wide-QRS subtypes in slate
  scol <- setNames(character(nrow(nm)), nm$subtype); scol[!nm$wide] <- RAMP$blue5[c(3, 2)][seq_len(sum(!nm$wide))]; scol[nm$wide] <- COHORT[seq_len(sum(nm$wide))]
  wrap_md <- function(x, w) vapply(x, function(v) paste(strwrap(v, w), collapse = "<br>"), "")
  strip <- setNames(sprintf("<span style='color:%s'>■</span> **Subtype %d**<br>%s<br><span style='color:%s;font-size:%spt'>n = %s</span>", scol[as.character(nm$subtype)], nm$subtype, wrap_md(nm$name, 24), MUTED, S_ANN, comma(nm$n)), nm$subtype)
  leads <- c("I", "II", "aVF", "V1", "V2", "V4", "V6")
  bA <- bt %>% filter(lead %in% leads) %>% mutate(lead = factor(lead, levels = leads), row = factor(strip[as.character(subtype)], levels = strip), col = scol[as.character(subtype)])
  A <- ggplot(bA, aes(time_ms, mean)) + ref_h(0) + geom_ribbon(aes(ymin = q25, ymax = q75, fill = col), alpha = .22) + geom_line(aes(colour = col), linewidth = LW_THIN, lineend = "round") +
    facet_grid(row ~ lead, scales = "free_y", switch = "y") + scale_colour_identity() + scale_fill_identity() +
    scale_x_continuous(breaks = c(-200, 0, 200, 400), labels = c(minus("-200"), "0", "200", "")) +
    scale_y_continuous(labels = lab_minus, breaks = function(l) { m <- if (max(abs(l)) > 4.4) 4 else 2; c(-m, 0, m) }) +
    labs(x = "Time from R peak (ms)", y = NULL) + theme_paper("xy") +
    theme(panel.spacing.x = unit(6, "pt"), panel.spacing.y = unit(5, "pt"), strip.placement = "outside", strip.text.x = element_text(margin = margin(2, 3, 2, 1)),
          strip.text.y.left = ggtext::element_markdown(angle = 0, size = S_AXIS, face = "plain", hjust = 0, vjust = .5, lineheight = 1.15, margin = margin(0, 6, 0, 0)), axis.text.y = element_text(size = S_ANN))
  # B: machine-read findings by subtype (positive ECGs of MIMIC-Inpatient + Return-visit)
  fo <- c(`QRS duration >=120 ms (machine)` = "QRS duration ≥120 ms", `QRS axis left of -30 degrees (machine)` = "QRS axis left of −30°", RBBB = "Right bundle branch block", LBBB = "Left bundle branch block",
          `IV conduction delay` = "Intraventricular conduction delay", `Paced rhythm` = "Paced rhythm", `Infarct statement` = "Infarct statement", `ST-T changes` = "ST-T changes", LVH = "Left ventricular hypertrophy",
          `Atrial fibrillation/flutter` = "Atrial fibrillation or flutter", `Heart rate >=100/min (machine)` = "Heart rate ≥100/min")
  fB <- fl %>% filter(finding %in% names(fo), n >= 10) %>% mutate(finding = factor(fo[finding], levels = rev(fo)), sx = factor(subtype))
  nB <- fB %>% distinct(sx, n) %>% arrange(sx)
  B <- ggplot(fB, aes(sx, finding, fill = share)) + geom_tile(width = .96, height = .9) + geom_text(aes(label = sprintf("%.0f%%", 100 * share)), size = T_AX) +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(0, 1), guide = "none") +
    scale_x_discrete(position = "top", expand = c(0, 0), labels = setNames(sprintf("**%s**<br><span style='color:%s;font-size:%spt'>%s</span>", nB$sx, MUTED, S_ANN, comma(nB$n)), nB$sx)) +
    scale_y_discrete(expand = c(0, 0)) + labs(x = "Subtype and number of ECGs", y = NULL) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x.top = ggtext::element_markdown(size = S_AXIS, lineheight = 1.1, colour = INK), axis.text.y = element_text(hjust = 0),
          axis.title.x.top = element_text(size = S_AXIS, colour = MUTED, margin = margin(b = 2)))
  # C: proportion with LVEF <50% among positive ECGs, by subtype, one facet per cohort; colours of the subtypes as in A
  cl <- c(pooled = "MIMIC-Inpatient +\nReturn-visit", echonext_test = "EchoNext\ntest")
  pv <- su %>% filter(set %in% names(cl), !is.na(lvef_lt50), n >= 10) %>% mutate(facet = factor(cl[set], levels = cl), col = scol[as.character(subtype)])
  C <- ggplot(pv, aes(subtype, lvef_lt50)) + geom_segment(aes(xend = subtype, y = lvef_lt50_ci_low, yend = lvef_lt50_ci_high, colour = col), linewidth = LW_CI) + ring_point(aes(fill = col)) +
    scale_colour_identity() + scale_fill_identity() + facet_wrap(~facet, nrow = 1) +
    scale_x_continuous(breaks = seq_len(K), limits = c(.4, K + .6), expand = c(0, 0)) + scale_y_continuous(labels = percent, limits = c(.4, 1), breaks = seq(.4, 1, .2), expand = c(0, 0)) +
    labs(x = "Subtype", y = "LVEF <50% among\npositive ECGs") + theme_paper("y") + strip_pill() + theme(panel.spacing = unit(8, "pt"))
  # D: later LVEF >=50% by subtype (ECG-positive patients with baseline LVEF <50%, MIMIC-Inpatient + Return-visit)
  kd <- km_ %>% filter(set == "pooled", direction == "recovery") %>% transmute(facet = factor("MIMIC-Inpatient + Return-visit"), group = factor(subtype, levels = nm$subtype), x = years, est = cum_incidence, lo = NA_real_, hi = NA_real_, at_risk)
  D <- cuminc_panel(kd, scol, 0:3, "Years since baseline ECG", "Cumulative incidence of\na later LVEF ≥50%", y_lim = c(0, .6), y_breaks = seq(0, .6, .2), labels = setNames(paste("Subtype", nm$subtype), nm$subtype), label_pad = .3,
                    label_gap = .085, risk_names = setNames(paste("Subtype", nm$subtype), nm$subtype))
  # E: hazard ratio for a later LVEF >=50% relative to subtype 1
  fr <- fu %>% filter(set == "pooled", direction == "recovery") %>% arrange(subtype) %>% left_join(nm %>% select(subtype, wide), by = "subtype")
  fe <- bind_rows(lapply(c(FALSE, TRUE), function(w_) bind_rows(head_row(if (w_) "Wide QRS" else "Narrow QRS"), fr %>% filter(wide == w_) %>%
    transmute(type = "row", label = paste("Subtype", subtype), est = ifelse(reference, NA, hr), lo = hr_ci_low, hi = hr_ci_high, col = scol[as.character(subtype)], ref = reference,
              ev = sprintf("%s/%s", ifelse(is.na(events) | events < 10, "<10", comma(events)), comma(n)), txt = ifelse(reference, "Reference", ci_txt(hr, hr_ci_low, hr_ci_high, 2)))))) %>% select(-h)
  limE <- c(.04, 2)
  marksE <- function(map, r) { rr <- r %>% filter(!is.na(est)); list(annotate("segment", x = map(1), xend = map(1), y = min(r$y) - .5, yend = max(r$y) + .5, colour = REF, linewidth = LW_REF),
    geom_segment(data = rr, aes(x = map(pmax(lo, limE[1])), xend = map(pmin(hi, limE[2])), y = y, yend = y, colour = col), linewidth = LW_CI), scale_colour_identity(),
    ring_point(aes(x = map(est), y = y, fill = col), rr), geom_point(data = r %>% filter(ref), aes(x = map(1), y = y, colour = col), shape = 21, fill = "white", stroke = .7, size = P_SIZE * .8)) }
  E <- row_chart(fe, c(.385, .715), limE, c(.05, .1, .2, .5, 1, 2), labels = c("0.05", "0.1", "0.2", "0.5", "1", "2"), trans = "log10", xlab = "Adjusted HR (95% CI; log scale)", marks = marksE,
                 cols = list(list(x = .37, col = "ev", head = "Events/patients", hjust = 1), list(x = .73, col = "txt", head = "HR (95% CI)")))
  list(A = A, B = B, D = D)     # C (LVEF <50% by subtype) and E (HR relative to subtype 1) are built but not returned
}

# ---------------------------------------------------------------- parts_index(): later recovery of LVEF and the ECG recovery score of positive ECGs (panel C is used in figure_s8)
feature_label <- function(x) {
  kind <- c(r_frac = "R/(R+S)", t_rel = "T/QRS amplitude", st_rel = "ST/QRS amplitude", p_rel = "P/QRS amplitude", r_time = "R-peak time", t_time = "T-peak time", notch = "QRS notches", area = "QRS net area")
  ifelse(x == "qrs_dur", "QRS duration", ifelse(x == "heart_rate", "Heart rate", paste0(kind[sub("_[^_]+$", "", x)], ", ", sub("^.*_", "", x))))
}
parts_index <- function() {     # panels used in figure_s8_subtypes_recovery_index
  gr <- rd("recovery_grid.csv"); mk <- rd("recovery_markers.csv"); ix <- rd("recovery_index.csv"); kmr <- rd("recovery_km.csv"); bt <- rd("recovery_beats.csv"); ms <- rd("recovery_measurements.csv")
  cl <- c("Training patients (out-of-fold)", "MIMIC-Inpatient + Return-visit"); cl2 <- setNames(c("Training patients", "MIMIC-Inpatient + Return-visit"), cl)
  ccol <- setNames(COHORT[c(3, 1)], cl); cshape <- setNames(COHORT_SHAPE[c(3, 1)], cl)
  # A: wide-QRS classes versus the other classes under 18 ways of subtyping: hazard ratio against the number of classes
  al <- c("k-means", "Ward hierarchical", "Gaussian mixture")
  g <- gr %>% filter(!is.na(hr), events >= 10) %>% mutate(algorithm = factor(algorithm, levels = al), ci = match(cohort, cl), x = k + c(-.13, .13)[ci])
  ylA <- c(.25, 1.6)
  endA <- g %>% filter(algorithm == al[length(al)]) %>% group_by(cohort) %>% slice_max(k, n = 1) %>% ungroup() %>% mutate(ly = exp(spread_labels(log(hr), .2)), lab = sub(" ", "\n", cl2[cohort]))
  A <- ggplot(g, aes(x, hr, group = cohort)) + ref_h(1) + geom_line(aes(colour = I(ccol[cohort])), linewidth = LW_THIN, alpha = .55) +
    geom_segment(aes(xend = x, y = pmax(hr_ci_low, ylA[1]), yend = pmin(hr_ci_high, ylA[2]), colour = I(ccol[cohort])), linewidth = LW_CI) + geom_point(aes(fill = I(ccol[cohort]), shape = I(cshape[cohort])), colour = "white", stroke = P_STROKE, size = P_SIZE) +
    geom_text(data = endA, aes(x = max(g$k) + .45, y = ly, label = lab), hjust = 0, lineheight = .92) +
    facet_wrap(~algorithm, nrow = 1) + scale_x_continuous(breaks = sort(unique(g$k)), limits = c(min(g$k) - .5, max(g$k) + .5), expand = c(0, 0)) +
    scale_y_log10(breaks = c(.25, .5, 1, 1.5), labels = c("0.25", "0.5", "1", "1.5"), limits = ylA, expand = c(0, 0)) + coord_cartesian(clip = "off") +
    labs(x = "Number of classes", y = "Adjusted HR, wide-QRS\nclasses vs the others") + theme_paper("y") + strip_pill() + theme(panel.spacing = unit(10, "pt"), plot.margin = margin(1, 62, 1, 1))
  # B: conventional readings and the ECG recovery score, two cohorts
  i <- ix %>% filter(table == "index")
  est <- bind_rows(
    mk %>% filter(marker %in% c("QRS duration >=120 ms", "QRS duration, per 10 ms", "Heart rate, per 10/min")) %>% transmute(cohort, marker, hr, lo = hr_ci_low, hi = hr_ci_high),
    i %>% transmute(cohort, marker = "index", hr, lo = hr_ci_low, hi = hr_ci_high), i %>% transmute(cohort, marker = "index_score", hr = hr_adj_score, lo = hr_adj_score_ci_low, hi = hr_adj_score_ci_high),
    i %>% transmute(cohort, marker = "index_qrs_rate", hr = hr_adj_qrs_rate, lo = hr_adj_qrs_rate_ci_low, hi = hr_adj_qrs_rate_ci_high), i %>% transmute(cohort, marker = "index_change10", hr = hr_change10, lo = hr_change10_ci_low, hi = hr_change10_ci_high)) %>% filter(!is.na(hr))
  rowsB <- bind_rows(head_row("Conventional readings", TINT[["conv"]]),
    tibble(type = "row", marker = c("QRS duration >=120 ms", "QRS duration, per 10 ms", "Heart rate, per 10/min"), label = c("QRS duration ≥120 ms vs <120 ms", "QRS duration, per 10 ms", "Heart rate, per 10/min"), h = 2.1),
    head_row("ECG recovery score, per 1 SD", TINT[["clin"]]),
    tibble(type = "row", marker = c("index", "index_score", "index_qrs_rate", "index_change10"), h = 2.1,
           label = c("Adjusted for age, sex, baseline LVEF <30%", "Also adjusted for HF-ECGNet-EF probability", "Also adjusted for QRS duration, heart rate", "Recovery as a rise of ≥10 LVEF points")))
  for (j in seq_along(cl)) rowsB[[paste0("t", j)]] <- vapply(rowsB$marker, function(m) { e <- est %>% filter(cohort == cl[j], marker == m); if (is.na(m) || !nrow(e)) "" else ci_txt(e$hr, e$lo, e$hi, 2) }, "")
  secB <- list(list(x = c(.345, .565), limits = c(.15, 10), breaks = c(.25, .5, 1, 2, 4, 8), labels = c("0.25", "0.5", "1", "2", "4", "8"), trans = "log10"))
  marksB <- function(maps, r) { d <- r %>% select(marker, y, h) %>% inner_join(est, by = "marker") %>% mutate(j = match(cohort, cl), off = c(-.2, .2)[j] * h, est = hr, col = ccol[cohort], shape = cshape[cohort])
    c(list(annotate("segment", x = maps[[1]](1), xend = maps[[1]](1), y = min(r$ymin), yend = max(r$ymax), colour = REF, linewidth = LW_REF)), lane_marks(d, maps[[1]], secB[[1]]$limits)) }
  B <- band_chart(rowsB, secB, marksB, xlab = "Adjusted HR for a later LVEF ≥50% (95% CI; log scale)",
                  cols = list(list(x = .595, col = "t1", head = cl2[[1]]), list(x = .735, col = "t2", head = sub(" + ", " +\n", cl2[[2]], fixed = TRUE))))
  keyB <- key_row(unname(cl2), ccol, shapes = cshape, gap = .1)
  # C: the 12 measurements most correlated with the score
  m <- ms %>% slice_max(abs(spearman), n = 12) %>% transmute(type = "row", label = feature_label(measurement), rho = spearman, txt = minus(sprintf("%.2f", spearman)))
  limC <- c(min(-.6, floor(min(m$rho) * 10) / 10), max(0, ceiling(max(m$rho) * 10) / 10)); brC <- seq(limC[1], limC[2], .2)
  marksC <- function(map, r) list(annotate("segment", x = map(0), xend = map(0), y = .5, yend = max(r$y) + .5, colour = REF, linewidth = LW_REF),
    geom_segment(data = r, aes(x = map(0), xend = map(rho), y = y, yend = y), colour = MID[["clin"]], linewidth = pt_lw(2.2)), ring_point(aes(x = map(rho), y = y), r, fill = RAMP$blue3[2]))
  C <- row_chart(m, c(.47, .86), limC, brC, labels = minus(sprintf("%.1f", brC)), xlab = "Spearman correlation\nwith the score", marks = marksC, label_head = "Measurement", cols = list(list(x = .995, col = "txt", head = "ρ", hjust = 1)))
  # D: later LVEF >=50% by thirds of the score
  tl <- c("Lowest third", "Middle third", "Highest third")
  kd <- kmr %>% filter(cohort %in% cl) %>% transmute(facet = factor(cl2[cohort], levels = cl2[cl %in% cohort]), group = factor(group, levels = rev(tl)), x = years, est = cum_incidence, lo = ci_low, hi = ci_high, at_risk)
  D <- cuminc_panel(kd, setNames(rev(RAMP$blue3), rev(tl)), 0:3, "Years since baseline ECG", "Cumulative incidence of\na later LVEF ≥50%", y_lim = c(0, .8), y_breaks = seq(0, .8, .2),
                    labels = setNames(c("Highest", "Middle", "Lowest"), rev(tl)), label_pad = .36, label_gap = .075)
  # E: median beats decoded along the score
  lv <- c(P5 = "5th", P25 = "25th", P50 = "50th", P75 = "75th", P95 = "95th"); li <- bt %>% distinct(level, index) %>% arrange(index); leads <- c("I", "II", "aVF", "V1", "V2", "V4", "V6")
  eb <- bt %>% filter(lead %in% leads, time_ms >= -300, time_ms <= 460) %>% mutate(lead = factor(lead, levels = leads), level = factor(level, levels = li$level))
  Ep <- ggplot(eb, aes(time_ms, value, colour = level)) + ref_h(0) + geom_line(linewidth = LW_THIN, lineend = "round") + facet_wrap(~lead, nrow = 1) +
    scale_colour_manual(values = setNames(RAMP$blue5, li$level), guide = "none") + scale_x_continuous(breaks = c(-200, 0, 200, 400), labels = lab_minus) + scale_y_continuous(labels = lab_minus) +
    labs(x = "Time from R peak (ms)", y = "Median beat (z)") + theme_paper("xy") + theme(panel.spacing = unit(7, "pt"), strip.text = element_text(margin = margin(2, 3, 2, 1)))
  E <- Ep / ramp_key(RAMP$blue5, lv[li$level], minus(sprintf("%+.1f SD", li$index)), "Percentile of the ECG recovery score", "Score value", width = .36, centre = .62) + plot_layout(heights = unit(c(1, .3), c("null", "in")))
  list(A = A, C = C)     # B, D and E are not returned: the estimates of B are in Table S7, D is Figure 3D, E extends Figure 4F
}

# ---------------------------------------------------------------- figure_s8_subtypes_recovery_index: waveform subtypes of positive ECGs and the ECG recovery score
fig_s8 <- function() {
  a <- parts_subtypes(); b <- parts_index()
  p <- panel(a$A, "A", "Mean median beat of the five subtypes") /
    ((panel(a$B, "B", "Machine-read findings by subtype") | panel(a$D, "C", "Later LVEF ≥50% by subtype")) + plot_layout(widths = c(3.55, 3.65))) /
    panel(b$C, "D", "Measurements most related to the ECG recovery score") +     # panel A of parts_index() (the 18 ways of subtyping) is not drawn in this figure
    plot_layout(heights = c(3.35, 2.9, 2.6))
  save_supp(p, "figure_s8_subtypes_recovery_index", 9.1)
}

# ---------------------------------------------------------------- command line
figs <- c(s2 = "figure_s2_architecture_labels", s4 = "figure_s4_subgroups_sensitivity",
          s5 = "figure_s5_ntprobnp", s8 = "figure_s8_subtypes_recovery_index")     # key = number in the file name; s3, s6, s7, s9, s10 and s12 are drawn by 54_draw_paper_supplement_2.R
args <- unlist(strsplit(commandArgs(TRUE), ",", fixed = TRUE))
if (!length(args) || "all" %in% args) args <- names(figs)
keys <- unique(vapply(args, function(a) { k <- sub("^fig(ure)?_", "", tolower(a)); k <- sub("_.*$", "", k); if (!k %in% names(figs)) stop("unknown figure: ", a, call. = FALSE); k }, ""))
for (k in keys) if (exists(paste0("fig_", k), mode = "function")) get(paste0("fig_", k))() else message("fig_", k, " is not defined yet")
