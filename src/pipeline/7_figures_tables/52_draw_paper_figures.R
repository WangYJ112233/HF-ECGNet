#!/usr/bin/env Rscript
# Figures of the manuscript (Circulation layout). Style: src/pipeline/7_figures_tables/paper_style.R.
# Input:  figures/data/*.csv (aggregates). Three panels also read the prediction tables under outputs/3_ef/19_predictions/predictions/ to draw
#         distributions (Figure 2E histograms, Figure 3A densities); only binned or smoothed aggregates are drawn, cells below 10 are left out,
#         and nothing patient-level is written or printed.
# Output: figures/paper/figure_{1..5}_*.{png,pdf} (main figures, 7.2 in wide) and
#         figures/paper/supplement/figure_s*_*.{png,pdf} (drawn by 53_draw_paper_supplement_1.R and 54_draw_paper_supplement_2.R; README lists
#         the files that are figures of the paper).
# Usage:  Rscript src/pipeline/7_figures_tables/52_draw_paper_figures.R [names, comma separated]
#         names: figure_1_design, figure_2_detection, ..., figure_s2_architecture_labels, ...; "main" = the five main figures; "supplement" = all supplementary figures
#         Environment variable PAPER_FIG_DIR redirects the output (for trial renders); default figures/paper.
# Every number printed in a figure is read from the data files when the figure is drawn.
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr); library(readr); library(scales); library(grid); library(jsonlite)
})
file_arg <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
root <- Sys.getenv("HFECGNET_DATA_ROOT", normalizePath(file.path(dirname(file_arg), "..", "..", "..")))   # data root, see README
source(file.path(dirname(file_arg), "paper_style.R"))
dat <- file.path(root, "figures", "data")
pred_dir <- file.path(root, "outputs", "3_ef", "19_predictions", "predictions")
out_main <- Sys.getenv("PAPER_FIG_DIR", file.path(root, "figures", "paper"))
out_supp <- file.path(out_main, "supplement")
dir.create(out_supp, showWarnings = FALSE, recursive = TRUE)
targets <- commandArgs(TRUE)
targets <- if (length(targets)) strsplit(targets[[1]], ",", fixed = TRUE)[[1]] else character()
main_names <- c("figure_1_design", "figure_2_detection", "figure_3_trajectory", "figure_4_waveform", "figure_5_prognosis_utility")
want <- function(name) !length(targets) || name %in% targets || ("main" %in% targets && name %in% main_names) ||
  ("supplement" %in% targets && grepl("^figure_s", name))

theme_set(theme_paper())
update_geom_defaults("text", list(family = FONT, colour = INK, size = T_ANN))
save_main <- function(p, name, w, h) save_fig(p, name, w, h, out_main)

rd <- function(name) rename_sets(read_csv(file.path(dat, name), show_col_types = FALSE))
# Number of unlabelled MIMIC-IV ECGs used for self-supervised pre-training, read from the pre-training cache summary of the
# preprocessing that the final HF-ECGNet-EF uses.
pretrain_ecgs <- function() {
  prep <- fromJSON(file.path(root, "outputs", "3_ef", "18_recalibration", "specification_ef.json"))$config$prep
  n <- fromJSON(file.path(root, "outputs", "3_ef", "14_cache", sprintf("summary_pretrain_%s.json", prep)))$records
  if (!is.numeric(n) || length(n) != 1 || n < 1) stop("pre-training ECG count not found", call. = FALSE)
  comma(n)
}
set_labs <- c(test = "MIMIC-Inpatient test", hf_fresh = "MIMIC-Return-visit test", ed_fresh = "MIMIC-ED test",
              echonext_test = "EchoNext test", pooled = "MIMIC-Inpatient + Return-visit")
set_labs2 <- c(test = "MIMIC-\nInpatient\ntest", hf_fresh = "MIMIC-\nReturn-visit\ntest", ed_fresh = "MIMIC-\nED test", echonext_test = "EchoNext\ntest")
lvef_sets <- c("test", "hf_fresh", "echonext_test")
mort_sets <- c("test", "ed_fresh")

# HF-ECGNet-EF probability (recalibrated) and echocardiographic LVEF of every evaluated ECG, for distributions only. Returns NULL when
# the table is missing or its size differs from `n_expected` (the figure then falls back to the summary statistics in figures/data).
lvef_scores <- function(set, n_expected = NULL) {
  f <- c(test = "lvef_test_index", hf_fresh = "lvef_test_hf_followup", echonext_test = "lvef_echonext_test")[[set]]
  path <- file.path(pred_dir, paste0(f, ".csv.gz")); if (!file.exists(path)) return(NULL)
  d <- suppressWarnings(read_csv(path, show_col_types = FALSE, guess_max = 1e5, progress = FALSE))
  d <- d %>% transmute(label, score = ecg_v3_recal, lvef = lvef_v2) %>% filter(!is.na(label), !is.na(score))
  if (!is.null(n_expected) && nrow(d) != n_expected) { message("prediction table of ", set, " has ", nrow(d), " rows, expected ", n_expected, ": distribution not drawn"); return(NULL) }
  d
}

# ---------------------------------------------------------------- Figure 1: cohorts, models, analysis framework (schematic)
# One canvas in inches (7.2 wide). Counts come from datasets.csv; bar lengths are proportional to them on one scale; the ECG strip is the
# decoded median beat of morph_beats.csv repeated. Pictograms are drawings, not data.
fig_1 <- function() {
  ds <- rd("datasets.csv"); W <- 7.2; H <- 6.52
  n_raw <- function(task_, set_) { v <- ds$n[ds$task == task_ & ds$set == set_]; if (length(v)) v[1] else NA_real_ }
  n_of <- function(task_, set_) { v <- n_raw(task_, set_); if (!is.na(v) && v >= 10) comma(v) else "<10" }
  pair <- function(a, b) if (identical(a, b)) a else paste0(a, " / ", b)
  tx <- function(x, y, label, size = T_ANN, face = "plain", col = INK, hjust = 0, vjust = .5, lh = 1.05) annotate("text", x = x, y = y, label = label, size = size, fontface = face, colour = col, hjust = hjust, vjust = vjust, lineheight = lh, family = FONT)
  poly <- function(d, fill, col = NA, lw = LW_AXIS) geom_polygon(data = d, aes(x, y, group = id), fill = fill, colour = col, linewidth = lw)
  path <- function(x, y, col = INK2, lw = LW_AXIS * 1.3, ...) annotate("path", x = x, y = y, colour = col, linewidth = lw, lineend = "round", linejoin = "round", ...)
  ptag <- function(letter, heading, y) list(tx(.02, y, letter, S_TAG / .pt, "bold", vjust = 1), tx(.27, y - .035, heading, S_HEAD / .pt, "bold", vjust = 1))
  g <- ggplot() + coord_cartesian(xlim = c(0, W), ylim = c(0, H), expand = FALSE, clip = "off") + theme_blank()

  # ---- A: cohorts
  yA <- H - .02; top <- yA - .30; bot <- top - 1.87
  s <- 3.72 / (n_raw("LVEF", "Training pool (patients)") + n_raw("LVEF", "MIMIC validation") + n_raw("lvef", "test") + n_raw("lvef", "hf_fresh"))    # inches per patient, all bars
  role_fill <- c(train = SLATE[["dark"]], val = SLATE[["mid"]], test = SLATE[["light"]])
  g <- g + ptag("A", "Cohorts", yA) +
    sch_card(.05, 4.93, bot, top, "Development cohort: MIMIC-IV", fill = SLATE[["tint"]], head = SLATE[["dark"]], sub = "split by patient") +
    sch_card(5.05, 7.15, bot, top, "External validation", fill = SLATE[["tint"]], head = SLATE[["dark"]], sub = "evaluation only")
  split_bar <- function(yb, segs, side, inside, below = NULL, h = .15, x0 = 1.08) {
    segs <- segs %>% mutate(w = n * s, x1 = x0 + cumsum(w) + (row_number() - 1) * .012, xs = x1 - w, cx = (xs + x1) / 2)
    out <- list(geom_rect(data = segs, aes(xmin = xs, xmax = x1, ymin = yb, ymax = yb + h, fill = fill)),
                tx(segs$xs[1] + .06, yb + h / 2, inside, col = "white"))
    if (!is.null(below)) out <- c(out, list(tx(segs$xs[1], yb - .085, below, col = MUTED)))
    sm <- segs[-1, ]; k <- nrow(sm); sm$lev <- if (side == "left") seq_len(k) else rev(seq_len(k)); sm$yl <- yb + h + .12 + (sm$lev - 1) * .135; d <- if (side == "left") -1 else 1
    c(out, list(annotate("segment", x = sm$cx, xend = sm$cx, y = yb + h + .015, yend = sm$yl, colour = INK2, linewidth = LW_GRID),
                annotate("segment", x = sm$cx, xend = sm$cx + d * .05, y = sm$yl, yend = sm$yl, colour = INK2, linewidth = LW_GRID),
                tx(sm$cx + d * .075, sm$yl, sm$lab, hjust = if (side == "left") 1 else 0)))
  }
  y1 <- top - .86; y2 <- top - 1.50
  lv_segs <- tibble(n = c(n_raw("LVEF", "Training pool (patients)"), n_raw("LVEF", "MIMIC validation"), n_raw("lvef", "test"), n_raw("lvef", "hf_fresh")), fill = role_fill[c("train", "val", "test", "test")],
                    lab = c("", paste("Validation", n_of("LVEF", "MIMIC validation")), paste("Inpatient test", n_of("lvef", "test")), paste("Return-visit test", n_of("lvef", "hf_fresh"))))
  mo_segs <- tibble(n = c(n_raw("mortality", "Training (patients)"), n_raw("mortality_90d", "MIMIC validation"), n_raw("mortality_90d", "test"), n_raw("mortality_90d", "ed_fresh")), fill = role_fill[c("train", "val", "test", "test")],
                    lab = c("", paste("Validation", pair(n_of("mortality_90d", "MIMIC validation"), n_of("mortality_365d", "MIMIC validation"))),
                            paste("Inpatient test", pair(n_of("mortality_90d", "test"), n_of("mortality_365d", "test"))), paste("ED test", pair(n_of("mortality_90d", "ed_fresh"), n_of("mortality_365d", "ed_fresh")))))
  g <- g + scale_fill_identity() +
    tx(.15, y1 + .075, "LVEF <50%", T_AX, "bold") + tx(.15, y1 - .075, "patients", col = MUTED) +
    split_bar(y1, lv_segs, "left", sprintf("Training  %s patients  ·  %s ECG–echocardiogram pairs", n_of("LVEF", "Training pool (patients)"), n_of("LVEF", "Training pool (ECGs)"))) +
    tx(.15, y2 + .075, "Death", T_AX, "bold") + tx(.15, y2 - .075, "by 90 / 365 days", col = MUTED) +
    split_bar(y2, mo_segs, "right", sprintf("Training  %s", n_of("mortality", "Training (patients)")), sprintf("%s ECGs", n_of("mortality", "Training (ECGs)")))
  kx <- c(1.08, 1.78, 3.86); ky <- bot + .13
  g <- g + annotate("point", x = kx, y = ky, shape = 15, colour = unname(role_fill), size = 2.3) +
    tx(kx + .08, ky, c("Training", "Validation: recalibration, stacking, thresholds", "Test: evaluation"))
  # external cohort: bar on the same scale
  ext_bar <- function(x0, y, n, label) list(annotate("rect", xmin = x0, xmax = x0 + n * s, ymin = y - .055, ymax = y + .055, fill = role_fill[["test"]]), tx(x0 + n * s + .06, y, label))
  ex <- 5.17; bx <- 5.98
  # two-line row label as in the development card: name, then the unit in muted ink
  ext_row <- function(y, lab, unit) list(tx(ex, y + .055, lab), tx(ex, y - .07, unit, col = MUTED))
  ey <- y1 + .075     # level with the LVEF bar of the development card
  g <- g + tx(ex, ey + .26, "EchoNext", T_AX, "bold") + tx(ex + .72, ey + .26, "United States", col = MUTED) +
    ext_row(ey, "LVEF <50%", "ECGs") + ext_bar(bx, ey, n_raw("lvef", "echonext_test"), n_of("lvef", "echonext_test"))

  # ---- B: models
  yB <- bot - .13; bt <- yB - .30; bb <- bt - 1.62
  g <- g + ptag("B", "Models", yB)
  # 12-lead ECG card with a drawn strip (median beat repeated)
  ex0 <- .05; ex1 <- 1.55
  g <- g + sch_card(ex0, ex1, bb, bt, "12-lead ECG", fill = "white", head = SLATE[["dark"]], border = SLATE[["light"]], sub = "10 s, 500 Hz")
  grid_x <- seq(ex0 + .1, ex1 - .1, length.out = 15); grid_y <- seq(bb + .08, bt - .30, length.out = 13)
  g <- g + annotate("segment", x = grid_x, xend = grid_x, y = min(grid_y), yend = max(grid_y), colour = "#F3E6E4", linewidth = LW_GRID) +
    annotate("segment", x = min(grid_x), xend = max(grid_x), y = grid_y, yend = grid_y, colour = "#F3E6E4", linewidth = LW_GRID)
  mb <- rd("morph_beats.csv") %>% filter(level == "P50"); strip_leads <- c("I", "II", "V1", "V5"); amp <- max(abs(mb$value[mb$lead %in% strip_leads]))
  for (i in seq_along(strip_leads)) {
    b <- mb %>% filter(lead == strip_leads[i]) %>% arrange(time_ms); nb <- nrow(b); yy <- rep(b$value, 3); xx <- seq(0, 1, length.out = 3 * nb); yc <- max(grid_y) - (i - .5) * diff(range(grid_y)) / length(strip_leads)
    g <- g + path(min(grid_x) + .2 + xx * (diff(range(grid_x)) - .2), yc + yy / amp * .13, col = INK, lw = pt_lw(.55)) + tx(min(grid_x) + .02, yc + .06, strip_leads[i], col = MUTED)
  }
  # encoder card (stack of cards = ensemble)
  nx0 <- 1.90; nx1 <- 4.12
  for (o in c(.07, .035)) g <- g + poly(rrect(nx0 + o, nx1 + o, bb + o, bt + o, .07), MID[["ai"]])
  g <- g + sch_card(nx0, nx1, bb, bt, "HF-ECGNet", fill = TINT[["ai"]], head = PAL[["ai"]], sub = "ensemble of 10")
  cy <- bb + 1.0
  conv <- tibble(i = 1:4, x0 = nx0 + .14 + (i - 1) * .2, h = c(.34, .275, .21, .15))
  conv_poly <- bind_rows(lapply(seq_len(nrow(conv)), function(i) rrect(conv$x0[i], conv$x0[i] + .15, cy - conv$h[i], cy + conv$h[i], .03, id = i)))
  tr <- bind_rows(lapply(1:3, function(i) rrect(nx0 + 1.22, nx0 + 2.06, cy + .24 - (i - 1) * .24 - .085, cy + .24 - (i - 1) * .24 + .085, .04, id = i)))
  g <- g + poly(conv_poly, PAL[["ai"]]) + poly(tr, "white", PAL[["ai"]], LW_AXIS * 1.3) +
    tx(nx0 + 1.64, cy + c(.24, 0, -.24), "self-attention", col = PAL[["ai"]], hjust = .5) +
    sch_arrow(nx0 + .94, cy, nx0 + 1.19, cy, PAL[["ai"]]) +
    tx(nx0 + .52, bb + .54, "EfficientNet-1D", hjust = .5, face = "bold") + tx(nx0 + 1.64, bb + .54, "Transformer encoder", hjust = .5, face = "bold") +
    tx(nx0 + .1, bb + .22, sprintf("Pre-trained by masked reconstruction\nof %s unlabelled MIMIC-IV ECGs", pretrain_ecgs()), col = MUTED) +
    sch_arrow(ex1 + .04, (bt + bb) / 2, nx0 - .04, (bt + bb) / 2)
  # heads and tabular models
  hx0 <- 4.55; hx1 <- 5.74; cx0 <- 5.97; cx1 <- 7.15; ch <- .72; ym1 <- bt - ch / 2; ym2 <- bb + ch / 2
  g <- g + sch_card(hx0, hx1, bt - ch, bt, "HF-ECGNet-EF", fill = TINT[["ai"]], head = PAL[["ai"]]) + tx(hx0 + .08, bt - .36, "LVEF <50%", T_AX, "bold") +
    tx(hx0 + .08, bt - .56, "with auxiliary interval-\ncensored LVEF regression", col = MUTED, lh = .95) +
    sch_card(hx0, hx1, bb, bb + ch, "HF-ECGNet-Mort", fill = TINT[["ai"]], head = PAL[["ai"]]) + tx(hx0 + .08, bb + ch - .36, "Death", T_AX, "bold") + tx(hx0 + .08, bb + ch - .54, "within 90 and 365 days", col = MUTED) +
    sch_card(cx0, cx1, bt - ch, bt, "Clinical model", fill = TINT[["clin"]], head = PAL[["clin"]]) + tx(cx0 + .08, bt - .36, "EFFECT-HF based", T_AX, "bold") + tx(cx0 + .08, bt - .56, "death within 90\nand 365 days", col = MUTED, lh = .95) +
    sch_card(cx0, cx1, bb, bb + ch, "Clinical + ECG model", fill = TINT[["fus"]], head = PAL[["fus"]]) + tx(cx0 + .08, bb + ch - .36, "Stacked model", T_AX, "bold") + tx(cx0 + .08, bb + ch - .56, "Clinical model +\nHF-ECGNet-Mort", col = MUTED, lh = .95) +
    sch_elbow(nx1 + .1, (bt + bb) / 2, hx0 - .04, ym1, xmid = (nx1 + .07 + hx0) / 2 + .02) + sch_elbow(nx1 + .1, (bt + bb) / 2, hx0 - .04, ym2, xmid = (nx1 + .07 + hx0) / 2 + .02) +
    sch_arrow(hx1 + .03, ym2, cx0 - .04, ym2) + sch_arrow((cx0 + cx1) / 2, bt - ch - .03, (cx0 + cx1) / 2, bb + ch + .04)

  # ---- C: analysis framework on a timeline
  yC <- bb - .14; g <- g + ptag("C", "Analysis framework", yC)
  ty <- yC - .68; t0 <- .62; te <- c(2.55, 3.05, 3.7, 4.3); td <- c(5.75, 6.55)
  badge <- function(x, y, k, col) list(annotate("point", x = x, y = y, shape = 21, size = 3.6, fill = col, colour = "white", stroke = .4), tx(x, y, k, col = "white", face = "bold", hjust = .5))
  g <- g + annotate("segment", x = .3, xend = 7.0, y = ty, yend = ty, colour = INK2, linewidth = pt_lw(.8), arrow = arrow(length = unit(1.5, "mm"), type = "closed", angle = 22)) +
    annotate("rect", xmin = te[1] - .18, xmax = te[4] + .18, ymin = ty - .06, ymax = ty + .06, fill = TINT[["clin"]]) +
    annotate("point", x = t0, y = ty, shape = 21, size = 3, fill = INK, colour = "white", stroke = .5) +
    annotate("point", x = te, y = ty, shape = 23, size = 2.2, fill = "white", colour = INK2, stroke = .6) +
    annotate("segment", x = td, xend = td, y = ty - .07, yend = ty + .07, colour = INK2, linewidth = pt_lw(.9)) +
    tx(t0 - .3, ty + .33, "Baseline ECG and echocardiogram", T_AX, "bold") + tx(t0 - .3, ty + .18, "within 24 h", col = MUTED) +
    tx(te[1] - .18, ty + .33, "Later echocardiograms", T_AX, "bold") + tx(te[1] - .18, ty + .18, "more than 30 days after the ECG", col = MUTED) +
    tx(td[1] - .12, ty + .33, "Death from any cause", T_AX, "bold") + tx(td, ty + .18, c("90 days", "365 days"), col = MUTED, hjust = .5) +
    badge(t0 - .09, ty - .2, "1", PAL[["ai"]]) + badge(t0 + .12, ty - .2, "3", PAL[["ai"]]) + badge(mean(te), ty - .2, "2", PAL[["ai"]]) + badge(mean(td), ty - .2, "4", PAL[["fus"]])
  qx0 <- c(.05, 1.84, 3.63, 5.42); qw <- 1.73; qt <- ty - .42; qb <- .06
  q <- tibble(x0 = qx0, k = 1:4, title = c("Detection", "Trajectory", "Waveform basis", "Prognosis and utility"), role = c("ai", "ai", "ai", "fus"),
              body = c("LVEF <50% at the\ntime of the ECG", "Later decline or\nrecovery of LVEF", "What the network\nreads in the ECG", "Death, net benefit,\noperating point"), fig = paste("Figure", 2:5))
  for (i in 1:4) g <- g + sch_card(q$x0[i], q$x0[i] + qw, qb, qt, paste0(q$k[i], "   ", q$title[i]), fill = TINT[[q$role[i]]], head = PAL[[q$role[i]]], sub = q$fig[i]) +
    tx(q$x0[i] + .09, qt - .34, q$body[i], vjust = 1, lh = 1.1)
  # pictograms (drawings)
  px <- qx0 + qw - .78; pw <- .66; py <- qb + .1; phh <- .62
  axes <- function(i) path(c(px[i], px[i], px[i] + pw), c(py + phh, py, py), col = INK2, lw = LW_AXIS)
  u <- seq(0, 1, length.out = 60)
  g <- g + axes(1) + path(px[1] + c(0, pw), py + c(0, phh), col = REF, lw = LW_GRID) + path(px[1] + pw * u, py + phh * (1 - (1 - u)^3.2)^(1 / 1.6), col = PAL[["ai"]], lw = LW_LINE) +
    axes(2) + path(px[2] + pw * u, py + phh * (.62 - .42 * u^1.4), col = PAL[["ai"]], lw = LW_LINE) + path(px[2] + pw * u, py + phh * (.62 + .28 * u^1.2), col = PAL[["clin"]], lw = LW_LINE) +
    annotate("point", x = px[2], y = py + phh * .62, shape = 21, fill = INK, colour = "white", size = 1.6, stroke = .4)
  beat <- function(v) .10 * exp(-((v - .18) / .035)^2) - .12 * exp(-((v - .36) / .012)^2) + .95 * exp(-((v - .40) / .016)^2) - .22 * exp(-((v - .44) / .014)^2) - .05 * (v > .47 & v < .62) + .22 * exp(-((v - .70) / .07)^2)
  bu <- seq(.05, .95, length.out = 240); by <- py + .12 + phh * .72 * beat(bu); st <- bu > .47 & bu < .86
  g <- g + annotate("rect", xmin = px[3] + pw * .47, xmax = px[3] + pw * .86, ymin = py, ymax = py + phh, fill = MID[["ai"]], alpha = .55) +
    path(px[3] + pw * bu, by, col = INK, lw = LW_THIN) + path(px[3] + pw * bu[st], by[st], col = PAL[["ai"]], lw = LW_LINE)
  stp <- function(a) { xs <- seq(0, 1, length.out = 9); list(x = rep(xs, each = 2)[-1], y = rep(1 - a * xs^.6, each = 2)[-18]) }
  g <- g + axes(4)
  for (j in 1:3) { sj <- stp(c(.08, .28, .62)[j]); g <- g + path(px[4] + pw * sj$x, py + phh * sj$y * .97, col = RAMP$purple3[j], lw = LW_LINE) }
  save_main(g, "figure_1_design", W, H)
}
if (want("figure_1_design")) fig_1()

# ---------------------------------------------------------------- Figure 2: detection of LVEF <50%
fig_2 <- function() {
  perf <- rd("performance.csv") %>% filter(!is.na(auroc)); roc <- rd("roc_curves.csv"); con <- rd("contrasts.csv"); cal <- rd("calibration_deciles.csv")
  role_of <- c(ecg_v3 = "ai", conv_full = "conv", conv_reduced = "conv", age_sex_v3 = "agesex")
  role_lab <- c(ai = "HF-ECGNet-EF", conv = "Conventional ECG model", agesex = "Age–sex model")
  n_set <- perf %>% filter(task == "lvef", model == "ecg_v3", set %in% lvef_sets) %>% transmute(set, n, events)
  # cohort header: bold name + muted "events / n"
  hdr <- setNames(vapply(lvef_sets, function(s) { r <- n_set[n_set$set == s, ]; facet_md(set_labs[[s]], sprintf("LVEF <50%%: %s of %s", comma(r$events), comma(r$n))) }, ""), lvef_sets)
  keep <- function(d) d %>% filter(task == "lvef", set %in% lvef_sets, model %in% c("ecg_v3", "age_sex_v3") | (model == "conv_full" & set != "echonext_test") | (model == "conv_reduced" & set == "echonext_test")) %>%
    mutate(role = factor(role_of[model], levels = names(role_lab)), set = factor(hdr[set], levels = hdr))
  # A: ROC curves; the HF-ECGNet-EF curve is filled to the diagonal-free baseline; AUROC (95% CI) keyed by a short line in the series colour
  r <- keep(roc)
  a <- keep(perf) %>% group_by(set) %>% arrange(desc(role), .by_group = TRUE) %>% mutate(y = .055 + .095 * (row_number() - 1)) %>% ungroup() %>%
    mutate(lab = ci_txt(auroc, auroc_ci_low, auroc_ci_high))
  ah <- a %>% group_by(set) %>% summarise(y = max(y) + .095, .groups = "drop")
  A <- ggplot(r, aes(fpr, tpr, colour = role)) +
    geom_ribbon(data = r %>% filter(role == "ai"), aes(ymin = fpr, ymax = pmax(tpr, fpr)), fill = PAL[["ai"]], alpha = .08, colour = NA, show.legend = FALSE) +
    annotate("segment", x = 0, xend = 1, y = 0, yend = 1, colour = REF, linewidth = LW_REF) +
    geom_line(aes(linewidth = role), lineend = "round") +
    geom_segment(data = a, aes(x = .295, xend = .355, y = y, yend = y), linewidth = LW_LINE, show.legend = FALSE) +
    geom_text(data = a, aes(x = .985, y = y, label = lab, fontface = ifelse(role == "ai", "bold", "plain")), hjust = 1, colour = INK, show.legend = FALSE) +
    geom_text(data = ah, aes(x = .985, y = y, label = "AUROC (95% CI)"), hjust = 1, colour = MUTED, inherit.aes = FALSE) +
    facet_wrap(~set, nrow = 1) + scale_colour_manual(values = PAL[names(role_lab)], guide = "none") +
    scale_linewidth_manual(values = c(ai = LW_LINE * 1.15, conv = LW_THIN, agesex = LW_THIN), guide = "none") +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") +
    scale_x_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1")) + scale_y_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1")) +
    labs(x = "1 − specificity", y = "Sensitivity") + strip_md() + theme(panel.spacing = unit(13, "pt"))
  keyA <- key_row(unname(role_lab), PAL[names(role_lab)], kind = "line")

  # B: paired AUROCs, comparator -> HF-ECGNet-EF; the difference and its CI are printed
  lc <- rd("lvef_clinical.csv"); nt <- rd("ntprobnp.csv") %>% filter(task == "lvef")
  au <- function(set_, model_) perf$auroc[perf$task == "lvef" & perf$set == set_ & perf$model == model_]
  head_ <- function(label, role) tibble(type = "head", label = label, head_fill = TINT[[role]])
  row <- function(label, from, to, d, lo, hi, role) tibble(type = "row", label = label, from = from, to = to, col_from = PAL[[role]], col_to = PAL[["ai"]], txt = dci_txt(d, lo, hi))
  r_conv <- function(label, s, m) { c_ <- con %>% filter(task == "lvef", set == s, contrast == paste0("ecg_v3_minus_", m)); row(label, au(s, m), au(s, "ecg_v3"), c_$delta, c_$ci_low, c_$ci_high, "conv") }
  r_clin <- function(s) { a_ <- lc %>% filter(set == s, kind == "auroc"); d_ <- lc %>% filter(set == s, kind == "delta", model == "ecg - clinical")
    row(set_labs[[s]], a_$auroc[a_$model == "clinical"], a_$auroc[a_$model == "ecg"], d_$delta, d_$delta_ci_low, d_$delta_ci_high, "clin") }
  r_nt <- function(s) { a_ <- nt %>% filter(set == s, kind == "auroc"); d_ <- nt %>% filter(set == s, kind == "delta", model == "ecg_v3 - ntprobnp_model")
    row(set_labs[[s]], a_$auroc[a_$model == "ntprobnp_model"], a_$auroc[a_$model == "ecg_v3"], d_$delta, d_$delta_ci_low, d_$delta_ci_high, "bench") }
  r_ntc <- function(label) { a_ <- nt %>% filter(set == "test", kind == "auroc"); d_ <- nt %>% filter(set == "test", kind == "delta", model == "ecg_v3 - nt_conv")
    row(label, a_$auroc[a_$model == "nt_conv"], a_$auroc[a_$model == "ecg_v3"], d_$delta, d_$delta_ci_low, d_$delta_ci_high, "bench") }
  fb <- bind_rows(
    head_("Conventional ECG model", "conv"),
    r_conv("MIMIC-Inpatient test*", "test", "conv_full"), r_conv("MIMIC-Return-visit test", "hf_fresh", "conv_full"), r_conv("EchoNext test", "echonext_test", "conv_reduced"),
    head_("Clinical model", "clin"), r_clin("test"),
    head_("NT-proBNP", "bench"), r_nt("test"),
    head_("NT-proBNP + conventional ECG model", "bench"), r_ntc(sprintf("MIMIC-Inpatient test (n=%s)", comma(nt$n[nt$set == "test" & nt$model == "nt_conv"][1]))))
  sectB <- c(.385, .715)
  B <- dumbbell(fb, sectB, c(.45, .95), c(.55, .6, .7, .8, .9), "AUROC", "ΔAUROC (95% CI)", labels = c("", "0.6", "0.7", "0.8", "0.9"), txt_x = .745, label_head = "Comparator, cohort") +
    annotate("point", x = sectB[1] + c(.010, .026, .042), y = 0, shape = 21, fill = PAL[c("conv", "clin", "bench")], colour = "white", stroke = P_STROKE, size = P_SIZE * .9) +
    annotate("text", x = sectB[1] + .058, y = 0, label = "Comparator", hjust = 0, size = T_ANN) +
    annotate("point", x = sectB[1] + .185, y = 0, shape = 21, fill = PAL[["ai"]], colour = "white", stroke = P_STROKE, size = P_SIZE) +
    annotate("text", x = sectB[1] + .201, y = 0, label = "HF-ECGNet-EF", hjust = 0, size = T_ANN)

  # C: the same output evaluated at three LVEF cut-offs: annotated tiles (AUROC, CI, events / n)
  cut_lab <- c(lvef = "<50%", lvef40 = "≤40%", lvef35 = "≤35%")
  cd <- perf %>% filter(task %in% names(cut_lab), model == "ecg_v3", set %in% lvef_sets) %>%
    mutate(set = factor(set_labs2[set], levels = rev(set_labs2[lvef_sets])), cut = factor(cut_lab[task], levels = cut_lab))
  C <- ggplot(cd, aes(cut, set, fill = auroc)) + geom_tile(colour = "white", linewidth = 1.3) +
    geom_text(aes(label = sprintf("%.3f", auroc)), size = T_BASE, fontface = "bold", vjust = -.75) +
    geom_text(aes(label = sprintf("(%.3f–%.3f)", auroc_ci_low, auroc_ci_high)), vjust = .65) +
    geom_text(aes(label = sprintf("%s/%s", comma(events), comma(n))), vjust = 2.15, colour = "#5C5C5C") +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(min(.75, min(cd$auroc)), max(.93, max(cd$auroc))), guide = "none") +
    scale_x_discrete(position = "top", expand = c(0, 0)) + scale_y_discrete(expand = c(0, 0)) + labs(x = NULL, y = NULL) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x = element_text(face = "bold", size = S_STRIP), axis.text.y = element_text(hjust = 0, lineheight = .95),
          axis.title.x = element_text(size = S_AXIS, colour = MUTED, margin = margin(b = 1)))

  # D: by machine-read ECG finding (MIMIC-Inpatient test): Conventional ECG -> HF-ECGNet-EF, each with its 95% CI
  fs <- rd("finding_subgroups.csv")
  grp <- c(all = "All", no_major = "No major abnormality", qrs120 = "QRS ≥120 ms", flag_lbbb = "LBBB", flag_af = "AF/flutter", flag_infarct = "Infarct statement", hr100 = "Heart rate ≥100/min")
  fd <- fs %>% filter(group %in% names(grp), events >= 10, n - events >= 10) %>% mutate(ord = match(group, names(grp))) %>% arrange(ord) %>%
    transmute(type = "row", label = grp[group], cnt = sprintf("%s/%s", comma(events), comma(n)), from = auroc_conv, from_lo = conv_ci_low, from_hi = conv_ci_high, to = auroc_v3, to_lo = v3_ci_low, to_hi = v3_ci_high,
              col_from = PAL[["conv"]], col_to = PAL[["ai"]], shape_from = SHAPE[["conv"]], shape_to = SHAPE[["ai"]])
  sectD <- c(.57, .97)
  D <- dumbbell(fd, sectD, c(.4, 1), seq(.4, 1, .1), "AUROC (95% CI)", labels = c("0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"), whiskers = TRUE, label_head = "MIMIC-Inpatient test") +
    annotate("text", x = .545, y = c(0, fd %>% mutate(y = row_number()) %>% pull(y)), label = c("LVEF <50% / n", fd$cnt), hjust = 1, size = c(T_AX, rep(T_ANN, nrow(fd))), colour = c(INK, rep(MUTED, nrow(fd))),
             fontface = c("bold", rep("plain", nrow(fd))))
  keyD <- key_row(c("HF-ECGNet-EF", "Conventional ECG model"), PAL[c("ai", "conv")], shapes = SHAPE[c("ai", "conv")])

  # E: calibration by decile after recalibration on the validation set, with the distribution of predicted probabilities
  cs <- rd("calibration.csv") %>% filter(task == "lvef", model == "ecg_v3_recal", set %in% lvef_sets)
  fE <- function(s) factor(set_labs2[s], levels = set_labs2[lvef_sets])
  ce <- cal %>% filter(task == "lvef", model == "ecg_v3_recal", set %in% lvef_sets, n >= 10) %>% transmute(facet = fE(set), predicted, observed, low, high)
  note <- cs %>% transmute(facet = fE(set), label = sprintf("Slope **%.2f**<br>O:E **%.2f**", cal_slope, o_e))     # calibration slope and observed-to-expected ratio
  hist <- bind_rows(lapply(lvef_sets, function(s) { d <- lvef_scores(s, n_set$n[n_set$set == s]); if (is.null(d)) return(NULL)
    tibble(mid = seq(.05, .95, .1), n = as.integer(table(cut(d$score, seq(0, 1, .1), include.lowest = TRUE)))) %>% filter(n >= 10) %>% mutate(facet = fE(s), frac = n / max(n), width = .1) }))
  E <- calibration_panel(ce, if (nrow(hist)) hist else NULL, note, xlab = "Predicted probability of LVEF <50%", note_size = 7.5 / .pt, note_room = .44)

  hp <- heldout_panel(rd("spectrum_performance.csv"))     # F: all held-out pairs by encounter
  p <- panel(A, "A", "ROC curves for LVEF <50%", keyA) /
    ((panel(B, "B", "HF-ECGNet-EF versus comparators, LVEF <50%") | panel(C, "C", "Three LVEF cut-offs")) + plot_layout(widths = c(4.45, 2.75))) /
    ((panel(D, "D", "By ECG finding", keyD) | panel(E, "E", "Calibration")) + plot_layout(widths = c(3.5, 3.7))) /
    panel(hp$B, "F", "All ECG–echocardiogram pairs of held-out MIMIC-IV patients, by encounter", hp$keyB) +
    plot_layout(heights = c(2.4, 2.42, 1.9, 2.05))
  save_main(p, "figure_2_detection", 7.2, 9.0)
}
if (want("figure_2_detection")) fig_2()

# ---------------------------------------------------------------- Figure 3: HF-ECGNet-EF output and later change in LVEF
fig_3 <- function() {
  b <- rd("biomarker_bands.csv"); fu <- rd("biomarker_followup.csv") %>% filter(definition == "category"); k <- rd("biomarker_km.csv") %>% filter(definition == "category")
  ix <- rd("recovery_index.csv"); mk <- rd("recovery_markers.csv"); kmr <- rd("recovery_km.csv"); ops <- rd("operating_points.csv")
  thr <- ops$threshold[ops$task == "lvef" & ops$set == "test" & ops$model == "ecg_v3_recal" & ops$rule == "sens90"]
  # A: distribution of the output by echocardiographic LVEF band. Densities from the prediction tables (drawn only when the table
  #    reproduces the band sizes of biomarker_bands.csv); interquartile bar, 10th-90th percentile line, median and n from biomarker_bands.csv.
  bl <- c(`<30` = "<30", `30-39` = "30–39", `40-49` = "40–49", `50-54` = "50–54", `>=55` = "≥55")
  fA <- function(s) factor(set_labs[s], levels = set_labs[lvef_sets])
  bd <- b %>% filter(set %in% lvef_sets, n >= 10) %>% mutate(facet = fA(set), base = length(bl) + 1 - match(band, names(bl)), col = rev(RAMP$red5)[match(band, names(bl))])
  band_of <- function(v) names(bl)[findInterval(v, c(30, 40, 50, 55)) + 1]
  dens_one <- function(x) { bw <- max(stats::bw.nrd0(x), .025); d <- stats::density(c(x, -x, 2 - x), bw = bw, from = 0, to = 1, n = 201); tibble(x = d$x, h = d$y / max(d$y)) }   # reflected at 0 and 1
  dn <- list(); rho <- list()
  for (s in lvef_sets) {
    d <- lvef_scores(s); if (is.null(d)) next
    d <- d %>% filter(!is.na(lvef)) %>% mutate(band = band_of(lvef)); cnt <- d %>% count(band, name = "n_pred") %>% right_join(b %>% filter(set == s), by = "band")
    if (any(is.na(cnt$n_pred)) || any(cnt$n_pred != cnt$n)) { message("Figure 3A: prediction table of ", s, " does not reproduce biomarker_bands.csv; densities not drawn for this cohort"); next }
    dn[[s]] <- d %>% group_by(band) %>% filter(n() >= 10) %>% group_modify(~dens_one(.x$score)) %>% ungroup() %>% mutate(set = s)
    rho[[s]] <- tibble(set = s, rho = cor(d$lvef, d$score, method = "spearman"))
  }
  dn <- if (length(dn)) bind_rows(dn) %>% inner_join(bd %>% select(set, band, facet, base, col), by = c("set", "band")) else tibble()
  rho <- bind_rows(rho)
  if (nrow(rho)) {   # Spearman correlation between LVEF and the output goes into the cohort header
    hd <- setNames(vapply(lvef_sets, function(s) facet_md(set_labs[[s]], if (s %in% rho$set) minus(sprintf("Spearman \u03c1 = %.2f", rho$rho[rho$set == s]))), ""), lvef_sets)
    relab <- function(d) d %>% mutate(facet = factor(hd[set], levels = hd)); bd <- relab(bd); if (nrow(dn)) dn <- relab(dn)
  }
  rh <- .74   # ridge height (row spacing = 1)
  A <- ggplot(bd) + annotate("segment", x = thr, xend = thr, y = .62, yend = length(bl) + .8, colour = MUTED, linewidth = LW_REF, linetype = "22") +
    geom_hline(data = bd, aes(yintercept = base), colour = GRID, linewidth = LW_GRID)
  if (nrow(dn)) A <- A + geom_ribbon(data = dn, aes(x = x, ymin = base, ymax = base + rh * h, fill = col, group = interaction(set, band)), alpha = .88) +
    geom_line(data = dn, aes(x = x, y = base + rh * h, group = interaction(set, band)), colour = "white", linewidth = LW_GRID)
  A <- A + geom_segment(aes(x = q10, xend = q90, y = base - .15, yend = base - .15), colour = INK2, linewidth = LW_AXIS) +
    geom_rect(aes(xmin = q25, xmax = q75, ymin = base - .21, ymax = base - .09, fill = col)) + ring_point(aes(x = median, y = base - .15), fill = INK, size = P_SIZE * .8) +
    geom_text(aes(x = 1.03, y = base + .18, label = comma(n)), hjust = 0, colour = MUTED) +
    geom_text(data = distinct(bd, facet) %>% mutate(lab = "n"), aes(x = 1.03, y = length(bl) + .82, label = lab), hjust = 0, colour = MUTED, fontface = "italic") +
    geom_text(data = distinct(bd, facet) %>% arrange(facet) %>% slice_head(n = 1) %>% mutate(lab = sprintf("ECG-positive\nthreshold (%.1f%%)", 100 * thr)), aes(x = thr + .025, y = length(bl) + .93, label = lab), hjust = 0, vjust = 1, colour = MUTED, lineheight = .95) +
    scale_fill_identity() + facet_wrap(~facet, nrow = 1) +
    scale_x_continuous(labels = function(x) 100 * x, breaks = seq(0, 1, .25), limits = c(0, 1), expand = c(0, 0), oob = scales::oob_keep) +
    scale_y_continuous(breaks = seq_along(bl), labels = rev(bl), limits = c(.6, length(bl) + 1), expand = c(0, 0)) + coord_cartesian(clip = "off") +
    labs(x = "HF-ECGNet-EF probability of LVEF <50% (%)", y = "Echocardiographic LVEF (%)") + strip_md() +
    theme(panel.spacing = unit(27, "pt"), axis.line.y = element_blank(), axis.ticks.y = element_blank(), plot.margin = margin(1, 22, 1, 1))

  # B, C: cumulative incidence of a change in LVEF category by ECG result
  scr <- c(`Screen positive` = PAL[["ai"]], `Screen negative` = PAL[["clin"]]); scr_lab <- c(`Screen positive` = "ECG\npositive", `Screen negative` = "ECG\nnegative")
  km_panel <- function(sets, dir_, ylab) {
    kk <- k %>% filter(direction == dir_, set %in% sets) %>% transmute(facet = factor(set_labs[set], levels = set_labs[sets]), group = factor(group, levels = names(scr)), x = years, est = cum_incidence, lo = ci_low, hi = ci_high, at_risk)
    hr <- fu %>% filter(direction == dir_, set %in% sets) %>% transmute(facet = factor(set_labs[set], levels = set_labs[sets]),
      label = minus(sprintf("Adjusted HR **%.2f** (%.2f–%.2f)<br>%s", hr_positive, hr_positive_ci_low, hr_positive_ci_high, p_txt(hr_positive_p))), xf = if (dir_ == "recovery") .27 else .03)     # recovery: the ECG-negative band fills the upper left
    cuminc_panel(kk, scr, 0:5, "Years since baseline ECG", ylab, y_lim = c(0, .9), y_breaks = seq(0, .75, .25), labels = scr_lab, callout_d = hr, label_pad = .3,
                 risk_names = c(`Screen positive` = "Positive", `Screen negative` = "Negative"))
  }
  B <- km_panel("pooled", "decline", "Cumulative incidence of\na later LVEF <50%")
  C <- km_panel("pooled", "recovery", "Cumulative incidence of\na later LVEF ≥50%")
  # D: later LVEF >=50% by thirds of the ECG recovery score
  tl <- c("Lowest third", "Middle third", "Highest third"); cl <- c("Training patients (out-of-fold)", "MIMIC-Inpatient + Return-visit"); cl2 <- setNames(c("Training patients", "MIMIC-Inpatient +\nReturn-visit"), cl)
  kd <- kmr %>% filter(cohort %in% cl) %>% transmute(facet = factor(cl2[cohort], levels = cl2), group = factor(group, levels = rev(tl)), x = years, est = cum_incidence, lo = ci_low, hi = ci_high, at_risk)
  D <- cuminc_panel(kd, setNames(rev(RAMP$blue3), rev(tl)), 0:3, "Years since baseline ECG", "Cumulative incidence of\na later LVEF ≥50%", y_lim = c(0, .92), y_breaks = seq(0, .8, .2),
                    labels = setNames(c("Highest", "Middle", "Lowest"), rev(tl)), label_pad = .36, label_gap = .075,
                    callout_d = ix %>% filter(table == "thirds", group %in% c("Middle third", "Highest third"), cohort %in% cl) %>%     # middle and highest vs lowest third, adjusted as in E
                      group_by(cohort) %>% summarise(label = minus(paste0("Adjusted HR vs lowest third<br>", paste(sprintf("%s **%.2f** (%.2f–%.2f)", sub(" third", "", group), hr, hr_ci_low, hr_ci_high), collapse = "<br>"))), .groups = "drop") %>%
                      transmute(facet = factor(cl2[cohort], levels = cl2), label))
  # E: adjusted hazard ratios
  row <- function(label, est, lo, hi, col) tibble(type = "row", label = label, est = est, lo = lo, hi = hi, col = col, txt = ci_txt(est, lo, hi, 2))
  head_ <- function(label, type = "head", fill = NA) tibble(type = type, label = label, head_fill = fill)
  f1 <- function(set_, dir_, what) { r <- fu %>% filter(set == set_, direction == dir_)
    if (what == "pos") row(set_labs[[set_]], r$hr_positive, r$hr_positive_ci_low, r$hr_positive_ci_high, PAL[["ai"]]) else row(set_labs[[set_]], r$hr_per_0_1, r$hr_per_0_1_ci_low, r$hr_per_0_1_ci_high, PAL[["ai"]]) }
  i <- ix %>% filter(table == "index"); co <- c("Training patients (out-of-fold)", "MIMIC-Inpatient + Return-visit"); co_lab <- c("Training patients", "MIMIC-Inpatient + Return-visit")
  f2 <- function(j, adj) { r <- i %>% filter(cohort == co[j])
    if (adj) row(co_lab[j], r$hr_adj_score, r$hr_adj_score_ci_low, r$hr_adj_score_ci_high, RAMP$blue3[3]) else row(co_lab[j], r$hr, r$hr_ci_low, r$hr_ci_high, RAMP$blue3[3]) }
  f3 <- function(j) { r <- mk %>% filter(cohort == co[j], marker == "QRS duration >=120 ms"); row(co_lab[j], r$hr, r$hr_ci_low, r$hr_ci_high, PAL[["conv"]]) }
  fe <- bind_rows(
    head_("Later LVEF <50% (baseline LVEF ≥50%)", fill = TINT[["ai"]]),
    head_("ECG positive vs negative", "sub"), f1("pooled", "decline", "pos"),
    head_("HF-ECGNet-EF probability, per 0.1", "sub"), f1("pooled", "decline", "per"),
    head_("Later LVEF ≥50% (baseline LVEF <50%)", fill = TINT[["clin"]]),
    head_("ECG positive vs negative", "sub"), f1("pooled", "recovery", "pos"),
    head_("ECG recovery score, per 1 SD", "sub"), f2(1, FALSE), f2(2, FALSE),
    head_("Score, adjusted for HF-ECGNet-EF", "sub"), f2(1, TRUE), f2(2, TRUE),
    head_("QRS ≥120 ms vs <120 ms", "sub"), f3(1), f3(2))
  E <- forest_banded(fe, c(.485, .765), c(.2, 10), c(.5, 1, 2, 4, 8), 1, "Adjusted HR (95% CI; log scale)", "HR (95% CI)", labels = c("0.5", "1", "2", "4", "8"), trans = "log10", txt_x = .79)
  p <- panel(A, "A", "HF-ECGNet-EF output by echocardiographic LVEF") /
    ((panel(B, "B", "Later LVEF <50% after baseline LVEF ≥50%") | panel(C, "C", "Later LVEF ≥50% after baseline LVEF <50%")) + plot_layout(widths = c(3.6, 3.6))) /
    ((panel(D, "D", "Later LVEF ≥50% by thirds of the ECG recovery score") | panel(E, "E", "Adjusted hazard ratios")) + plot_layout(widths = c(3.55, 3.65))) +
    plot_layout(heights = c(2.25, 2.75, 2.9))
  save_main(p, "figure_3_trajectory", 7.2, 8.1)
}
if (want("figure_3_trajectory")) fig_3()

# ---------------------------------------------------------------- Figure 4: what the network reads in the waveform
feature_label <- function(x) {
  kind <- c(r_frac = "R/(R+S)", t_rel = "T/QRS amplitude", st_rel = "ST/QRS amplitude", p_rel = "P/QRS amplitude", r_time = "R-peak time", t_time = "T-peak time",
            notch = "QRS notches", area = "QRS net area")
  ifelse(x == "qrs_dur", "QRS duration", ifelse(x == "heart_rate", "Heart rate", paste0(kind[sub("_[^_]+$", "", x)], ", ", sub("^.*_", "", x))))
}
fig_4 <- function() {
  # A: Shapley share of AUROC above chance by lead player, in anatomical order; the two cohorts side by side
  players <- c("Limb leads", "V1", "V2", "V3", "V4", "V5", "V6"); sets2 <- c("MIMIC-Inpatient test", "EchoNext test"); colA <- COHORT[c(1, 3)]; shapeA <- COHORT_SHAPE[c(1, 3)]
  sl <- rd("shapley_leads.csv") %>% mutate(px = match(player, players), si = match(set, sets2), x = px + c(-.125, .125)[si], set = factor(set, levels = sets2))
  zones <- tibble(xmin = c(.5, 4.5), xmax = c(1.5, 7.5))      # tinted bands: limb leads | V1-V3 (white) | V4-V6
  ymaxA <- max(40, ceiling(max(100 * sl$share_ci_high) / 5) * 5)
  labA <- sl %>% filter(px == 1) %>% mutate(ly = spread_labels(100 * share, 3.6, lo = 16, hi = ymaxA - 2))     # cohorts labelled at the limb-lead points
  A <- ggplot(sl) + geom_rect(data = zones, aes(xmin = xmin, xmax = xmax, ymin = -Inf, ymax = Inf), fill = BAND, inherit.aes = FALSE) +
    geom_hline(yintercept = seq(10, ymaxA, 10), colour = GRID, linewidth = LW_GRID) +     # grid drawn over the bands so it runs across all three zones
    ref_h(0) +
    geom_segment(aes(x = x, xend = x, y = 0, yend = 100 * share, colour = set), linewidth = LW_GRID, alpha = .7) +
    geom_segment(aes(x = x, xend = x, y = 100 * share_ci_low, yend = 100 * share_ci_high, colour = set), linewidth = LW_CI) +
    geom_segment(data = labA, aes(x = x + .1, xend = 1.62, y = 100 * share, yend = ly), colour = REF, linewidth = LW_GRID) +
    geom_text(data = labA, aes(x = 1.68, y = ly, label = set), hjust = 0, colour = INK) +
    geom_point(aes(x = x, y = 100 * share, shape = I(shapeA[si]), fill = I(colA[si])), colour = "white", stroke = P_STROKE, size = P_SIZE) +
    scale_colour_manual(values = setNames(colA, sets2), guide = "none") +
    scale_x_continuous(breaks = 1:7, labels = c("Limb\nleads", players[-1]), limits = c(.5, 7.5), expand = c(0, 0), oob = scales::oob_keep) +
    scale_y_continuous(limits = c(min(-2, floor(min(100 * sl$share_ci_low))), ymaxA), breaks = seq(0, ymaxA, 10), expand = c(0, 0)) + coord_cartesian(clip = "off") +
    labs(x = NULL, y = "Share of AUROC above chance (%)") + theme_paper() + theme(axis.ticks.x = element_blank(), axis.line.x = element_blank(), plot.margin = margin(1, 16, 1, 1))

  # B: lead group x waveform segment (MIMIC-Inpatient test), with row and column totals
  sp <- rd("shapley_phases.csv"); rest <- sp %>% filter(group == "All leads")
  grp_lab <- c(`Limb leads` = "Limb leads", `V1-V3` = "V1–V3", `V4-V6` = "V4–V6"); ph <- c("P wave", "QRS complex", "ST-T segment")
  m <- sp %>% filter(group != "All leads") %>% mutate(gx = match(phase, ph), gy = 4 - match(group, names(grp_lab)))
  col_tot <- m %>% group_by(gx) %>% summarise(share = sum(share), .groups = "drop") %>% arrange(gx)
  row_tot <- m %>% group_by(gy) %>% summarise(share = sum(share), .groups = "drop") %>% arrange(desc(gy))
  B <- ggplot(m, aes(gx, gy)) + geom_tile(aes(fill = 100 * share), width = .975, height = .95) +
    geom_text(aes(label = sprintf("%.1f%%", 100 * share)), size = T_BASE, fontface = "bold", vjust = -.3) +
    geom_text(aes(label = ci_txt(phi, ci_low, ci_high)), vjust = 1.45) +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(0, NA), guide = "none") +
    scale_x_continuous(breaks = 1:3, labels = sprintf("**%s**<br><span style='color:%s'>all leads %.1f%%</span>", ph, MUTED, 100 * col_tot$share), position = "top", expand = c(0, 0)) +
    scale_y_continuous(breaks = 3:1, labels = sprintf("**%s**<br><span style='color:%s'>all segments<br>%.1f%%</span>", grp_lab, MUTED, 100 * row_tot$share), expand = c(0, 0)) +
    labs(x = NULL, y = NULL, caption = minus(sprintf("Outside the three segments, all leads: %.1f%%; %s", 100 * rest$share, ci_txt(rest$phi, rest$ci_low, rest$ci_high)))) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x.top = ggtext::element_markdown(size = S_AXIS, lineheight = 1.15),
          axis.text.y = ggtext::element_markdown(size = S_AXIS, hjust = 0, lineheight = 1.15), plot.caption = element_text(margin = margin(t = 4)))

  # C: median beats decoded along the HF-ECGNet-EF output
  mb <- rd("morph_beats.csv"); ck <- rd("morph_checks.csv") %>% filter(check == "morph")
  lv <- c(P5 = "5th", P25 = "25th", P50 = "50th", P75 = "75th", P95 = "95th")
  out_lab <- setNames(sprintf("%.0f%%", 100 * ck$probability), ck$input)[names(lv)]
  leadsC <- c("I", "aVL", "V1", "V3", "V4", "V6")     # also used for panel F
  beat_plot <- function(d, cols) ggplot(d, aes(time_ms, value, colour = level)) + ref_h(0) + geom_line(linewidth = LW_THIN, lineend = "round") +
    facet_wrap(~lead, nrow = 1) + scale_colour_manual(values = cols, guide = "none") + scale_x_continuous(breaks = c(-200, 0, 200, 400), labels = lab_minus) + scale_y_continuous(labels = lab_minus) +
    labs(x = "Time from R peak (ms)", y = "Median beat (z)") + theme_paper("xy") + theme(panel.spacing = unit(7, "pt"), strip.text = element_text(margin = margin(2, 3, 2, 1)))
  cdat <- mb %>% filter(lead %in% leadsC) %>% mutate(lead = factor(lead, levels = leadsC), level = factor(level, levels = names(lv)))
  C <- beat_plot(cdat, setNames(RAMP$red5, names(lv))) / ramp_key(RAMP$red5, lv, out_lab, "Percentile of the HF-ECGNet-EF output", "Output with the beat repeated over 10 s", width = .36, centre = .62) +
    plot_layout(heights = unit(c(1, .3), c("null", "in")))

  # D: AUROC of models built from the k most important of 98 median-beat measurements
  pf <- rd("beat_index_performance.csv")
  kd <- pf %>% filter(set %in% lvef_sets, grepl("^Top |^All 98", model)) %>%
    mutate(k = ifelse(grepl("^All", model), 98, suppressWarnings(as.numeric(sub("Top ([0-9]+).*", "\\1", model)))), si = match(set, lvef_sets), set = factor(set_labs[set], levels = set_labs[lvef_sets]))
  ref <- pf %>% filter(set == "test", model == "HF-ECGNet-EF" | grepl("^Conventional ECG", model)) %>% mutate(role = ifelse(model == "HF-ECGNet-EF", "ai", "conv"),
    lab = ifelse(role == "ai", "HF-ECGNet-EF", "Conventional ECG\nmodel"), k = 98, col = PAL[role])
  c4 <- setNames(c(COHORT[1], COHORT[2], COHORT[3]), set_labs[lvef_sets]); s4 <- setNames(c(21, 23, 24), set_labs[lvef_sets])     # same symbol per cohort as panel A (EchoNext triangle); Return-visit diamond
  ylD <- c(.5, .92)
  lab1 <- c(test = "MIMIC-Inpatient test", hf_fresh = "MIMIC-Return-visit\ntest", echonext_test = "EchoNext test")
  endD <- bind_rows(kd %>% filter(k == max(k)) %>% transmute(k, auroc, lab = lab1[lvef_sets[si]]), ref %>% transmute(k, auroc, lab)) %>% arrange(auroc) %>%
    mutate(nl = lengths(strsplit(lab, "\n", fixed = TRUE)))
  endD$ly <- spread_labels(endD$auroc, .037 + .00925 * (head(endD$nl, -1) + endD$nl[-1] - 2), lo = ylD[1] + .03, hi = ylD[2] - .02)     # a two-line label needs half a line more on each side
  D <- ggplot(kd, aes(k, auroc)) +
    geom_segment(data = ref, aes(x = 1, xend = 98 * 1.08, y = auroc, yend = auroc, colour = I(col)), linewidth = LW_THIN, linetype = "42") +
    geom_ribbon(data = kd %>% filter(si == 1), aes(ymin = auroc_ci_low, ymax = auroc_ci_high), fill = COHORT[1], alpha = .13) +
    geom_line(aes(colour = set, linewidth = set)) + geom_point(aes(fill = set, shape = set), colour = "white", stroke = P_STROKE, size = P_SIZE) +
    geom_segment(data = endD, aes(x = k * 1.1, xend = k * 1.3, y = auroc, yend = ly), colour = REF, linewidth = LW_GRID) +
    geom_text(data = endD, aes(x = k * 1.36, y = ly, label = lab), hjust = 0, lineheight = .92) +
    scale_colour_manual(values = c4, guide = "none") + scale_fill_manual(values = c4, guide = "none") + scale_shape_manual(values = s4, guide = "none") +
    scale_linewidth_manual(values = setNames(c(LW_LINE, rep(LW_THIN, 2)), set_labs[lvef_sets]), guide = "none") +
    scale_x_log10(breaks = c(1, 3, 5, 10, 20, 40, 98), limits = c(.9, 620), expand = c(0, 0), guide = guide_axis(cap = "upper")) +
    scale_y_continuous(limits = ylD, breaks = seq(.5, .9, .1), expand = c(0, 0)) + coord_cartesian(clip = "off") +
    labs(x = "Number of median-beat measurements (log scale)", y = "AUROC for LVEF <50%") + theme_paper("y") + theme(axis.title.x = element_text(hjust = .3))

  # E: each measurement, current LVEF <50% (x) versus later LVEF <50% (y)
  fe <- rd("prechange_features.csv") %>% filter(direction == "decline") %>% mutate(name = feature_label(feature), show = rank(-abs(coef), ties.method = "first") <= 6, hr_ = exp(coef))
  rho <- fe$spearman[1]
  xr <- max(abs(fe$cross_sectional_difference)) * 1.12; yr <- exp(max(abs(fe$coef)) * 1.45)
  nice <- function(v) v[v > 1 / yr & v < yr]
  # the six measurements whose hazard ratio is furthest from 1 are named: labels sit in the empty quadrant next to their points, joined by a thin line
  lbE <- fe %>% filter(show) %>% mutate(right = hr_ > 1, ll = log(hr_)) %>% group_by(right) %>%
    mutate(ly = exp(if (first(right)) spread_labels(ll, .052, lo = .03, hi = log(yr) * .56) else spread_labels(ll, .052, lo = -log(yr) * .93, hi = -.03)), lx = ifelse(right, -.035, .035)) %>% ungroup()
  E <- ggplot(fe, aes(cross_sectional_difference, hr_)) +
    annotate("rect", xmin = c(0, -xr), xmax = c(xr, 0), ymin = c(1, 1 / yr), ymax = c(yr, 1), fill = BAND) + ref_h(1) + ref_v(0) +
    geom_segment(data = lbE, aes(xend = lx, yend = ly), colour = REF, linewidth = LW_GRID) +
    geom_point(shape = 21, fill = COHORT[2], colour = "white", stroke = P_STROKE * .8, size = P_SIZE * .8) +
    geom_text(data = lbE, aes(x = lx + ifelse(right, -.012, .012), y = ly, label = name, hjust = ifelse(right, 1, 0))) +
    callout(tibble(label = minus(sprintf("Spearman \u03c1 **%.2f** across all measurements", rho))), aes(x = -xr * .97, y = yr^.96, label = label)) +
    annotate("text", x = c(xr, -xr) * .97, y = c(yr, 1 / yr)^.97, label = c("Higher in LVEF <50%\n\u2192 later decline", "Lower in LVEF <50%\n\u2192 later decline"),
             hjust = c(1, 0), vjust = c(1, 0), size = T_ANN, colour = MUTED, family = FONT, lineheight = .95) +     # what the two shaded quadrants mean, in their outer corners
    scale_y_log10(breaks = nice(c(.6, .7, .8, 1, 1.25, 1.5, 1.75)), limits = c(1 / yr, yr), expand = c(0, 0)) +
    scale_x_continuous(limits = c(-xr, xr), breaks = seq(-.6, .6, .3), labels = lab_minus, expand = c(0, 0)) +
    labs(x = "Standardized difference at the ECG\n(LVEF <50% minus \u226550%)", y = "Adjusted HR per 1 SD\nfor a later LVEF <50%")

  # F: median beats decoded along the ECG recovery score
  rb <- rd("recovery_beats.csv"); li <- rb %>% distinct(level, index) %>% arrange(index); leadsF <- leadsC     # same leads as panel C
  fdat <- rb %>% filter(lead %in% leadsF, time_ms >= -300, time_ms <= 460) %>% mutate(lead = factor(lead, levels = leadsF), level = factor(level, levels = li$level))
  F_ <- beat_plot(fdat, setNames(RAMP$blue5, li$level)) / ramp_key(RAMP$blue5, lv[li$level], minus(sprintf("%+.1f SD", li$index)), "Percentile of the ECG recovery score", "Score value", width = .36, centre = .62) +
    plot_layout(heights = unit(c(1, .3), c("null", "in")))

  p <- ((panel(A, "A", "Shapley share by lead") | panel(B, "B", "Shapley share by lead group and segment (MIMIC-Inpatient test)")) + plot_layout(widths = c(3.05, 4.15))) /
    panel(C, "C", "Median beats along the HF-ECGNet-EF output") /
    ((panel(D, "D", "AUROC by number of median-beat measurements") | panel(E, "E", "Each measurement: link to current and to later LVEF <50%")) + plot_layout(widths = c(3.75, 3.45))) /
    panel(F_, "F", "Median beats along the ECG recovery score") + plot_layout(heights = c(2.3, 2.1, 2.55, 2.1))     # C and F the same height
  save_main(p, "figure_4_waveform", 7.2, 9.05)
}
if (want("figure_4_waveform")) fig_4()

# ---------------------------------------------------------------- Figure 5: death and clinical utility
fig_5 <- function() {
  perf <- rd("performance.csv") %>% filter(!is.na(auroc)); con <- rd("contrasts.csv"); fixed <- rd("fixed_sequence.csv"); km <- rd("km.csv"); dca <- rd("decision_curve.csv"); ops <- rd("operating_points.csv")
  hz <- c(mortality_90d = "90-day death", mortality_365d = "365-day death")
  mm <- c(age_sex_v2 = "agesex", conv_full = "conv", ecg_v2 = "ai", clin_clin_e = "clin", fusion_v2 = "fus")
  ml <- c(agesex = "Age–sex model", conv = "Conventional ECG model", ai = "HF-ECGNet-Mort", clin = "Clinical model", fus = "Clinical + ECG model")
  # A: AUROC of the five models; open = 90-day death (upper), filled = 365-day death (lower)
  labsA <- c(test = "MIMIC-\nInpatient test", ed_fresh = "MIMIC-\nED test")
  ad <- perf %>% filter(task %in% names(hz), set %in% mort_sets, model %in% names(mm)) %>%
    mutate(role = mm[model], yi = match(role, names(ml)), y = yi + ifelse(task == "mortality_90d", -.17, .17), set = factor(labsA[set], levels = labsA[mort_sets]), col = PAL[role])
  bandsA <- tibble(yi = seq(1, length(ml), 2))
  A <- ggplot(ad) + geom_rect(data = bandsA, aes(xmin = -Inf, xmax = Inf, ymin = yi - .5, ymax = yi + .5), fill = BAND) +
    geom_vline(xintercept = c(.6, .7, .8), colour = GRID, linewidth = LW_GRID) +
    geom_segment(aes(x = auroc_ci_low, xend = auroc_ci_high, y = y, yend = y, colour = col), linewidth = LW_CI) +
    geom_point(data = ad %>% filter(task == "mortality_365d"), aes(auroc, y, fill = col), shape = 21, colour = "white", stroke = P_STROKE, size = P_SIZE) +
    geom_point(data = ad %>% filter(task == "mortality_90d"), aes(auroc, y, colour = col), shape = 21, fill = "white", stroke = .7, size = P_SIZE * .8) +
    scale_colour_identity() + scale_fill_identity() + facet_wrap(~set, nrow = 1) +
    scale_y_reverse(breaks = seq_along(ml), labels = ml, limits = c(length(ml) + .5, .5), expand = c(0, 0)) +
    scale_x_continuous(limits = c(.56, .86), breaks = c(.6, .7, .8), expand = c(0, 0)) + labs(x = "AUROC (95% CI)", y = NULL) + strip_pill() +
    theme(axis.line.y = element_blank(), axis.ticks.y = element_blank(), panel.spacing = unit(8, "pt"))
  keyA <- key_row(c("90-day death", "365-day death"), c(INK2, INK2), hollow = c(TRUE, FALSE))

  # B: Clinical model -> Clinical + ECG, with the paired difference
  holm <- fixed %>% filter(family == "Mortality") %>% transmute(task, set, sig = significant_holm)
  cd <- con %>% filter(task %in% names(hz), set %in% mort_sets, contrast == "fusion_v2_minus_clin_clin_e") %>% left_join(holm, by = c("task", "set"))
  au <- function(t_, s_, m_) perf$auroc[perf$task == t_ & perf$set == s_ & perf$model == m_]
  rowB <- function(t_, s_) { r <- cd %>% filter(task == t_, set == s_)
    tibble(type = "row", label = set_labs[[s_]], from = au(t_, s_, "clin_clin_e"), to = au(t_, s_, "fusion_v2"), col_from = PAL[["clin"]], col_to = PAL[["fus"]], shape_from = SHAPE[["clin"]], shape_to = SHAPE[["fus"]],
           txt = paste0(dci_txt(r$delta, r$ci_low, r$ci_high), ifelse(r$sig %in% TRUE, "*", ""))) }
  fb <- bind_rows(lapply(names(hz), function(t_) bind_rows(tibble(type = "head", label = hz[[t_]]), bind_rows(lapply(mort_sets, function(s_) rowB(t_, s_))))))
  B <- dumbbell(fb, c(.345, .60), c(.70, .82), c(.72, .76, .80), "AUROC", "ΔAUROC (95% CI)", labels = c("0.72", "0.76", "0.80"), txt_x = .635) +
    annotate("point", x = c(.02, .29), y = 0, shape = SHAPE[c("clin", "fus")], fill = PAL[c("clin", "fus")], colour = "white", stroke = P_STROKE, size = P_SIZE) +
    annotate("text", x = c(.042, .312), y = 0, label = c("Clinical model", "Clinical + ECG model"), hjust = 0, size = T_ANN)

  # C: 365-day survival by Clinical + ECG risk tertile. km.csv holds the Kaplan-Meier estimate and the group size; when nobody is censored
  #    before day 365 (n x survival is a whole number at every step) the number at risk and the log-log 95% CI follow from them.
  tl <- c("Low", "Middle", "High")
  kd <- km %>% filter(n >= 10) %>% group_by(set, tertile) %>% group_modify(~bind_rows(.x, tibble(time = 365, survival = min(.x$survival), n = .x$n[1], logrank_p = .x$logrank_p[1]))) %>% ungroup() %>%
    distinct(set, tertile, time, .keep_all = TRUE)
  complete <- all(abs(kd$n * kd$survival - round(kd$n * kd$survival)) < 1e-6)
  kd <- kd %>% mutate(se = sqrt(survival * (1 - survival) / n), w = ifelse(survival > 0 & survival < 1, exp(1.96 * se / (survival * abs(log(survival)))), 1),
                      facet = factor(set_labs[set], levels = set_labs[mort_sets]), group = factor(tl[tertile], levels = tl), x = time, est = survival,
                      lo = if (complete) survival^w else NA_real_, hi = if (complete) survival^(1 / w) else NA_real_, at_risk = if (complete) round(n * survival) else NA_real_)
  p_lab <- rd("km_tertile_hr.csv") %>% mutate(g = c(middle = "Middle", high = "High")[group]) %>% group_by(set) %>%     # HR vs the low third (Cox, unadjusted; step 46)
    summarise(label = paste0("HR vs low third<br>", paste(sprintf("%s **%.2f** (%.2f–%.2f)", g, hr, hr_ci_low, hr_ci_high), collapse = "<br>")), .groups = "drop") %>%
    transmute(facet = factor(set_labs[set], levels = set_labs[mort_sets]), label)
  C <- cuminc_panel(kd, setNames(RAMP$purple3, tl), c(0, 90, 180, 270, 365), "Days since baseline ECG", "Survival", y_lim = c(.15, 1.05), y_breaks = seq(.2, 1, .2), labels = setNames(tl, tl), end_value = TRUE,
                    callout_d = p_lab, callout_xy = c(.03, .30), label_pad = .17, label_gap = .10, risk = complete)

  # D, E: decision curves; the band between the curves is the gain in net benefit
  dca_theme <- theme_paper("y") + theme(panel.spacing = unit(7, "pt"))
  sx <- scale_x_continuous(labels = function(x) paste0(100 * x), breaks = seq(.1, .6, .1), limits = c(.05, .6), expand = c(.02, 0))
  dca_row <- function(task_, top) {     # one row of Figure 5D: 90-day death (upper) or 365-day death (lower), two cohorts
    dd <- dca %>% filter(task == task_, set %in% mort_sets, model %in% c("fusion_v2", "clin_clin_e")) %>% select(threshold, set, model, net_benefit, treat_all) %>%
      pivot_wider(names_from = model, values_from = net_benefit) %>% mutate(set = factor(set_labs2[set], levels = set_labs2[mort_sets]))
    ta <- dd %>% group_by(set) %>% filter(treat_all > -.03 * max(treat_all)) %>% ungroup()
    g <- ggplot(dd, aes(threshold)) + ref_h(0) + geom_line(data = ta, aes(y = treat_all), colour = REF, linewidth = LW_THIN) +
      geom_ribbon(aes(ymin = clin_clin_e, ymax = pmax(fusion_v2, clin_clin_e)), fill = PAL[["fus"]], alpha = .28) +
      geom_ribbon(aes(ymin = pmin(fusion_v2, clin_clin_e), ymax = clin_clin_e), fill = PAL[["clin"]], alpha = .28) +
      geom_line(aes(y = clin_clin_e), colour = PAL[["clin"]], linewidth = LW_THIN) + geom_line(aes(y = fusion_v2), colour = PAL[["fus"]], linewidth = LW_LINE) +
      facet_wrap(~set, nrow = 1, scales = "free_y") + sx + scale_y_continuous(expand = expansion(mult = c(.04, .05)), breaks = breaks_extended(3)) +
      labs(x = if (top) NULL else "Threshold probability (%)", y = paste0("Net benefit\n(", c(mortality_90d = "90 days", mortality_365d = "365 days")[[task_]], ")")) + dca_theme
    if (top) g + strip_pill() + theme(axis.text.x = element_blank()) else g + theme(strip.text = element_blank(), strip.background = element_blank()) }
  D <- dca_row("mortality_90d", TRUE) / dca_row("mortality_365d", FALSE) + plot_layout(heights = c(1, 1))
  keyD <- key_row(c("Clinical + ECG model", "Clinical model", "Treat all"), c(PAL[["fus"]], PAL[["clin"]], REF), kind = "line", gap = .07)
  setsE <- c("test", "hf_fresh")
  de <- dca %>% filter(task == "lvef", set %in% setsE, model == "ecg_v3_recal") %>% mutate(set = factor(set_labs2[set], levels = set_labs2[setsE]))
  taE <- de %>% group_by(set) %>% filter(treat_all > -.03 * max(treat_all)) %>% ungroup()
  E <- ggplot(de, aes(threshold)) + ref_h(0) + geom_line(data = taE, aes(y = treat_all), colour = REF, linewidth = LW_THIN) +
    geom_ribbon(aes(ymin = pmax(treat_all, 0), ymax = pmax(net_benefit, treat_all, 0)), fill = PAL[["ai"]], alpha = .2) +
    geom_line(aes(y = net_benefit), colour = PAL[["ai"]], linewidth = LW_LINE) + facet_wrap(~set, ncol = 1) +
    scale_x_continuous(labels = function(x) paste0(100 * x), breaks = c(.2, .4, .6), limits = c(.05, .6), expand = c(.02, 0)) +
    scale_y_continuous(expand = expansion(mult = c(.04, .05))) + labs(x = "Threshold probability (%)", y = "Net benefit") + dca_theme + strip_pill()
  keyE <- key_row(c("HF-ECGNet-EF", "Echocardiography for all"), c(PAL[["ai"]], REF), kind = "line", gap = .05)

  # F: what the threshold set for 90% sensitivity on the validation set does in each cohort: per 100 patients, and the estimates
  od <- ops %>% filter(rule == "sens90", (task == "lvef" & model == "ecg_v3_recal" & set %in% lvef_sets) | (task == "mortality_365d" & model == "fusion_v2" & set %in% mort_sets))
  prev <- perf %>% filter((task == "lvef" & model == "ecg_v3") | (task == "mortality_365d" & model == "fusion_v2")) %>% transmute(task, set, prev = events / n)
  blocks <- list(list(task = "lvef", head = "LVEF <50%, HF-ECGNet-EF", sets = lvef_sets, role = "ai"), list(task = "mortality_365d", head = "365-day death, Clinical + ECG model", sets = mort_sets, role = "fus"))
  pc <- function(e, l, h) sprintf("%.1f (%.1f–%.1f)", 100 * e, 100 * l, 100 * h)
  rows <- bind_rows(lapply(blocks, function(b) bind_rows(tibble(type = "head", label = b$head, role = b$role), bind_rows(lapply(b$sets, function(s_) {
    r <- od %>% filter(task == b$task, set == s_); pv <- prev$prev[prev$task == b$task & prev$set == s_]
    tibble(type = "row", label = set_labs[[s_]], role = b$role, tp = 100 * pv * r$sensitivity, fn = 100 * pv * (1 - r$sensitivity), fp = 100 * (1 - pv) * (1 - r$specificity), tn = 100 * (1 - pv) * r$specificity,
           sens = pc(r$sensitivity, r$sens_ci_low, r$sens_ci_high), spec = pc(r$specificity, r$spec_ci_low, r$spec_ci_high), ppv = sprintf("%.1f", 100 * r$ppv), npv = sprintf("%.1f", 100 * r$npv)) })))))
  seg_col <- function(role) c(tp = PAL[[role]], fp = MID[[role]], tn = SLATE[["light"]], fn = COHORT[[2]])
  seg_lab <- c(tp = "True positive", fp = "False positive", tn = "True negative", fn = "False negative")
  sectF <- c(.225, .545)
  marksF <- function(map, r) {
    s <- r %>% select(y, role, tp, fp, tn, fn) %>% pivot_longer(c(tp, fp, tn, fn), names_to = "seg", values_to = "v") %>% group_by(y) %>% mutate(x1 = cumsum(v), x0 = x1 - v) %>% ungroup() %>%
      mutate(fill = mapply(function(ro, sg) seg_col(ro)[[sg]], role, seg), txt_col = ifelse(seg %in% c("tp", "fn"), "white", INK), g = .0012)
    list(geom_rect(data = s, aes(xmin = map(x0) + g, xmax = map(x1) - g, ymin = y - .33, ymax = y + .33, fill = fill)),
         geom_text(data = s %>% filter(v >= 6, seg != "fn"), aes(x = map((x0 + x1) / 2), y = y, label = sprintf("%.0f", v), colour = txt_col), size = T_ANN, family = FONT), scale_colour_identity())
  }
  F_ <- row_chart(rows, sectF, c(0, 100), seq(0, 100, 25), xlab = "Per 100 patients", marks = marksF, grid = FALSE, label_head = "Cohort",
                  cols = list(list(x = .575, col = "sens", head = "Sensitivity (95% CI)"), list(x = .735, col = "spec", head = "Specificity (95% CI)"),
                              list(x = .915, col = "ppv", head = "PPV", hjust = .5), list(x = .972, col = "npv", head = "NPV", hjust = .5)))
  # key under the axis title, starting at the 0 of the bars; the true- and false-positive squares are split (left LVEF colour, right death colour)
  sq <- .013; kw <- 7.2                                            # square width as a fraction of the panel; panel width (in) for the text widths
  kx <- sectF[1] + cumsum(c(0, head(sq + .006 + str_in(seg_lab) / kw + .03, -1)))
  kc <- list(c(seg_col("ai")[["tp"]], seg_col("fus")[["tp"]]), c(seg_col("ai")[["fp"]], seg_col("fus")[["fp"]]), rep(seg_col("ai")[["tn"]], 2), rep(seg_col("ai")[["fn"]], 2))
  ksq <- bind_rows(lapply(seq_along(kx), function(i) tibble(xmin = kx[i] + c(0, sq / 2), xmax = kx[i] + c(sq / 2, sq), fill = kc[[i]])))
  keyF <- ggplot() + geom_rect(data = ksq, aes(xmin = xmin, xmax = xmax, ymin = .2, ymax = .8, fill = fill)) + scale_fill_identity() +
    annotate("text", x = kx + sq + .006, y = .5, label = seg_lab, hjust = 0, size = T_ANN, colour = INK, family = FONT) +
    coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") + theme_blank()
  F_ <- F_ / keyF + plot_layout(heights = unit(c(1, .16), c("null", "in")))

  p <- ((panel(A, "A", "Discrimination for death", keyA) | panel(B, "B", "Adding the ECG to the clinical model")) + plot_layout(widths = c(3.95, 3.25))) /
    panel(C, "C", "365-day survival by third of risk from the Clinical + ECG model") /
    ((panel(D, "D", "Net benefit, 90-day and 365-day death", keyD, key_below = TRUE) | panel(E, "E", "Net benefit, LVEF <50%", keyE, key_below = TRUE)) + plot_layout(widths = c(4.35, 2.85))) /
    panel(F_, "F", "At the threshold set for 90% sensitivity on the validation set") +
    plot_layout(heights = c(2.05, 2.6, 3.0, 1.95))
  save_main(p, "figure_5_prognosis_utility", 7.2, 9.4)
}
if (want("figure_5_prognosis_utility")) fig_5()

# ---------------------------------------------------------------- Supplementary figures
# Drawn by 53_draw_paper_supplement_1.R (keys s2, s4, s5, s8) and 54_draw_paper_supplement_2.R (s3, s6, s7, s9, s10, s12), which use the same style file.
supp_targets <- if (!length(targets) || "supplement" %in% targets) "all" else grep("^figure_s[0-9]+", targets, value = TRUE)
if (length(supp_targets)) {
  number <- suppressWarnings(as.integer(sub("^figure_s([0-9]+).*$", "\\1", supp_targets)))
  for (part in 1:2) {
    mine <- if (identical(supp_targets, "all")) "all" else supp_targets[(number %in% c(2, 4, 5, 8)) == (part == 1)]
    if (length(mine) && system2(file.path(R.home("bin"), "Rscript"), c(file.path(dirname(file_arg), sprintf("%d_draw_paper_supplement_%d.R", 52 + part, part)), mine)) != 0)
      stop("supplementary figures: ", 52 + part, "_draw_paper_supplement_", part, ".R failed", call. = FALSE)
  }
}
