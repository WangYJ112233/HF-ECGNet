#!/usr/bin/env Rscript
# Supplementary figures with keys s3, s6, s7, s9, s10 and s12 (the number in the file name), drawn in the style of the main figures.
# Files s3, s6 and s7 are Figures S3, S6 and S7 of the paper; README lists the files that are shown in the paper.
# Style: src/pipeline/7_figures_tables/paper_style.R; usage of the helpers as in 52_draw_paper_figures.R.
# Input:  figures/data/*.csv (aggregates). Panel B of figure_s7_mortality also reads the prediction tables under outputs/2_core/22_mortality_evaluation/predictions/
#         to draw the histograms of predicted risk; only bins of 10 or more are drawn and nothing patient-level is written or printed.
# Output: figures/paper/supplement/figure_s{3,7,9,10,11,12}_*.{png,pdf} (7.2 in wide).
# Usage:  Rscript src/pipeline/7_figures_tables/54_draw_paper_supplement_2.R [figure names ... | all]
#         names: s3, s7, s9 ... s12, fig_s3 ..., or the file names (figure_s3_clinical_variables ...); separated by spaces or commas; no name = all.
#         Environment variable PAPER_FIG_DIR redirects the output (trial renders go to <PAPER_FIG_DIR>/supplement); default figures/paper.
# Every number printed in a figure is read from the data files when the figure is drawn.
suppressPackageStartupMessages({
  library(ggplot2); library(patchwork); library(dplyr); library(tidyr); library(readr); library(scales); library(grid)
})
file_arg <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
root <- Sys.getenv("HFECGNET_DATA_ROOT", normalizePath(file.path(dirname(file_arg), "..", "..", "..")))   # data root, see README
source(file.path(dirname(file_arg), "paper_style.R"))
dat <- file.path(root, "figures", "data")
pred_mort <- file.path(root, "outputs", "2_core", "22_mortality_evaluation", "predictions")
out_supp <- file.path(Sys.getenv("PAPER_FIG_DIR", file.path(root, "figures", "paper")), "supplement")
dir.create(out_supp, showWarnings = FALSE, recursive = TRUE)

theme_set(theme_paper())
update_geom_defaults("text", list(family = FONT, colour = INK, size = T_ANN))
rd <- function(name) rename_sets(read_csv(file.path(dat, name), show_col_types = FALSE))
save_supp <- function(p, name, h) save_fig(p, name, 7.2, h, out_supp)

set_labs <- c(test = "MIMIC-Inpatient test", hf_fresh = "MIMIC-Return-visit test", ed_fresh = "MIMIC-ED test",
              echonext_test = "EchoNext test", echonext_fresh = "EchoNext, other splits", pooled = "MIMIC-Inpatient + Return-visit")
set_labs2 <- c(test = "MIMIC-\nInpatient\ntest", hf_fresh = "MIMIC-\nReturn-visit\ntest", ed_fresh = "MIMIC-\nED test", echonext_test = "EchoNext\ntest")
lvef_sets <- c("test", "hf_fresh", "echonext_test")
mort_sets <- c("test", "ed_fresh")
leads12 <- c("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
lead_players <- c("Limb leads", "V1", "V2", "V3", "V4", "V5", "V6")
pct <- function(x, d = 0) sprintf(paste0("%.", d, "f%%"), 100 * x)
sgn <- function(x, d = 2) minus(sprintf(paste0("%+.", d, "f"), x))

# ---------------------------------------------------------------- helpers defined for these figures (not in paper_style.R)
# key_under(p, key): puts a key_row() centred under a plot (used when the key is too long for the heading line).
key_under <- function(p, key, h = .19, centre = .5) {
  kw <- attr(key, "width_in")
  k <- ggplot() + theme_blank() + inset_element(key, left = unit(centre, "npc") - unit(kw / 2, "in"), right = unit(centre, "npc") + unit(kw / 2, "in"),
                                                bottom = unit(0, "npc"), top = unit(1, "npc"), clip = FALSE)
  wrap_elements(full = p) / wrap_elements(full = k) + plot_layout(heights = unit(c(1, h), c("null", "in")))
}
# head_key(): marker + text in the header line (y = 0) of a row_chart(), e.g. over a numeric column
head_key <- function(x, label, fill, shape = 21, face = "bold", size = T_AX, dx = .028) list(
  annotate("point", x = x + .01, y = 0, shape = shape, fill = fill, colour = "white", stroke = P_STROKE, size = P_SIZE),
  annotate("text", x = x + dx, y = 0, label = label, hjust = 0, size = size, fontface = face, colour = INK, family = FONT))
# mean_beats(): mean median beat of several groups by lead, with a 95% CI ribbon (mean ± 1.96 SE); d needs lead, group (factors), time_ms, mean, se.
# `ribbon` names the groups that get a ribbon; lines are drawn in the order of the levels of `group`.
mean_beats <- function(d, cols, nrow = 1, ribbon = levels(d$group), lw = NULL, x_labels = lab_minus, ylab = "Mean median beat (z)") {
  if (is.null(lw)) lw <- setNames(rep(LW_THIN, nlevels(d$group)), levels(d$group))
  ggplot(d, aes(time_ms, mean, colour = group, fill = group)) + ref_h(0) +
    geom_ribbon(data = d %>% filter(group %in% ribbon), aes(ymin = mean - 1.96 * se, ymax = mean + 1.96 * se), alpha = .2, colour = NA) +
    geom_line(aes(linewidth = group), lineend = "round") + facet_wrap(~lead, nrow = nrow) +
    scale_colour_manual(values = cols, guide = "none") + scale_fill_manual(values = cols, guide = "none") + scale_linewidth_manual(values = lw, guide = "none") +
    scale_x_continuous(breaks = c(-200, 0, 200, 400), labels = x_labels) + scale_y_continuous(labels = lab_minus) +
    labs(x = "Time from R peak (ms)", y = ylab) + theme_paper("xy") + theme(panel.spacing = unit(7, "pt"), strip.text = element_text(margin = margin(2, 3, 2, 1)))
}
# decoded_beats(): beats decoded at ordered levels (one hue, light to dark), as in Figure 4C
decoded_beats <- function(d, cols, nrow = 1) ggplot(d, aes(time_ms, value, colour = level)) + ref_h(0) + geom_line(linewidth = LW_THIN, lineend = "round") +
  facet_wrap(~lead, nrow = nrow) + scale_colour_manual(values = cols, guide = "none") + scale_x_continuous(breaks = c(-200, 0, 200, 400), labels = lab_minus) + scale_y_continuous(labels = lab_minus) +
  labs(x = "Time from R peak (ms)", y = "Median beat (z)") + theme_paper("xy") + theme(panel.spacing = unit(7, "pt"), strip.text = element_text(margin = margin(2, 3, 2, 1)))
# ECG-result groups at the threshold set for 90% sensitivity: hue = ECG result (as in Figure 3), full colour = correct, light = incorrect
grp4 <- c(`True positive` = PAL[["ai"]], `False positive` = RAMP$red5[1], `True negative` = PAL[["clin"]], `False negative` = RAMP$blue5[1])
feature_label <- function(x) {
  kind <- c(r_frac = "R/(R+S)", t_rel = "T/QRS amplitude", st_rel = "ST/QRS amplitude", p_rel = "P/QRS amplitude", r_time = "R-peak time", t_time = "T-peak time",
            notch = "QRS notches", area = "QRS net area")
  ifelse(x == "qrs_dur", "QRS duration", ifelse(x == "heart_rate", "Heart rate", paste0(kind[sub("_[^_]+$", "", x)], ", ", sub("^.*_", "", x))))
}

# ---------------------------------------------------------------- parts_attr_shapley(): per-ECG Shapley values, masking method, average beats
parts_attr_shapley <- function() {     # not called by the figure functions of this script; returns A and B
  # A: per-ECG Shapley values by lead and LVEF class: 5th-95th percentile line, interquartile bar, median point; medians in the columns
  gl <- c(`LVEF <50%` = "LVEF <50%", `LVEF >=50%` = "LVEF ≥50%"); gc <- c(`LVEF <50%` = PAL[["ai"]], `LVEF >=50%` = PAL[["clin"]])
  l <- rd("shapley_local.csv") %>% filter(group %in% names(gl))
  ra <- tibble(type = "row", label = lead_players) %>% mutate(m1 = sgn(l$q50[match(paste(label, names(gl)[1]), paste(l$player, l$group))]), m2 = sgn(l$q50[match(paste(label, names(gl)[2]), paste(l$player, l$group))]))
  marksA <- function(map, r) { d <- l %>% mutate(y = match(player, r$label) + ifelse(group == names(gl)[1], -.19, .19), col = gc[group])
    list(annotate("segment", x = map(0), xend = map(0), y = .5, yend = nrow(r) + .5, colour = REF, linewidth = LW_REF),
         geom_segment(data = d, aes(x = map(q05), xend = map(q95), y = y, yend = y, colour = col), linewidth = LW_CI), scale_colour_identity(),
         geom_rect(data = d, aes(xmin = map(q25), xmax = map(q75), ymin = y - .11, ymax = y + .11, fill = col)),
         ring_point(aes(x = map(q50), y = y), d, fill = INK, size = P_SIZE * .75)) }
  xr <- c(floor(min(l$q05) * 2) / 2, ceiling(max(l$q95) * 2) / 2)
  n_of <- function(g) comma(l$n[l$group == g][1])
  A <- row_chart(ra, c(.17, .62), xr, seq(ceiling(xr[1]), floor(xr[2]), 1), labels = lab_minus(seq(ceiling(xr[1]), floor(xr[2]), 1)), xlab = "Shapley value per ECG (log-odds)",
                 cols = list(list(x = .735, col = "m1", hjust = .5), list(x = .915, col = "m2", hjust = .5)), marks = marksA, label_head = "Lead") +
    annotate("point", x = c(.655, .835), y = 0, shape = 22, fill = gc, colour = "white", stroke = P_STROKE, size = P_SIZE * 1.1) +
    annotate("text", x = c(.675, .855), y = 0, label = gl, hjust = 0, size = T_AX, fontface = "bold") +
    labs(caption = sprintf("Bar: interquartile range; line: 5th–95th percentile; point and columns: median.\nLVEF <50%%: %s ECGs; LVEF ≥50%%: %s ECGs.", n_of(names(gl)[1]), n_of(names(gl)[2]))) +
    theme(plot.caption = element_text(margin = margin(t = 4), lineheight = 1.1))

  # B: Shapley values of the four segments (all leads) under two ways of masking a segment
  p4 <- rd("shapley_phase4.csv"); seg <- c(`P wave` = "P wave", `QRS complex` = "QRS complex", `ST-T segment` = "ST-T segment", `Remaining time` = "Outside these")
  z <- p4 %>% filter(masking == "zero"); ip <- p4 %>% filter(masking == "interpolation")
  rb <- tibble(type = "row", key = names(seg), label = seg) %>% mutate(iz = match(key, z$player), ii = match(key, ip$player),
    from = z$phi[iz], from_lo = z$ci_low[iz], from_hi = z$ci_high[iz], to = ip$phi[ii], to_lo = ip$ci_low[ii], to_hi = ip$ci_high[ii],
    col_from = PAL[["ai"]], col_to = COHORT[2], shape_from = 21, shape_to = 22, s1 = pct(z$share[iz], 1), s2 = pct(ip$share[ii], 1))
  xb <- max(.2, ceiling(max(p4$ci_high) * 20) / 20)
  B <- dumbbell(rb, c(.25, .54), c(0, xb), seq(0, xb, .05), "Shapley value (AUROC; 95% CI)", labels = c("0", sprintf("%.2f", seq(.05, xb, .05))), whiskers = TRUE, label_head = "Segment")
  B <- B + head_key(.575, "Set to zero", PAL[["ai"]]) + head_key(.79, "Interpolated", COHORT[2], 22) +
    annotate("text", x = .67, y = seq_len(nrow(rb)), label = rb$s1, hjust = .5, size = T_AX) + annotate("text", x = .89, y = seq_len(nrow(rb)), label = rb$s2, hjust = .5, size = T_AX) +
    labs(caption = "Columns: share of the AUROC above chance.") + theme(plot.caption = element_text(margin = margin(t = 4)))

  # C: mean median beat of the four ECG-result groups, all 12 leads
  ab <- rd("average_beats.csv"); ns <- ab %>% distinct(group, n)
  cd <- ab %>% mutate(lead = factor(lead, levels = leads12), group = factor(group, levels = c("True negative", "False positive", "False negative", "True positive")))
  keyC <- key_row(sprintf("%s (n = %s)", names(grp4), comma(ns$n[match(names(grp4), ns$group)])), grp4, kind = "line", gap = .2)
  C <- key_under(mean_beats(cd, grp4, nrow = 2), keyC)

  list(A = A, B = B)
}

# ---------------------------------------------------------------- parts_known_findings(): HF-ECGNet-EF output and known ECG findings
parts_known_findings <- function() {     # A and C are used in figure_s6_known_findings; B is not drawn
  ss <- rd("surrogate_summary.csv"); imp <- rd("surrogate_importance.csv"); dep <- rd("surrogate_dependence.csv"); err <- rd("error_groups.csv")
  # A: importance of the features of the surrogate model (mean absolute TreeSHAP value), 14 largest
  kc <- c(continuous = PAL[["ai"]], flag = MID[["ai"]])
  ra <- imp %>% slice_head(n = 14) %>% transmute(type = "row", label, v = mean_abs_shap, col = kc[kind], txt = sprintf("%.2f", mean_abs_shap))
  xa <- ceiling(max(ra$v) * 5) / 5
  marksA <- function(map, r) list(geom_rect(data = r, aes(xmin = map(0), xmax = map(v), ymin = y - .3, ymax = y + .3, fill = col)))
  A <- row_chart(ra, c(.47, .86), c(0, xa), seq(0, xa, .2), labels = c("0", sprintf("%.1f", seq(.2, xa, .2))), xlab = "Mean |TreeSHAP value| (log-odds)", cols = list(list(x = .89, col = "txt")),
                 marks = marksA, grid = TRUE, key = tibble(label = c("Measurement, age or sex", "Machine statement"), fill = kc, shape = 22), key_x = c(0, .5)) +
    labs(caption = sprintf("Surrogate fitted on the MIMIC-IV validation set.\nOn MIMIC-Inpatient test: R² %.2f for the HF-ECGNet-EF output;\nAUROC %s versus %.3f for\nHF-ECGNet-EF, difference %s.", ss$r2_test,
                           ci_txt(ss$auroc_surrogate, ss$surrogate_ci_low, ss$surrogate_ci_high), ss$auroc_v3, ci_txt(ss$delta_v3_minus_surrogate, ss$delta_ci_low, ss$delta_ci_high))) +
    theme(plot.caption = element_text(margin = margin(t = 4), lineheight = 1.1))

  # B: characteristics of the four ECG-result groups: medians (IQR) as text, proportions as annotated tiles; cells below 10 are not shown
  grp <- c("True positive", "False negative", "False positive", "True negative"); unit <- c(Age = "years", `Heart rate` = "/min", `QRS duration` = "ms", `QTc (Bazett)` = "ms", `PR interval` = "ms")
  nn <- err %>% filter(variable == "n"); med <- err %>% filter(kind == "median"); pc <- err %>% filter(kind == "percent")
  vm <- unique(med$variable); vp <- unique(pc$variable); lab_m <- ifelse(vm %in% names(unit), paste0(vm, ", ", unit[vm]), vm)
  ym <- setNames(1 + seq_along(vm), vm); yp <- setNames(length(vm) + 2 + seq_along(vp), vp); ny <- max(yp)
  cm <- med %>% mutate(x = match(group, grp), y = ym[variable], lab = paste0(sprintf("%.0f", value), " (", rng_txt(q25, q75, 0), ")"))
  cp <- pc %>% mutate(x = match(group, grp), y = yp[variable], lab = ifelse(is.na(value), "<10", sprintf("%.0f", value)))
  x0 <- -1.8; hd <- tibble(x = seq_along(grp), name = grp, n = sprintf("n = %s", ifelse(is.na(nn$value[match(grp, nn$group)]), "<10", comma(nn$value[match(grp, nn$group)]))), col = grp4[grp])
  B <- ggplot() + annotate("rect", xmin = .5, xmax = length(grp) + .5, ymin = ym - .46, ymax = ym + .46, fill = BAND) + geom_text(data = cm, aes(x, y, label = lab)) +
    geom_tile(data = cp %>% filter(!is.na(value)), aes(x, y, fill = value), width = .975, height = .92) + geom_tile(data = cp %>% filter(is.na(value)), aes(x, y), fill = BAND, width = .975, height = .92) +
    geom_text(data = cp, aes(x, y, label = lab, colour = I(ifelse(is.na(value), MUTED, INK)))) +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(0, max(cp$value, na.rm = TRUE)), guide = "none") +
    annotate("text", x = x0, y = c(ym, yp), label = c(lab_m, vp), hjust = 0, size = T_AX) +
    annotate("text", x = x0, y = c(1, length(vm) + 2), label = c("Median (interquartile range)", "Share of the group, %"), hjust = 0, size = T_AX, fontface = "bold") +
    geom_text(data = hd, aes(x, -.95, label = sub(" ", "\n", name)), size = T_AX, fontface = "bold", lineheight = .95) + geom_text(data = hd, aes(x, .05, label = n), colour = MUTED) +
    geom_segment(data = hd, aes(x = x - .42, xend = x + .42, y = .5, yend = .5, colour = I(col)), linewidth = pt_lw(1.6)) +
    scale_y_reverse(limits = c(ny + .5, -1.75), expand = c(0, 0)) + scale_x_continuous(limits = c(x0, length(grp) + .5), expand = c(0, 0)) + coord_cartesian(clip = "off") + theme_blank()

  # C: dependence of the surrogate on its four most important continuous features
  unit_f <- c(ecg_t_axis = "°", ecg_qrs_axis = "°", ecg_p_axis = "°", ecg_QRS = "ms", ecg_QTc = "ms", ecg_PR = "ms", ecg_HR = "/min", age = "years")
  cont <- imp %>% filter(kind == "continuous", feature != "sex_male") %>% slice_head(n = 4)
  fl <- setNames(ifelse(cont$feature %in% names(unit_f), sprintf("%s (%s)", cont$label, unit_f[cont$feature]), cont$label), cont$feature)
  dd <- dep %>% filter(feature %in% cont$feature, bin >= 0, n >= 10) %>% mutate(facet = factor(fl[feature], levels = fl))
  C <- ggplot(dd, aes(x_mid, mean_shap)) + ref_h(0) + geom_ribbon(aes(ymin = q25, ymax = q75), fill = PAL[["ai"]], alpha = .16) + geom_line(colour = PAL[["ai"]], linewidth = LW_LINE) +
    ring_point(fill = PAL[["ai"]], size = P_SIZE * .8) + facet_wrap(~facet, nrow = 1, scales = "free_x") + scale_y_continuous(labels = lab_minus) + scale_x_continuous(labels = lab_minus, breaks = breaks_extended(4)) +
    labs(x = "Value of the measurement (median of each tenth of the ECGs)", y = "TreeSHAP value\n(log-odds)") + theme_paper("y") + theme(panel.spacing = unit(12, "pt"))

  list(A = A, B = B, C = C)
}

# ---------------------------------------------------------------- parts_findings_beats(): Shapley decomposition, ECG-finding subgroups, average beats
parts_findings_beats <- function() {     # C is used in figure_s6_known_findings, D in figure_s10_waveform_features; A and B repeat Figure 4A-B and are not returned
  # A: Shapley share of the AUROC above chance by lead, two cohorts in every row; shares (%) in the columns, AUROC of the intact ECG in the last row
  sets2 <- c("MIMIC-Inpatient test", "EchoNext test"); colA <- COHORT[c(1, 3)]; shapeA <- COHORT_SHAPE[c(1, 3)]; sl <- rd("shapley_leads.csv") %>% mutate(si = match(set, sets2))
  ra <- tibble(type = "row", label = c(lead_players, "AUROC, all leads", "AUROC above chance"))
  for (i in 1:2) { d <- sl %>% filter(si == i); ra[[paste0("t", i)]] <- c(sprintf("%.1f", 100 * d$share[match(lead_players, d$player)]), sprintf("%.3f", d$auroc_full[1]), sprintf("%.3f", d$auroc_full[1] - d$auroc_empty[1])) }
  xlo <- min(-2, floor(min(100 * sl$share_ci_low))); xhi <- max(40, ceiling(max(100 * sl$share_ci_high) / 5) * 5)
  marksA <- function(map, r) { d <- sl %>% mutate(y = match(player, r$label) + c(-.17, .17)[si]); nl <- length(lead_players)
    list(annotate("rect", xmin = 0, xmax = 1, ymin = nl + .5, ymax = nl + 2.5, fill = HEADBAND),
         annotate("segment", x = map(seq(10, xhi, 10)), xend = map(seq(10, xhi, 10)), y = .5, yend = nl + .5, colour = GRID, linewidth = LW_GRID),
         annotate("segment", x = map(0), xend = map(0), y = .5, yend = nl + .5, colour = REF, linewidth = LW_REF),
         geom_segment(data = d, aes(x = map(100 * share_ci_low), xend = map(100 * share_ci_high), y = y, yend = y, colour = I(colA[si])), linewidth = LW_CI),
         geom_point(data = d, aes(x = map(100 * share), y = y, shape = I(shapeA[si]), fill = I(colA[si])), colour = "white", stroke = P_STROKE, size = P_SIZE)) }
  cx <- c(.775, .915)
  A <- row_chart(ra, c(.21, .68), c(xlo, xhi), seq(0, xhi, 10), xlab = "Share of the AUROC above chance (%; 95% CI)", marks = marksA, label_head = "Lead", band = TRUE, grid = FALSE,
                 cols = lapply(1:2, function(i) list(x = cx[i], col = paste0("t", i), hjust = .5))) +
    annotate("point", x = cx, y = 0, shape = shapeA, fill = colA, colour = "white", stroke = P_STROKE, size = P_SIZE)
  keyA <- key_row(sets2, colA, shapes = shapeA, gap = .12)
  A <- key_under(A, keyA, h = .17)

  # B: lead group x waveform segment (MIMIC-Inpatient test), with row and column totals
  sp <- rd("shapley_phases.csv"); rest <- sp %>% filter(group == "All leads")
  grp_lab <- c(`Limb leads` = "Limb leads", `V1-V3` = "V1–V3", `V4-V6` = "V4–V6"); ph <- c("P wave", "QRS complex", "ST-T segment")
  m <- sp %>% filter(group != "All leads") %>% mutate(gx = match(phase, ph), gy = 4 - match(group, names(grp_lab)))
  col_tot <- m %>% group_by(gx) %>% summarise(share = sum(share), .groups = "drop") %>% arrange(gx); row_tot <- m %>% group_by(gy) %>% summarise(share = sum(share), .groups = "drop") %>% arrange(desc(gy))
  B <- ggplot(m, aes(gx, gy)) + geom_tile(aes(fill = 100 * share), width = .975, height = .95) +
    geom_text(aes(label = sprintf("%.1f%%", 100 * share)), size = T_BASE, fontface = "bold", vjust = -.3) + geom_text(aes(label = ci_txt(phi, ci_low, ci_high)), vjust = 1.45) +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(0, NA), guide = "none") +
    scale_x_continuous(breaks = 1:3, labels = sprintf("**%s**<br><span style='color:%s'>all leads %.1f%%</span>", ph, MUTED, 100 * col_tot$share), position = "top", expand = c(0, 0)) +
    scale_y_continuous(breaks = 3:1, labels = sprintf("**%s**<br><span style='color:%s'>all segments<br>%.1f%%</span>", grp_lab, MUTED, 100 * row_tot$share), expand = c(0, 0)) +
    labs(x = NULL, y = NULL, caption = minus(sprintf("Cell: share of the AUROC above chance; Shapley value in AUROC units (95%% CI).\nOutside the three segments, all leads: %.1f%%; %s", 100 * rest$share, ci_txt(rest$phi, rest$ci_low, rest$ci_high)))) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x.top = ggtext::element_markdown(size = S_AXIS, lineheight = 1.15),
          axis.text.y = ggtext::element_markdown(size = S_AXIS, hjust = 0, lineheight = 1.15), plot.caption = element_text(margin = margin(t = 4), lineheight = 1.1))

  # C: AUROC by machine-read ECG finding: Conventional ECG and HF-ECGNet-EF with 95% CI, the estimates and their paired difference
  fs <- rd("finding_subgroups.csv")
  ord <- c("all", "no_major", "any_major", "qrs120", "hr100", paste0("flag_", c("lbbb", "rbbb", "af", "lvh", "infarct", "lowvolt", "paced", "st_t", "pvc", "lae", "ivcd", "prwp")))
  fd <- fs %>% filter(!is.na(auroc_v3), events >= 10, n - events >= 10) %>% mutate(ord = match(group, ord)) %>% arrange(ord) %>%
    transmute(type = "row", label = gsub(">=", "≥", label, fixed = TRUE), cnt = sprintf("%s/%s", comma(events), comma(n)), from = auroc_conv, from_lo = conv_ci_low, from_hi = conv_ci_high,
              to = auroc_v3, to_lo = v3_ci_low, to_hi = v3_ci_high, col_from = PAL[["conv"]], col_to = PAL[["ai"]], shape_from = SHAPE[["conv"]], shape_to = SHAPE[["ai"]],
              t_conv = ci_txt(auroc_conv, conv_ci_low, conv_ci_high), t_ai = ci_txt(auroc_v3, v3_ci_low, v3_ci_high), t_d = dci_txt(delta, delta_ci_low, delta_ci_high))
  ny <- nrow(fd)
  C <- dumbbell(fd, c(.30, .465), c(.4, 1), seq(.4, 1, .1), "AUROC (95% CI)", labels = c("0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1.0"), whiskers = TRUE, label_head = "Machine-read finding") +
    annotate("text", x = .285, y = 0:ny, label = c("LVEF <50% / n", fd$cnt), hjust = 1, size = c(T_AX, rep(T_ANN, ny)), colour = c(INK, rep(MUTED, ny)), fontface = c("bold", rep("plain", ny))) +
    annotate("text", x = .49, y = seq_len(ny), label = fd$t_conv, hjust = 0, size = T_AX) + annotate("text", x = .675, y = seq_len(ny), label = fd$t_ai, hjust = 0, size = T_AX) +
    annotate("text", x = .835, y = seq_len(ny), label = fd$t_d, hjust = 0, size = T_AX) + annotate("text", x = .835, y = 0, label = "ΔAUROC (95% CI)", hjust = 0, size = T_AX, fontface = "bold") +
    head_key(.482, "Conventional ECG model", PAL[["conv"]], SHAPE[["conv"]], dx = .02) + head_key(.667, "HF-ECGNet-EF", PAL[["ai"]], SHAPE[["ai"]], dx = .02)

  # D: mean median beat of the four ECG-result groups, eight leads
  leadsD <- c("I", "II", "aVL", "V1", "V2", "V4", "V5", "V6"); ab <- rd("average_beats.csv"); ns <- ab %>% distinct(group, n)
  dd <- ab %>% filter(lead %in% leadsD) %>% mutate(lead = factor(lead, levels = leadsD), group = factor(group, levels = c("True negative", "False positive", "False negative", "True positive")))
  keyD <- key_row(sprintf("%s (n = %s)", names(grp4), comma(ns$n[match(names(grp4), ns$group)])), grp4, kind = "line", gap = .2)
  D <- key_under(mean_beats(dd, grp4, x_labels = function(x) ifelse(x %in% c(0, 400), x, "")) + theme(panel.spacing = unit(5, "pt")), keyD)

  list(C = C, D = D)
}

# ---------------------------------------------------------------- figure_s10_waveform_features: from the network output to measurable features of the median beat
fig_s10 <- function() {
  mb <- rd("morph_beats.csv"); ck <- rd("morph_checks.csv"); pf <- rd("beat_index_performance.csv"); sg <- rd("beat_single_features.csv")
  lv <- c(P5 = "5th", P25 = "25th", P50 = "50th", P75 = "75th", P95 = "95th"); lvc <- setNames(RAMP$red5, names(lv))
  m <- ck %>% filter(check == "morph") %>% mutate(i = match(input, names(lv))) %>% arrange(i)
  # A: median beats decoded along the HF-ECGNet-EF output, all 12 leads
  ad <- mb %>% mutate(lead = factor(lead, levels = leads12), level = factor(level, levels = names(lv)))
  A <- decoded_beats(ad, lvc, nrow = 2) / ramp_key(RAMP$red5, lv, sprintf("%.0f%%", 100 * m$probability), "Percentile of the HF-ECGNet-EF output", "Output with the beat repeated over 10 s", width = .36, centre = .62) +
    plot_layout(heights = unit(c(1, .3), c("null", "in")))

  # B: each decoded beat fed back to the network: level it was decoded for (open) -> output for the decoded beat (filled)
  rb <- m %>% transmute(type = "row", label = lv[input], target = target_probability, out = probability, col = lvc[input], t1 = pct(target_probability, 1), t2 = pct(probability, 1))
  marksB <- function(map, r) list(
    geom_segment(data = r, aes(x = map(target), xend = map(out), y = y, yend = y), colour = "#C9C9C6", linewidth = pt_lw(2.2), lineend = "round"),
    geom_point(data = r, aes(x = map(target), y = y, colour = col), shape = 21, fill = "white", stroke = .7, size = P_SIZE * .8), scale_colour_identity(), ring_point(aes(x = map(out), y = y, fill = col), r))
  B <- row_chart(rb, c(.22, .62), c(0, 1), seq(0, 1, .25), labels = c("0", "25", "50", "75", "100"), xlab = "HF-ECGNet-EF probability (%)", marks = marksB, label_head = "Percentile",
                 cols = list(list(x = .745, col = "t1", hjust = .5), list(x = .915, col = "t2", hjust = .5))) +
    annotate("point", x = .685, y = 0, shape = 21, fill = "white", colour = INK2, stroke = .7, size = P_SIZE * .8) + annotate("text", x = .705, y = 0, label = "Target", hjust = 0, size = T_AX, fontface = "bold") +
    head_key(.845, "Output", INK2, dx = .024)

  # C: the 5th-percentile beat with one segment taken from the 95th-percentile beat
  sw <- ck %>% filter(check == "segment swap")
  sw_lab <- c(`low-score beat (P5)` = "5th-percentile beat", `P5 + P wave of P95` = "with the P wave of the 95th", `P5 + QRS complex of P95` = "with the QRS complex of the 95th",
              `P5 + ST-T segment of P95` = "with the ST-T segment of the 95th", `high-score beat (P95)` = "95th-percentile beat")
  base <- sw$probability[sw$input == "low-score beat (P5)"]
  rc <- sw %>% transmute(type = "row", label = ifelse(input %in% names(sw_lab), sw_lab[input], input), p = probability, whole = input == "high-score beat (P95)", txt = pct(probability, 1))
  marksC <- function(map, r) list(
    geom_rect(data = r, aes(xmin = map(0), xmax = map(p), ymin = y - .3, ymax = y + .3, fill = I(ifelse(whole, RAMP$red5[5], RAMP$red5[4])))),
    geom_rect(data = r %>% filter(!whole), aes(xmin = map(0), xmax = map(pmin(p, base)), ymin = y - .3, ymax = y + .3), fill = RAMP$red5[1]),
    geom_text(data = r, aes(x = map(p) + .015, y = y, label = txt), hjust = 0, size = T_AX, colour = INK, family = FONT))
  C <- row_chart(rc, c(.50, .93), c(0, 1), seq(0, 1, .25), labels = c("0", "25", "50", "75", "100"), xlab = "HF-ECGNet-EF probability (%)", marks = marksC, label_head = "Beat fed to the network")

  # D: AUROC of each of the 12 most important measurements used alone
  top <- sg %>% filter(set %in% lvef_sets, importance_rank <= 12) %>% mutate(x = match(set, lvef_sets), y = importance_rank, name = feature_label(feature))
  nm <- top %>% distinct(y, name) %>% arrange(y)
  D <- ggplot(top, aes(x, y)) + geom_tile(aes(fill = auroc), width = .975, height = .92) + geom_text(aes(label = sprintf("%.3f", auroc))) +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(.5, max(top$auroc)), guide = "none") +
    scale_x_continuous(breaks = seq_along(lvef_sets), labels = set_labs2[lvef_sets], position = "top", expand = c(0, 0)) + scale_y_reverse(breaks = nm$y, labels = nm$name, expand = c(0, 0)) + labs(x = NULL, y = NULL) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x.top = element_text(face = "bold", size = S_AXIS, lineheight = .95, vjust = 0), axis.text.y = element_text(hjust = 0))

  # E: AUROC of models built from the k most important of the 98 measurements, with the two reference models of each cohort
  ns <- pf %>% filter(model == "HF-ECGNet-EF", set %in% lvef_sets)
  hdr <- setNames(vapply(lvef_sets, function(s_) facet_md(set_labs[[s_]], sprintf("LVEF <50%%: %s of %s", comma(ns$events[ns$set == s_]), comma(ns$n[ns$set == s_]))), ""), lvef_sets)
  kd <- pf %>% filter(set %in% lvef_sets, grepl("^Top |^All 98", model)) %>%
    mutate(k = ifelse(grepl("^All", model), 98, suppressWarnings(as.numeric(sub("Top ([0-9]+).*", "\\1", model)))), facet = factor(hdr[set], levels = hdr))
  ref <- pf %>% filter(set %in% lvef_sets, (model == "HF-ECGNet-EF" | grepl("^Conventional ECG", model))) %>% mutate(role = ifelse(model == "HF-ECGNet-EF", "ai", "conv"), facet = factor(hdr[set], levels = hdr))
  ylE <- c(min(.5, floor(min(kd$auroc_ci_low) * 50) / 50), .92)
  endE <- bind_rows(kd %>% filter(k == max(k)) %>% transmute(facet, auroc), ref %>% transmute(facet, auroc)) %>% group_by(facet) %>%
    mutate(ly = spread_labels(auroc, .034, lo = ylE[1] + .02, hi = ylE[2] - .015)) %>% ungroup()
  E <- ggplot(kd, aes(k, auroc)) + geom_segment(data = ref, aes(x = 1, xend = 98, y = auroc, yend = auroc, colour = I(PAL[role])), linewidth = LW_THIN, linetype = "42") +
    geom_ribbon(aes(ymin = auroc_ci_low, ymax = auroc_ci_high), fill = COHORT[1], alpha = .13) + geom_line(colour = COHORT[1], linewidth = LW_LINE) + ring_point(fill = COHORT[1]) +
    geom_text(data = endE, aes(x = 98 * 1.22, y = ly, label = sprintf("%.3f", auroc)), hjust = 0) +
    facet_wrap(~facet, nrow = 1) + scale_x_log10(breaks = c(1, 3, 5, 10, 20, 40, 98), limits = c(.9, 290), expand = c(0, 0), guide = guide_axis(cap = "upper")) +
    scale_y_continuous(limits = ylE, breaks = seq(.5, .9, .1), expand = c(0, 0)) + coord_cartesian(clip = "off") +
    labs(x = "Number of median-beat measurements, most important first (log scale)", y = "AUROC for LVEF <50%") + theme_paper("y") + strip_md() + theme(panel.spacing = unit(8, "pt"), axis.title.x = element_text(hjust = .45))
  keyE <- key_row(c("Model of k measurements (95% CI)", "HF-ECGNet-EF", "Conventional ECG model"), c(COHORT[1], PAL[["ai"]], PAL[["conv"]]), kind = "line")

  mid <- ((panel(B, "B", "Decoded beats fed back to the network") / panel(C, "C", "One segment exchanged")) | panel(D, "D", "Twelve most important measurements, one at a time")) + plot_layout(widths = c(3.35, 3.85))
  fb <- parts_findings_beats()$D     # mean median beat by ECG result (the k-measurement panel E above repeats Figure 4D and is not drawn)
  p <- panel(A, "A", "Median beats along the HF-ECGNet-EF output, 12 leads") / mid / panel(fb, "E", "Mean median beat by ECG result (MIMIC-Inpatient test)") + plot_layout(heights = c(3.35, 3.0, 2.05))
  save_supp(p, "figure_s10_waveform_features", 8.4)
}

# ---------------------------------------------------------------- parts_before_change(): the ECG waveform before a change in LVEF category
parts_before_change <- function() {     # A and C are used in figure_s9_attribution_before_change
  ix <- rd("prechange_indices.csv"); fe <- rd("prechange_features.csv"); bt <- rd("prechange_beats.csv")
  # A: mean median beat at the baseline ECG (baseline LVEF >= 50%), by what the later echocardiograms showed; grey = LVEF <50% at the ECG (training patients)
  g_raw <- unique(bt$group); g_ref <- g_raw[grepl("reference", g_raw)]; g_dec <- "Later LVEF <50%"; g_stay <- setdiff(g_raw, c(g_ref, g_dec))
  gc <- setNames(c(MUTED, PAL[["clin"]], PAL[["ai"]]), c(g_ref, g_stay, g_dec)); nn <- bt %>% distinct(group, n)
  ad <- bt %>% mutate(lead = factor(lead, levels = intersect(leads12, unique(bt$lead))), group = factor(group, levels = names(gc)))
  keyA <- key_row(c(sprintf("Later LVEF <50%% (n = %s)", comma(nn$n[nn$group == g_dec])), sprintf("LVEF stayed ≥50%% (n = %s)", comma(nn$n[nn$group == g_stay])), "LVEF <50% at the ECG, training patients"),
                  gc[c(g_dec, g_stay, g_ref)], kind = "line", gap = .2)
  A <- key_under(mean_beats(ad, gc, ribbon = c(g_dec, g_stay), lw = setNames(c(pt_lw(.55), LW_THIN, LW_THIN), names(gc))), keyA)

  # B: adjusted hazard ratio per 1 SD of each ECG model for the two later changes; two forests on the same rows
  ml <- c(`HF-ECGNet-EF` = "HF-ECGNet-EF", `All 98 waveform measurements` = "Waveform-measurement model, all measurements", `Five most important measurements` = "Waveform-measurement model, 5 most important",
          `Conventional ECG model` = "Conventional ECG model")
  mcol <- c(`HF-ECGNet-EF` = PAL[["ai"]], `All 98 waveform measurements` = COHORT[1], `Five most important measurements` = COHORT[1], `Conventional ECG model` = PAL[["conv"]])
  combos <- ix %>% distinct(model, set) %>% mutate(mi = match(model, names(ml))) %>% arrange(mi)
  rows_of <- function(dir_, head, fill, labels) bind_rows(tibble(type = "head", label = head, head_fill = fill), bind_rows(lapply(names(ml), function(m_) { cb <- combos %>% filter(model == m_)
    bind_rows(tibble(type = "sub", label = if (labels) ml[[m_]] else ""), bind_rows(lapply(cb$set, function(s_) { r <- ix %>% filter(direction == dir_, model == m_, set == s_)
      tibble(type = "row", label = if (labels) set_labs[[s_]] else "", est = r$hr_per_sd, lo = r$hr_ci_low, hi = r$hr_ci_high, col = mcol[[m_]], txt = ci_txt(r$hr_per_sd, r$hr_ci_low, r$hr_ci_high, 2),
             auc = sprintf("%.3f", r$auroc), ev = sprintf("%s/%s", comma(r$events), comma(r$n))) }))) })))
  r1 <- rows_of("decline", "Later LVEF <50% (baseline LVEF ≥50%)", TINT[["ai"]], TRUE); r2 <- rows_of("recovery", "Later LVEF ≥50% (baseline LVEF <50%)", TINT[["clin"]], FALSE)
  yrow <- which(r1$type == "row"); brk <- c(.25, .5, 1, 2, 4); lim <- c(.22, 4.6)
  auc_col <- function(rows, x) annotate("text", x = x, y = c(0, yrow), label = c("AUROC", rows$auc[yrow]), hjust = 1, size = T_AX, fontface = c("bold", rep("plain", length(yrow))))
  B1 <- forest_banded(r1, c(.45, .665), lim, brk, 1, "Adjusted HR per 1 SD (95% CI; log scale)", "HR (95% CI)", labels = c("0.25", "0.5", "1", "2", "4"), trans = "log10", txt_x = .685) + auc_col(r1, .995)
  B2 <- forest_banded(r2, c(.03, .37), lim, brk, 1, "Adjusted HR per 1 SD (95% CI; log scale)", "HR (95% CI)", labels = c("0.25", "0.5", "1", "2", "4"), trans = "log10", txt_x = .40) + auc_col(r2, .985)
  evn <- function(dir_) { r <- ix %>% filter(direction == dir_) %>% distinct(set, events, n)
    paste(sprintf("%s %s/%s", set_labs[r$set], comma(r$events), comma(r$n)), collapse = ", ") }
  B <- (B1 | B2) + plot_layout(widths = c(4.25, 2.95)) +
    plot_annotation(caption = sprintf("Events / patients. Later LVEF <50%%: %s. Later LVEF ≥50%%: %s.", evn("decline"), evn("recovery")), theme = theme(plot.caption = element_text(margin = margin(t = 2)), plot.margin = margin(0, 0, 0, 0)))

  # C: each of the 98 measurements: difference between LVEF <50% and >=50% at the ECG (x) against its hazard ratio for the later change (y)
  dl <- c(decline = "Later LVEF <50% (baseline LVEF ≥50%)", recovery = "Later LVEF ≥50% (baseline LVEF <50%)")
  fx <- fe %>% mutate(facet = factor(dl[direction], levels = dl), name = feature_label(feature), hr_ = exp(coef)) %>% group_by(direction) %>% mutate(show = rank(-abs(coef), ties.method = "first") <= 7) %>% ungroup()
  xr <- max(abs(fx$cross_sectional_difference)) * 1.1; yr <- exp(max(abs(fx$coef)) * 1.28)
  rho <- fx %>% group_by(facet, direction) %>% summarise(r = first(spearman), .groups = "drop") %>%
    mutate(label = minus(sprintf("Spearman ρ **%.2f** across all measurements", r)))
  quad <- bind_rows(tibble(direction = "decline", xmin = c(0, -xr), xmax = c(xr, 0), ymin = c(1, 1 / yr), ymax = c(yr, 1)), tibble(direction = "recovery", xmin = c(0, -xr), xmax = c(xr, 0), ymin = c(1 / yr, 1), ymax = c(1, yr))) %>%
    mutate(facet = factor(dl[direction], levels = dl))
  nice <- function(v) v[v > 1 / yr & v < yr]
  # what the shaded quadrants mean, in their outer corners (in the recovery facet the upper-left corner holds the correlation box, so that note sits under it)
  qnote <- tibble(direction = c("decline", "decline", "recovery", "recovery"), x = c(xr, -xr, -xr, xr) * .97, y = c(yr^.97, yr^-.97, yr^.68, yr^-.97),
                  hj = c(1, 0, 0, 1), vj = c(1, 0, 1, 0),
                  label = c("Higher in LVEF <50%\n\u2192 later decline", "Lower in LVEF <50%\n\u2192 later decline", "Lower in LVEF <50%\n\u2192 less recovery", "Higher in LVEF <50%\n\u2192 less recovery")) %>%
    mutate(facet = factor(dl[direction], levels = dl))
  # the seven measurements whose hazard ratio is furthest from 1 in each facet are named in the two corners that hold few points (they depend on the sign of the
  # correlation), joined to their points by thin lines; label heights are spread from the data
  ly <- log(yr); gap <- .055
  lb <- bind_rows(lapply(names(dl), function(d_) { d <- fx %>% filter(direction == d_, show); pos <- rho$r[rho$direction == d_] > 0; up <- d %>% filter(hr_ > 1); lo <- d %>% filter(hr_ <= 1)
    if (nrow(up)) up <- up %>% mutate(lx = if (pos) -.035 else .2, hj = if (pos) 1 else 0, ly = exp(spread_labels(log(hr_), gap, lo = if (pos) .03 else log(1.3), hi = ly * if (pos) .6 else .93)))
    if (nrow(lo)) lo <- lo %>% mutate(lx = if (pos) .035 else -.19, hj = if (pos) 0 else 1, ly = exp(spread_labels(log(hr_), gap, lo = -ly * .93, hi = if (pos) -.03 else log(.76))))
    bind_rows(up, lo) }))
  C <- ggplot(fx, aes(cross_sectional_difference, hr_)) + geom_rect(data = quad, aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax), fill = BAND, inherit.aes = FALSE) + ref_h(1) + ref_v(0) +
    geom_segment(data = lb, aes(xend = lx, yend = ly), colour = REF, linewidth = LW_GRID) +
    geom_point(shape = 21, fill = COHORT[2], colour = "white", stroke = P_STROKE * .8, size = P_SIZE * .8) +
    geom_text(data = lb, aes(x = lx + ifelse(hj == 1, -.012, .012), y = ly, label = name, hjust = hj)) +
    callout(rho, aes(x = -xr * .97, y = yr^.95, label = label)) +
    geom_text(data = qnote, aes(x = x, y = y, label = label, hjust = hj, vjust = vj), size = T_ANN, colour = MUTED, family = FONT, lineheight = .95, inherit.aes = FALSE) + facet_wrap(~facet, nrow = 1) +
    scale_y_log10(breaks = nice(c(.6, .7, .8, 1, 1.25, 1.5, 1.75)), limits = c(1 / yr, yr), expand = c(0, 0)) + scale_x_continuous(limits = c(-xr, xr), breaks = seq(-.6, .6, .3), labels = lab_minus, expand = c(0, 0)) +
    labs(x = "Standardized difference at the ECG\n(LVEF <50% minus ≥50%)", y = "Adjusted HR per 1 SD\nfor the later change") + strip_pill() + theme(panel.spacing = unit(14, "pt"))
  keyC <- NULL

  list(A = A, C = C, keyC = keyC)     # panel B (ECG models and the later change) is not returned; its estimates are in Table S6C
}

# ---------------------------------------------------------------- parts_beyond_measurements(): information used by the network beyond the 98 measurements
parts_beyond_measurements <- function() {     # writes figure_s13_beyond_measurements; not in the figure list of this script
  ly <- rd("beyond_layers.csv") %>% filter(set %in% lvef_sets); sh <- rd("beyond_shapley.csv") %>% filter(set %in% lvef_sets); pf <- rd("beyond_profile.csv") %>% filter(set %in% lvef_sets); cp <- rd("beyond_components.csv")
  il <- c("98 waveform measurements", "Median beat, coarse shape (24 latent factors)", "Median beat", "Full 10-s ECG"); ih <- c("Waveform\nmeasurements", "24 latent\nfactors", "Median\nbeat", "Full 10-s\nECG")
  ic <- RAMP$red5[c(1, 2, 3, 5)]      # inputs in order of increasing detail: one hue, light to dark
  # A: share of the variance of the network output (full ECG) reproduced from each input: annotated tiles
  a <- ly %>% mutate(x = match(input, il), y = match(set, lvef_sets), ref = r2_ci_low > .99999)
  A <- ggplot(a, aes(x, y)) + geom_tile(aes(fill = r2_full_ecg), width = .975, height = .92) +
    geom_text(aes(label = pct(r2_full_ecg)), size = T_BASE, fontface = "bold", vjust = -.2) + geom_text(data = a %>% filter(!ref), aes(label = sprintf("(%.0f–%.0f)", 100 * r2_ci_low, 100 * r2_ci_high)), vjust = 1.45) +
    geom_text(data = a %>% filter(ref), aes(label = "reference"), vjust = 1.45, colour = "#5C5C5C") +
    annotate("segment", x = seq_along(il) - .4, xend = seq_along(il) + .4, y = .44, yend = .44, colour = ic, linewidth = pt_lw(1.6)) +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(min(.5, min(a$r2_full_ecg)), 1), guide = "none") +
    scale_x_continuous(breaks = seq_along(il), labels = ih, position = "top", expand = c(0, 0)) + scale_y_reverse(breaks = seq_along(lvef_sets), labels = set_labs2[lvef_sets], limits = c(length(lvef_sets) + .5, .38), expand = c(0, 0)) +
    coord_cartesian(clip = "off") + labs(x = NULL, y = NULL) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x.top = element_text(face = "bold", size = S_AXIS, lineheight = .95, vjust = 0), axis.text.y = element_text(hjust = 0, lineheight = .95))

  # B: AUROC for LVEF <50% of the same four inputs, one row per cohort
  rb <- tibble(type = "row", key = lvef_sets, label = set_labs[lvef_sets])
  xl <- c(floor(min(ly$auroc_ci_low) * 20) / 20, ceiling(max(ly$auroc_ci_high) * 20) / 20)
  marksB <- function(map, r) { d <- ly %>% mutate(ii = match(input, il), y = match(set, r$key) + c(-.3, -.1, .1, .3)[ii])
    list(geom_segment(data = d, aes(x = map(auroc_ci_low), xend = map(auroc_ci_high), y = y, yend = y, colour = I(ic[ii])), linewidth = LW_CI), ring_point(aes(x = map(auroc), y = y, fill = I(ic[ii])), d)) }
  B <- row_chart(rb, c(.46, .96), xl, seq(xl[1], xl[2], .05), labels = sprintf("%.2f", seq(xl[1], xl[2], .05)), xlab = "AUROC for LVEF <50% (95% CI)", marks = marksB, label_head = "Cohort") +
    labs(caption = "Colours: the four inputs, as under the column headings of A.") + theme(plot.caption = element_text(margin = margin(t = 4)))

  # C: where the fine detail of the beat is: Shapley share of the gap in R² between the 24 latent factors and the median beat
  fl <- c(segment = "By segment of the beat", band = "By frequency band", leads = "By lead group")
  pn <- c(`Before the QRS (P wave, PR segment)` = "Before the QRS", `QRS complex` = "QRS complex", `After the QRS (ST-T)` = "After the QRS", `<15 Hz` = "<15 Hz", `15-40 Hz` = "15–40 Hz", `>40 Hz` = ">40 Hz",
          `Limb leads` = "Limb leads", `V1-V3` = "V1–V3", `V4-V6` = "V4–V6")
  x <- sh %>% filter(metric == "r2") %>% mutate(fi = match(family, names(fl)), facet = factor(fl[family], levels = fl), si = match(set, lvef_sets)) %>% group_by(family) %>% mutate(px = match(part, unique(part))) %>% ungroup() %>%
    mutate(gx = 10 * fi + px, xx = gx + c(-.2, 0, .2)[si])
  xlab_C <- x %>% distinct(gx, part) %>% mutate(lab = ifelse(part %in% names(pn), pn[part], part))
  ymaxC <- ceiling(max(100 * x$share_ci_high) / 10) * 10
  C <- ggplot(x) + geom_rect(data = x %>% distinct(facet, gx) %>% group_by(facet) %>% filter(gx != median(gx)) %>% ungroup(), aes(xmin = gx - .5, xmax = gx + .5, ymin = -Inf, ymax = Inf), fill = BAND) +
    geom_hline(yintercept = seq(20, ymaxC, 20), colour = GRID, linewidth = LW_GRID) + ref_h(0) +     # grid over the bands
    geom_segment(aes(x = xx, xend = xx, y = 0, yend = 100 * share, colour = I(COHORT[si])), linewidth = LW_GRID, alpha = .7) +
    geom_segment(aes(x = xx, xend = xx, y = 100 * share_ci_low, yend = 100 * share_ci_high, colour = I(COHORT[si])), linewidth = LW_CI) +
    geom_point(aes(x = xx, y = 100 * share, shape = I(COHORT_SHAPE[si]), fill = I(COHORT[si])), colour = "white", stroke = P_STROKE, size = P_SIZE) +
    facet_wrap(~facet, nrow = 1, scales = "free_x") + scale_x_continuous(breaks = xlab_C$gx, labels = xlab_C$lab, expand = c(0, 0)) + scale_y_continuous(limits = c(0, ymaxC), breaks = seq(0, ymaxC, 20), expand = c(0, 0)) +
    coord_cartesian(clip = "off") + labs(x = NULL, y = "Share of the gap (%; 95% CI)") + theme_paper() + theme(axis.ticks.x = element_blank(), axis.line.x = element_blank(), panel.spacing = unit(12, "pt"))
  C <- key_under(C, key_row(set_labs[lvef_sets], COHORT[seq_along(lvef_sets)], shapes = COHORT_SHAPE[seq_along(lvef_sets)], gap = .2), h = .2)

  # D: detail added back in one 40-ms window; a median beat on the same time axis shows where the window falls
  tp <- pf %>% filter(kind == "time"); win <- min(diff(sort(unique(as.numeric(tp$part)))))      # width of the window (ms)
  tp <- tp %>% mutate(t = as.numeric(part) + win / 2, share = 100 * r2_gain / gap_r2, si = match(set, lvef_sets)); xlD <- c(-310, 510)
  ymaxD <- ceiling(max(tp$share) / 5) * 5; ky <- ymaxD - (seq_along(lvef_sets) - .4) * ymaxD * .1; kx <- 80
  Dm <- ggplot(tp, aes(t, share)) + ref_h(0) + geom_line(aes(group = set, colour = I(COHORT[si]), linewidth = I(ifelse(si == 1, LW_LINE, LW_THIN)))) +
    geom_point(aes(shape = I(COHORT_SHAPE[si]), fill = I(COHORT[si])), colour = "white", stroke = P_STROKE * .8, size = P_SIZE * .8) +
    annotate("segment", x = kx, xend = kx + 40, y = ky, yend = ky, colour = COHORT[seq_along(lvef_sets)], linewidth = LW_THIN) +
    annotate("point", x = kx + 20, y = ky, shape = COHORT_SHAPE[seq_along(lvef_sets)], fill = COHORT[seq_along(lvef_sets)], colour = "white", stroke = P_STROKE * .8, size = P_SIZE * .8) +
    annotate("text", x = kx + 52, y = ky, label = set_labs[lvef_sets], hjust = 0, size = T_ANN) +
    scale_x_continuous(breaks = seq(-200, 400, 200), labels = lab_minus, limits = xlD, expand = c(0, 0)) + scale_y_continuous(labels = lab_minus, limits = c(min(-5, floor(min(tp$share))), ymaxD), expand = c(0, 0)) +
    labs(x = sprintf("Centre of the %.0f-ms window, time from R peak (ms)", win), y = "Share of the gap recovered (%)") + theme_paper("xy")
  bt <- rd("morph_beats.csv") %>% filter(level == "P50", lead == "II", time_ms >= xlD[1], time_ms <= xlD[2])
  Dt <- ggplot(bt, aes(time_ms, value)) + geom_line(colour = INK2, linewidth = LW_THIN) + annotate("text", x = xlD[2], y = max(bt$value), label = "Median beat, lead II", hjust = 1, vjust = 1, colour = MUTED, size = T_ANN) +
    scale_x_continuous(limits = xlD, expand = c(0, 0)) + coord_cartesian(clip = "off") + theme_blank()
  D <- Dt / Dm + plot_layout(heights = unit(c(.3, 1), c("in", "null")))

  # E: detail added back in one lead: share of the gap recovered, annotated tiles
  lp <- pf %>% filter(kind == "lead") %>% mutate(x = match(part, leads12), y = match(set, lvef_sets), share = 100 * r2_gain / gap_r2)
  E <- ggplot(lp, aes(x, y)) + geom_tile(aes(fill = share), width = .95, height = .92) + geom_text(aes(label = sprintf("%.0f", share))) +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(0, NA), guide = "none") + scale_x_continuous(breaks = seq_along(leads12), labels = leads12, position = "top", expand = c(0, 0)) +
    scale_y_reverse(breaks = seq_along(lvef_sets), labels = set_labs2[lvef_sets], expand = c(0, 0)) + labs(x = NULL, y = NULL, caption = "Cell: share of the gap recovered when the detail of this lead alone is added back (%).") +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x.top = element_text(face = "bold", size = S_AXIS), axis.text.y = element_text(hjust = 0, lineheight = .95), plot.caption = element_text(margin = margin(t = 4)))

  # F: the output split into three additive parts, entered together: current LVEF <50% (odds ratio) and later LVEF <50% (hazard ratio)
  cl <- c(`Explained by the 98 measurements` = "Explained by the measurements", `Median beat beyond the measurements` = "Added by the median beat", `Beyond the median beat` = "Added by the rest of the ECG")
  ordF <- c("test", "hf_fresh", "pooled", "echonext_test")
  rowsF <- function(outcome_) { d <- cp %>% filter(outcome == outcome_); sets <- intersect(ordF, d$set)
    bind_rows(lapply(names(cl), function(c_) bind_rows(tibble(type = "sub", label = cl[[c_]]), bind_rows(lapply(sets, function(s_) { r <- d %>% filter(component == c_, set == s_)
      tibble(type = "row", label = set_labs[[s_]], est = r$estimate, lo = r$ci_low, hi = r$ci_high, col = PAL[["ai"]], txt = ci_txt(r$estimate, r$ci_low, r$ci_high, 2)) }))))) }
  f1 <- rowsF("LVEF <50%"); f2 <- rowsF("Later LVEF <50%"); rh <- .152      # rh: row height in inches, the same in both forests
  F1 <- forest_banded(f1, c(.44, .72), c(.9, 17), c(1, 2, 4, 8, 16), 1, "Odds ratio per 1 SD (95% CI; log scale)", "OR (95% CI)", trans = "log10", txt_x = .745, label_head = "Current LVEF <50%")
  F2 <- forest_banded(f2, c(.47, .72), c(.45, 4.6), c(.5, 1, 2, 4), 1, "Hazard ratio per 1 SD (95% CI; log scale)", "HR (95% CI)", labels = c("0.5", "1", "2", "4"), trans = "log10", txt_x = .745, label_head = "Later LVEF <50% (baseline LVEF ≥50%)")
  F_ <- (F1 | (F2 / plot_spacer() + plot_layout(heights = unit(c((nrow(f2) + 1) * rh, 1), c("in", "null"))))) + plot_layout(widths = c(3.8, 3.4), heights = unit((nrow(f1) + 1) * rh, "in"))
  hF <- (nrow(f1) + 1) * rh + .68

  p <- ((panel(D, "A", "Detail added back in one time window") | panel(E, "B", "Detail added back in one lead")) + plot_layout(widths = c(3.5, 3.7))) /     # panels A-C above are built but not drawn
    panel(F_, "C", "Three parts of the network output entered together") + plot_layout(heights = c(2.05, hF))
  save_supp(p, "figure_s13_beyond_measurements", 2.05 + hF)
}

# ---------------------------------------------------------------- parts_ig_occlusion(): integrated gradients (three example ECGs) and single-lead occlusion
# grad_key(): continuous colour bar with tick labels and a title at the left (key of a colour gradient along a waveform)
grad_key <- function(pal_fun, title, at = seq(0, 1, .25), labels = c("0", "0.25", "0.5", "0.75", "1"), width = .3, centre = .5, n = 150) {
  x0 <- centre - width / 2; g <- tibble(i = seq_len(n), v = (i - .5) / n, xmin = x0 + (i - 1) * width / n, xmax = xmin + 1.03 * width / n, col = pal_fun(v))
  ggplot(g) + geom_rect(aes(xmin = xmin, xmax = xmax, ymin = .66, ymax = 1, fill = col)) + scale_fill_identity() +
    annotate("text", x = x0 + at * width, y = .5, label = labels, vjust = 1, size = T_ANN, colour = INK, family = FONT) +
    annotate("text", x = x0 - .012, y = .83, label = title, hjust = 1, vjust = .5, size = T_ANN, colour = INK, family = FONT) +
    coord_cartesian(xlim = c(0, 1), ylim = c(0, 1.02), expand = FALSE, clip = "off") + theme_blank()
}
parts_ig_occlusion <- function() {     # not called by the figure functions of this script; returns the LVEF example (A) and the occlusion (E)
  tr <- rd("attribution_cases.csv"); ls <- rd("attribution_leads.csv"); occl <- rd("lead_occlusion.csv")
  tasks <- c(lvef = "LVEF <50%", mortality_90d = "90-day death", mortality_365d = "365-day death"); model_of <- c(lvef = "HF-ECGNet-EF", mortality_90d = "HF-ECGNet-Mort", mortality_365d = "HF-ECGNet-Mort")
  att_cols <- c(SLATE[["light"]], MID[["ai"]], PAL[["ai"]], RAMP$red5[5]); att_at <- c(0, .12, .35, 1)      # most of the trace has a low attribution: the scale is stretched at the low end
  # A-C: leads II and V1 of one ECG per endpoint, coloured by the attribution (scaled to the largest value of that ECG)
  case_panel <- function(task_, last) {
    d <- tr %>% filter(task == task_) %>% mutate(lead = factor(lead, levels = c("II", "V1"))) %>% group_by(lead) %>% arrange(time_s, .by_group = TRUE) %>% mutate(xend = lead(time_s), yend = lead(signal)) %>% ungroup() %>% filter(!is.na(xend))
    ggplot(d, aes(time_s, signal, xend = xend, yend = yend, colour = attribution)) + geom_segment(linewidth = pt_lw(.6), lineend = "round") + facet_wrap(~lead, nrow = 1, scales = "free_y") +
      scale_colour_gradientn(colours = att_cols, values = att_at, limits = c(0, 1), guide = "none") + scale_x_continuous(breaks = 0:10, limits = c(0, 10), expand = expansion(mult = .008)) +
      scale_y_continuous(labels = lab_minus, breaks = breaks_extended(4)) + labs(x = if (last) "Time (s)" else NULL, y = "Amplitude (z)") + theme_paper("xy") +
      theme(panel.spacing = unit(14, "pt"), strip.text = element_text(margin = margin(1, 3, 1, 1)), axis.text.x = if (last) element_text() else element_blank())
  }
  head_of <- function(task_) sprintf("%s, %s: predicted probability %.2f", tasks[[task_]], model_of[[task_]], ls$predicted_risk[ls$task == task_][1])
  key <- grad_key(scales::gradient_n_pal(att_cols, att_at), "Integrated-gradients attribution, share of the largest value in the ECG", width = .26, centre = .7)
  C <- case_panel("mortality_365d", TRUE) / key + plot_layout(heights = unit(c(1, .26), c("null", "in")))

  # D: share of the absolute attribution by lead in the same three ECGs
  sh <- ls %>% mutate(x = match(lead, leads12), y = match(task, names(tasks)))
  D <- ggplot(sh, aes(x, y)) + geom_tile(aes(fill = share), width = .97, height = .9) + geom_text(aes(label = sprintf("%.1f", 100 * share))) +
    scale_fill_gradient(low = HEAT_LOW, high = HEAT_HIGH, limits = c(0, NA), guide = "none") + scale_x_continuous(breaks = seq_along(leads12), labels = leads12, position = "top", expand = c(0, 0)) +
    scale_y_reverse(breaks = seq_along(tasks), labels = tasks, expand = c(0, 0)) + labs(x = NULL, y = NULL) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x.top = element_text(face = "bold", size = S_AXIS), axis.text.y = element_text(hjust = 0))

  # E: fall in AUROC when one lead is set to zero in every ECG of the MIMIC-Inpatient test set
  oh <- occl %>% distinct(task, n, events, auroc_intact)
  hdr <- setNames(vapply(names(tasks), function(t_) { r <- oh[oh$task == t_, ]; facet_md(sprintf("%s, %s", tasks[[t_]], model_of[[t_]]), sprintf("%s of %s; AUROC with all leads %.3f", comma(r$events), comma(r$n), r$auroc_intact)) }, ""), names(tasks))
  o <- occl %>% mutate(y = match(lead, leads12), facet = factor(hdr[task], levels = hdr), sig = ci_low > 0 | ci_high < 0)
  xo <- c(floor(min(o$ci_low) * 200) / 200, ceiling(max(o$ci_high) * 200) / 200)
  E <- ggplot(o, aes(delta, y)) + annotate("rect", xmin = -Inf, xmax = Inf, ymin = .5, ymax = 6.5, fill = BAND) +
    geom_vline(xintercept = Filter(function(b) b >= xo[1] & b <= xo[2], seq(-.01, .02, .01)), colour = GRID, linewidth = LW_GRID) + ref_v(0) +     # grid over the band
    geom_segment(aes(x = ci_low, xend = ci_high, yend = y), colour = PAL[["ai"]], linewidth = LW_CI) +
    geom_point(data = o %>% filter(!sig), shape = 21, fill = "white", colour = PAL[["ai"]], stroke = .7, size = P_SIZE * .8) + ring_point(data = o %>% filter(sig), fill = PAL[["ai"]]) +
    facet_wrap(~facet, nrow = 1) + scale_y_reverse(breaks = seq_along(leads12), labels = leads12, limits = c(12.5, .5), expand = c(0, 0)) +
    scale_x_continuous(limits = xo, breaks = seq(-.01, .02, .01), labels = function(v) minus(ifelse(v == 0, "0", sprintf("%.2f", v))), expand = c(0, 0)) +
    labs(x = "Decrease in AUROC when the lead is set to zero (95% CI)", y = NULL) + theme_paper() + strip_md() + theme(axis.line.y = element_blank(), axis.ticks.y = element_blank(), panel.spacing = unit(12, "pt"))
  keyE <- key_row(c("95% CI excludes 0", "95% CI includes 0"), c(PAL[["ai"]], PAL[["ai"]]), hollow = c(FALSE, TRUE))

  list(A = case_panel("lvef", TRUE) / key + plot_layout(heights = unit(c(1, .26), c("null", "in"))), headA = head_of("lvef"), E = E, keyE = keyE)
}

# ---------------------------------------------------------------- figure_s7_mortality: all-cause death — adding the ECG to a clinical model
fig_s7 <- function() {
  perf <- rd("performance.csv") %>% filter(!is.na(auroc)); con <- rd("contrasts.csv"); fixed <- rd("fixed_sequence.csv"); dca <- rd("decision_curve.csv"); cal <- rd("calibration_deciles.csv")
  hz <- c(mortality_90d = "90-day death", mortality_365d = "365-day death")
  mm <- c(age_sex_v2 = "agesex", conv_full = "conv", ecg_v2 = "ai", clin_clin_e = "clin", fusion_v2 = "fus"); mh <- c("Age–sex\nmodel", "Conventional\nECG model", "HF-ECGNet-\nMort", "Clinical\nmodel", "Clinical +\nECG model")
  base <- expand_grid(task = names(hz), set = mort_sets) %>% mutate(type = "row", gi = match(task, names(hz)))
  ny <- nrow(base); ng <- length(mort_sets); grp_mark <- function(x0, x1) annotate("segment", x = x0, xend = x1, y = ng + .5, yend = ng + .5, colour = "white", linewidth = pt_lw(2.5))
  no_axis <- theme(axis.line.x = element_blank(), axis.ticks.x = element_blank(), axis.text.x = element_text(colour = "transparent"))
  # A: AUROC (95% CI) of the five models, annotated tiles; one row per cohort and horizon
  heat <- function(v) scales::seq_gradient_pal(HEAT_LOW, HEAT_HIGH)(scales::rescale(v, from = c(.6, max(.82, max(perf$auroc[perf$task %in% names(hz) & perf$model %in% names(mm)]))), to = c(0, 1)))
  cells <- expand_grid(base %>% mutate(y = row_number()) %>% select(task, set, y), model = names(mm)) %>% left_join(perf %>% select(task, set, model, auroc, auroc_ci_low, auroc_ci_high), by = c("task", "set", "model")) %>%
    mutate(mi = match(model, names(mm)), fill = ifelse(is.na(auroc), BAND, heat(pmax(auroc, .6))))
  marksA <- function(map, r) { g <- .003; ok <- cells %>% filter(!is.na(auroc))
    list(geom_rect(data = cells, aes(xmin = map(mi - .5) + g, xmax = map(mi + .5) - g, ymin = y - .46, ymax = y + .46, fill = fill)),
         geom_text(data = ok, aes(x = map(mi), y = y - .17, label = sprintf("%.3f", auroc)), size = T_BASE, fontface = "bold", colour = INK, family = FONT),
         geom_text(data = ok, aes(x = map(mi), y = y + .21, label = sprintf("(%.3f–%.3f)", auroc_ci_low, auroc_ci_high)), size = T_ANN, colour = INK, family = FONT),
         geom_text(data = cells %>% filter(is.na(auroc)), aes(x = map(mi), y = y, label = "–"), size = T_AX, colour = MUTED, family = FONT),
         annotate("text", x = map(seq_along(mm)), y = -.02, label = mh, size = T_AX, fontface = "bold", lineheight = .9, colour = INK, family = FONT),
         annotate("segment", x = map(seq_along(mm) - .4), xend = map(seq_along(mm) + .4), y = .49, yend = .49, colour = PAL[mm], linewidth = pt_lw(1.6)),
         annotate("text", x = .016, y = tapply(seq_len(ny), base$gi, mean), label = hz, angle = 90, size = T_AX, fontface = "bold", colour = INK, family = FONT), grp_mark(0, 1)) }
  A <- row_chart(base %>% mutate(label = set_labs[set]), c(.255, 1), c(.5, length(mm) + .5), seq_along(mm), xlab = " ", marks = marksA, grid = FALSE, label_head = " ", indent = .034) + no_axis

  # B: paired difference Clinical + ECG minus Clinical model on the same rows; * = Holm-adjusted P < 0.05 among the four contrasts
  holm <- fixed %>% filter(family == "Mortality") %>% transmute(task, set, sig = significant_holm)
  rbw <- base %>% left_join(con %>% filter(contrast == "fusion_v2_minus_clin_clin_e"), by = c("task", "set")) %>% left_join(holm, by = c("task", "set")) %>%
    mutate(label = "", est = delta, lo = ci_low, hi = ci_high, col = PAL[["fus"]], txt = paste0(dci_txt(delta, ci_low, ci_high), ifelse(sig %in% TRUE, "*", "")))
  xb <- ceiling(max(rbw$hi) * 50) / 50
  B <- forest_banded(rbw, c(.04, .43), c(min(-.006, floor(min(rbw$lo) * 200) / 200), xb), seq(0, xb, .02), 0, "ΔAUROC (95% CI)", "ΔAUROC (95% CI)", labels = c("0", sprintf("%.2f", seq(.02, xb, .02))), txt_x = .47) + grp_mark(0, 1)

  # C: the same difference with other clinical models (MIMIC-Inpatient test): open = 90-day death (upper), filled = 365-day death (lower)
  vl <- c(fusion_v2_minus_clin_clin_e = "Clinical model (main analysis)", screened = "EFFECT-HF, sex, creatinine, AF/flutter, plus screened variables", fusion_v1_six_minus_clin_v1_six = "Age, sex, haemoglobin, creatinine, sodium and AF/flutter",
          fusion_effect_v1_minus_clin_effect_v1 = "EFFECT-HF variables available, plus sex, creatinine, AF/flutter", fusion_clin_e_alb_minus_clin_clin_e_alb = "Clinical model plus albumin",
          fusion_clin_e_strict_minus_clin_clin_e_strict = "Clinical model, laboratory values no later than the ECG", fusion_clin_e_prior_minus_clin_clin_e_prior = "Clinical model, comorbidities from earlier admissions")
  scr <- rd("mortality_screened_clinical.csv") %>% filter(kind == "delta", model == "fusion_s - clin_s") %>% transmute(task, set, contrast = "screened", delta, ci_low = delta_ci_low, ci_high = delta_ci_high)
  vd <- bind_rows(con %>% select(task, set, contrast, delta, ci_low, ci_high), scr) %>% filter(task %in% names(hz), set == "test", contrast %in% names(vl)) %>% mutate(vi = match(contrast, names(vl)))
  txt_of <- function(t_) { d <- vd %>% filter(task == t_); dci_txt(d$delta, d$ci_low, d$ci_high)[match(names(vl), d$contrast)] }
  rc <- tibble(type = "row", label = vl, t90 = txt_of("mortality_90d"), t365 = txt_of("mortality_365d"))
  xc <- ceiling(max(vd$ci_high) * 50) / 50
  marksC <- function(map, r) { d <- vd %>% mutate(y = vi + ifelse(task == "mortality_90d", -.18, .18))
    list(annotate("segment", x = map(0), xend = map(0), y = .5, yend = nrow(r) + .5, colour = REF, linewidth = LW_REF),
         geom_segment(data = d, aes(x = map(ci_low), xend = map(ci_high), y = y, yend = y), colour = PAL[["fus"]], linewidth = LW_CI),
         ring_point(aes(x = map(delta), y = y), d %>% filter(task == "mortality_365d"), fill = PAL[["fus"]], shape = SHAPE[["fus"]]),
         geom_point(data = d %>% filter(task == "mortality_90d"), aes(x = map(delta), y = y), shape = SHAPE[["fus"]], fill = "white", colour = PAL[["fus"]], stroke = .7, size = P_SIZE * .8)) }
  C <- row_chart(rc, c(.475, .665), c(-.004, xc), seq(0, xc, .02), labels = c("0", sprintf("%.2f", seq(.02, xc, .02))), xlab = "ΔAUROC from adding HF-ECGNet-Mort (95% CI)", marks = marksC, label_head = "Clinical model",
                 cols = list(list(x = .69, col = "t90"), list(x = .85, col = "t365"))) +
    annotate("point", x = .70, y = 0, shape = SHAPE[["fus"]], fill = "white", colour = PAL[["fus"]], stroke = .7, size = P_SIZE * .8) + annotate("text", x = .712, y = 0, label = "90-day death", hjust = 0, size = T_AX, fontface = "bold") +
    head_key(.85, "365-day death", PAL[["fus"]], SHAPE[["fus"]], dx = .022)

  # B: calibration of Clinical + ECG by tenth of predicted risk, 90-day death (upper) and 365-day death (lower), with the distribution of predicted risk;
  #    the decision curves are in Figure 5D
  fE <- function(s_) factor(set_labs[s_], levels = set_labs[mort_sets])
  cal_row <- function(task_, top, lim) {     # lim: upper end of both axes for this row
    cs <- rd("calibration.csv") %>% filter(task == task_, model == "fusion_v2", set %in% mort_sets)
    ce <- cal %>% filter(task == task_, model == "fusion_v2", set %in% mort_sets, n >= 10) %>% transmute(facet = fE(set), predicted, observed, low, high)
    note <- cs %>% transmute(facet = fE(set), label = sprintf("Slope **%.2f**", cal_slope))
    hist <- bind_rows(lapply(mort_sets, function(s_) {      # prediction table used only when it reproduces the size and the mean predicted risk in figures/data
      path <- file.path(pred_mort, sprintf("%s_%s.csv.gz", task_, s_)); if (!file.exists(path)) return(NULL)
      v <- suppressWarnings(read_csv(path, show_col_types = FALSE, guess_max = 1e5, progress = FALSE, col_select = any_of("fusion_v2"))); if (!"fusion_v2" %in% names(v)) return(NULL)
      v <- v$fusion_v2[!is.na(v$fusion_v2)]; n_exp <- sum(cal$n[cal$task == task_ & cal$model == "fusion_v2" & cal$set == s_])
      if (length(v) != n_exp || abs(mean(v) - cs$mean_predicted[cs$set == s_]) > 1e-6) { message("Figure S7B: prediction table of ", task_, " ", s_, " does not reproduce figures/data; histogram not drawn"); return(NULL) }
      tibble(mid = seq(.05, .95, .1), n = as.integer(table(cut(v, seq(0, 1, .1), include.lowest = TRUE)))) %>% filter(n >= 10, mid + .05 <= lim + 1e-9) %>% mutate(facet = fE(s_), frac = n / max(n), width = .1) }))     # bins beyond the axis are not drawn
    g <- calibration_panel(ce, if (nrow(hist)) hist else NULL, note, col = PAL[["fus"]], tint = MID[["fus"]], xlab = if (top) NULL else "Predicted risk of death", pill = top, lim = lim,
                           ylab = paste0("Observed proportion\n(", c(mortality_90d = "90-day death", mortality_365d = "365-day death")[[task_]], ")"))
    if (top) g else g + theme(strip.text = element_blank(), strip.background = element_blank()) }     # each row has its own axis range, so both rows keep x tick labels
  E <- cal_row("mortality_90d", TRUE, .6) / cal_row("mortality_365d", FALSE, .8) + plot_layout(heights = c(1, 1))

  p <- panel(C, "A", "Adding HF-ECGNet-Mort to other clinical models (MIMIC-Inpatient test)") /     # A and B above repeat Figure 5A-B and are not drawn (numbers in Table S9)
    panel(E, "B", "Calibration, 90-day and 365-day death") + plot_layout(heights = c(1.68, 5.3))
  save_supp(p, "figure_s7_mortality", 7.75)
}

# ---------------------------------------------------------------- figure_s12_operating_points: operating points
fig_s12 <- function() {
  ops <- rd("operating_points.csv")
  rl <- c(youden = "Youden index", sens90 = "90% sensitivity", spec90 = "90% specificity")
  s1 <- c(.375, .585); s2 <- c(.625, .835); lim <- c(0, 100); brk <- seq(0, 100, 25)
  map1 <- function(v) s1[1] + (v - lim[1]) / diff(lim) * diff(s1); map2 <- function(v) s2[1] + (v - lim[1]) / diff(lim) * diff(s2)
  fake <- lim[1] + (map2(brk) - s1[1]) / diff(s1) * diff(lim)      # values that fall on the ticks of the second section when mapped by the first
  # one chart per endpoint: rows = cohort x threshold rule; two sections (sensitivity, specificity): band = central 95% of the values over the
  # thresholds from 1,000 resampled validation sets, line = 95% CI at the threshold used, point = estimate
  op_chart <- function(task_, model_, rules, sets, role, caption = NULL, head = "Cohort") {
    d <- ops %>% filter(task == task_, model == model_, rule %in% rules, set %in% sets) %>% mutate(si = match(set, sets), ri = match(rule, rules)) %>% arrange(si, ri)
    rows <- d %>% transmute(type = "row", label = ifelse(ri == 1, set_labs[set], ""), si, rule, rule_lab = rl[rule], thr = sprintf("%.2f", threshold), ppv = sprintf("%.1f", 100 * ppv), npv = sprintf("%.1f", 100 * npv),
                            col = ifelse(rule == "youden", COHORT[1], PAL[[role]]), tint = ifelse(rule == "youden", SLATE[["light"]], MID[[role]]), hollow = rule == "spec90",
                            se = 100 * sensitivity, se_lo = 100 * sens_ci_low, se_hi = 100 * sens_ci_high, se_rlo = 100 * sens_threshold_range_low, se_rhi = 100 * sens_threshold_range_high,
                            sp = 100 * specificity, sp_lo = 100 * spec_ci_low, sp_hi = 100 * spec_ci_high, sp_rlo = 100 * spec_threshold_range_low, sp_rhi = 100 * spec_threshold_range_high)
    n <- nrow(rows)
    marks <- function(map, r) { bands <- r %>% group_by(si) %>% summarise(y0 = min(y) - .5, y1 = max(y) + .5, .groups = "drop") %>% filter(si %% 2 == 1)
      one <- function(m, e, lo, hi, rlo, rhi) list(
        geom_rect(data = r, aes(xmin = m(.data[[rlo]]), xmax = m(.data[[rhi]]), ymin = y - .3, ymax = y + .3, fill = tint), alpha = .7),
        geom_segment(data = r, aes(x = m(.data[[lo]]), xend = m(.data[[hi]]), y = y, yend = y, colour = col), linewidth = LW_CI),
        geom_point(data = r %>% filter(!hollow), aes(x = m(.data[[e]]), y = y, fill = col), shape = 21, colour = "white", stroke = P_STROKE, size = P_SIZE),
        geom_point(data = r %>% filter(hollow), aes(x = m(.data[[e]]), y = y, colour = col), shape = 21, fill = "white", stroke = .7, size = P_SIZE * .8))
      c(list(geom_rect(data = bands, aes(xmin = 0, xmax = 1, ymin = y0, ymax = y1), fill = BAND),
             annotate("segment", x = c(map1(brk), map2(brk)), xend = c(map1(brk), map2(brk)), y = .5, yend = n + .5, colour = GRID, linewidth = LW_GRID), scale_colour_identity()),
        one(map1, "se", "se_lo", "se_hi", "se_rlo", "se_rhi"), one(map2, "sp", "sp_lo", "sp_hi", "sp_rlo", "sp_rhi"),
        list(annotate("segment", x = c(s1[1], s2[1]), xend = c(s1[2], s2[2]), y = n + .5, yend = n + .5, colour = INK2, linewidth = LW_AXIS),
             annotate("text", x = c(mean(s1), mean(s2)), y = 0, label = c("Sensitivity (%)", "Specificity (%)"), size = T_AX, fontface = "bold", colour = INK, family = FONT))) }
    g <- row_chart(rows, s1, lim, c(brk, fake), labels = c(brk, brk), marks = marks, band = FALSE, grid = FALSE, label_head = head,
                   cols = list(list(x = .205, col = "rule_lab", head = "Rule"), list(x = .355, col = "thr", head = "Threshold", hjust = 1), list(x = .895, col = "ppv", head = "PPV (%)", hjust = .5),
                               list(x = .965, col = "npv", head = "NPV (%)", hjust = .5))) + theme(axis.line.x = element_blank())
    if (!is.null(caption)) g <- g + labs(caption = caption) + theme(plot.caption = element_text(margin = margin(t = 4)))
    g
  }
  A <- op_chart("lvef", "ecg_v3_recal", c("youden", "sens90"), c(lvef_sets, "echonext_fresh"), "ai")
  B <- op_chart("mortality_90d", "fusion_v2", c("youden", "sens90", "spec90"), mort_sets, "fus", head = "90-day death") /
    op_chart("mortality_365d", "fusion_v2", c("youden", "sens90", "spec90"), mort_sets, "fus", head = "365-day death",
             "Thresholds set on the MIMIC-IV validation set. Point: estimate; line: 95% CI; band: central 95% of the values over the thresholds from 1,000 resampled validation sets.") +
    plot_layout(heights = c(1, 1))

  p <- panel(A, "A", "LVEF <50%, HF-ECGNet-EF: sensitivity and specificity at fixed thresholds") / panel(B, "B", "Death, Clinical + ECG model: sensitivity and specificity at fixed thresholds") + plot_layout(heights = c(2.03, 3.47))
  save_supp(p, "figure_s12_operating_points", 5.5)
}

# ---------------------------------------------------------------- figure_s3_clinical_variables: variables of the clinical models
fig_s3 <- function() {
  cand <- rd("clinical_candidates.csv") %>% filter(kept); scr <- rd("clinical_screening.csv"); lc <- rd("lvef_clinical.csv")
  meth <- c(lasso = "LASSO", elastic_net = "Elastic net", boruta = "Boruta", xgb_shap = "XGBoost", svm_rfe = "SVM")
  ends <- c(lvef = "LVEF <50%", mortality_90d = "90-day death", mortality_365d = "365-day death")
  # A: one row per candidate variable; five methods and the resulting model for each endpoint
  grp <- c("Demographics", "Comorbidity", "Laboratory")
  v <- cand %>% mutate(g = match(group, grp)) %>% arrange(g) %>% mutate(y = row_number() + (g - 1) * .7)
  x_of <- function(e, m) (e - 1) * 6.75 + m
  cells <- scr %>% pivot_longer(all_of(names(meth)), names_to = "method", values_to = "sel") %>%
    mutate(x = x_of(match(endpoint, names(ends)), match(method, names(meth)))) %>% inner_join(v %>% select(variable, y), by = "variable")
  mod <- scr %>% mutate(x = x_of(match(endpoint, names(ends)), 6.05), kind = ifelse(selected == 1, "selected", ifelse(forced == 1, "forced", "out"))) %>% inner_join(v %>% select(variable, y), by = "variable")
  heads <- tibble(e = seq_along(ends), lab = unname(ends), x = x_of(e, 3.5))
  cols <- expand_grid(e = seq_along(ends), m = seq_along(meth)) %>% mutate(x = x_of(e, m), lab = unname(meth)[m])
  gl <- v %>% group_by(group) %>% summarise(y = min(y) - .85, .groups = "drop")
  x_right <- x_of(3, 6.05) + .6; x_left <- -9.2
  A <- ggplot() +
    geom_tile(data = cells, aes(x, y, fill = factor(sel)), width = .92, height = .86) + scale_fill_manual(values = c(`0` = SLATE[["tint"]], `1` = COHORT[2]), guide = "none") +
    geom_point(data = mod %>% filter(kind == "selected"), aes(x, y), shape = 21, fill = INK, colour = "white", stroke = P_STROKE, size = P_SIZE) +
    geom_point(data = mod %>% filter(kind == "forced"), aes(x, y), shape = 21, fill = "white", colour = INK, stroke = .7, size = P_SIZE * .8) +
    geom_text(data = v, aes(x = x_left + .5, y = y, label = label), hjust = 0, size = T_AX) +
    geom_text(data = gl, aes(x = x_left, y = y, label = group), hjust = 0, size = T_AX, fontface = "bold") +
    geom_text(data = v, aes(x = x_right + 1.9, y = y, label = sprintf("%.1f", 100 * missing_mimic_lvef_train)), hjust = 1, size = T_AX, colour = MUTED) +
    annotate("text", x = x_right + 1.9, y = -3.6, label = "Missing in\nMIMIC-IV, %", hjust = 1, vjust = .5, size = T_ANN, colour = MUTED, lineheight = .95) +
    geom_text(data = cols, aes(x = x, y = -.15, label = lab), angle = 55, hjust = 0, vjust = .5, size = T_ANN) +
    geom_text(data = heads, aes(x = x - 3, y = -3.6, label = lab), hjust = 0, size = T_AX, fontface = "bold") +
    geom_text(data = tibble(x = x_of(seq_along(ends), 6.05)), aes(x = x, y = -.15), label = "Model", angle = 55, hjust = 0, vjust = .5, size = T_ANN, fontface = "bold") +
    scale_x_continuous(limits = c(x_left, x_right + 2), expand = c(0, 0)) + scale_y_reverse(limits = c(max(v$y) + .6, -4.2), expand = c(0, 0)) + coord_cartesian(clip = "off") + theme_blank()
  # key in two rows: the method cells, then the two marks of the "Model" column
  keyA <- tibble(x = c(0, .32, 0, .32), y = c(.5, .5, -.5, -.5),
                 lab = c("Selected by this method", "Not selected", "In the model: selected by \u2265 3 methods", "In the model: forced in (EFFECT-HF variable, sex, creatinine or AF/flutter)"))
  KA <- ggplot(keyA) + annotate("tile", x = .012, y = .5, width = .018, height = .6, fill = COHORT[2]) + annotate("tile", x = .332, y = .5, width = .018, height = .6, fill = SLATE[["tint"]]) +
    annotate("point", x = .012, y = -.5, shape = 21, fill = INK, colour = "white", stroke = P_STROKE, size = P_SIZE) + annotate("point", x = .332, y = -.5, shape = 21, fill = "white", colour = INK, stroke = .7, size = P_SIZE * .8) +
    geom_text(aes(x = x + .028, y = y, label = lab), hjust = 0, size = T_ANN) + scale_x_continuous(limits = c(0, 1), expand = c(0, 0)) + scale_y_continuous(limits = c(-1, 1), expand = c(0, 0)) + theme_blank()
  A <- A / KA + plot_layout(heights = unit(c(1, .3), c("null", "in")))
  # B: discrimination of LVEF <50% by the clinical model and its alternatives
  ml <- c(age_sex = "Age–sex model", clinical6 = "Age, sex, haemoglobin, creatinine, sodium and AF/flutter", clinical = "Clinical model", ecg = "HF-ECGNet-EF", clin_ecg = "Clinical + ECG model")
  mc <- c(age_sex = PAL[["agesex"]], clinical6 = MID[["clin"]], clinical = PAL[["clin"]], ecg = PAL[["ai"]], clin_ecg = PAL[["fus"]])
  rb <- bind_rows(lapply("test", function(s_) { a <- lc %>% filter(set == s_, kind == "auroc")
    bind_rows(tibble(type = "head", label = sprintf("%s  (LVEF <50%%: %s of %s)", set_labs[[s_]], comma(a$events[1]), comma(a$n[1]))),
              a %>% mutate(k = match(model, names(ml))) %>% arrange(k) %>% transmute(type = "row", label = unname(ml[model]), est = auroc, lo = auroc_ci_low, hi = auroc_ci_high, col = unname(mc[model]), txt = ci_txt(auroc, auroc_ci_low, auroc_ci_high))) }))
  B <- forest_banded(rb, c(.47, .80), c(.5, .95), seq(.5, .9, .1), .5, "AUROC for LVEF <50% (95% CI)", "AUROC (95% CI)", labels = sprintf("%.1f", seq(.5, .9, .1)), label_head = "Cohort, model")
  hA <- max(v$y) + 5; hB <- nrow(rb) + 2.6
  p <- panel(A, NULL, "Candidate variables selected by five screening methods")     # panel B above (LVEF clinical models) is not drawn; the clinical model is also shown in Figure 2B
  save_supp(p, "figure_s3_clinical_variables", .158 * hA + .49)
}

# ---------------------------------------------------------------- figure_s6_known_findings: HF-ECGNet-EF output and known ECG findings (MIMIC-Inpatient test)
fig_s6 <- function() {
  a <- parts_known_findings(); b <- parts_findings_beats()     # a$B (characteristics by ECG result) is not drawn
  dep <- a$C + facet_wrap(~facet, nrow = 2, scales = "free_x") + theme(panel.spacing = unit(10, "pt"))
  p <- panel(b$C, "A", "Discrimination by every machine-read ECG finding (MIMIC-Inpatient test)") /     # panels in the order of first citation in the main text
    ((panel(a$A, "B", "Surrogate of the HF-ECGNet-EF output") | panel(dep, "C", "Dependence on the four most important measurements")) + plot_layout(widths = c(3.05, 4.15))) +
    plot_layout(heights = c(3.45, 3.95))
  save_supp(p, "figure_s6_known_findings", 7.75)
}

# ---------------------------------------------------------------- figure_s9_attribution_before_change: the waveform before a change in LVEF category
fig_s9 <- function() {
  c <- parts_before_change()     # panels A (baseline beats) and C (each measurement) of parts_before_change()
  p <- panel(c$A, "A", "Baseline ECG of patients with baseline LVEF ≥50% (MIMIC-Inpatient + Return-visit)") /
    panel(c$C, "B", "Each measurement: link to current LVEF and to the later change (MIMIC-Inpatient + Return-visit)", c$keyC) + plot_layout(heights = c(2.2, 3.0))
  save_supp(p, "figure_s9_attribution_before_change", 5.4)
}

# ---------------------------------------------------------------- command line
figs <- c(s3 = "figure_s3_clinical_variables", s6 = "figure_s6_known_findings", s7 = "figure_s7_mortality", s9 = "figure_s9_attribution_before_change",
          s10 = "figure_s10_waveform_features", s12 = "figure_s12_operating_points")     # the others are in 53_draw_paper_supplement_1.R
args <- unlist(strsplit(commandArgs(TRUE), ",", fixed = TRUE)); args <- tolower(trimws(args[nzchar(args)]))
if (!length(args) || "all" %in% args) wanted <- names(figs) else {
  key <- sub("^fig(ure)?_?", "", args); key <- sub("^(s[0-9]+).*$", "\\1", key)
  bad <- args[!key %in% names(figs)]; if (length(bad)) stop("unknown figure name: ", paste(bad, collapse = ", "), "; use ", paste(names(figs), collapse = ", "), " or all")
  wanted <- names(figs)[names(figs) %in% key]
}
for (k in wanted) { f <- paste0("fig_", k); if (exists(f, mode = "function")) get(f)() else message(f, "() is not defined") }
