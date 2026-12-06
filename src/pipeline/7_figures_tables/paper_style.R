# paper_style.R — the single source of style for the main and supplementary figures of the manuscript.
# source() it after loading ggplot2, patchwork, dplyr, tidyr, scales and grid. Nothing here reads data or draws a figure.
#
# Contents
#   1  type and line constants      FONT, S_*, T_*, LW_*, pt_lw()
#   2  palette                      PAL, TINT, RAMP, COHORT, neutrals (INK ... BAND)
#   3  theme                        theme_paper(), theme_blank(), strip_pill(), strip_md() + facet_md(), element_pill()
#   4  text helpers                 minus(), lab_minus, ci_txt(), dci_txt(), p_txt(), md_bold()
#   5  panel assembly               panel(p, letter, heading, key)
#   6  marks                        ring_point(), hbar(), vbar(), ref_h(), ref_v(), as_step(), spread_labels(), end_labels(), callout()
#   7  row charts                   row_chart() and its two standard forms forest_banded() and dumbbell()
#   8  time-to-event                cuminc_panel() (curves, CI bands, direct labels, number-at-risk table, callout)
#   9  calibration                  calibration_panel() (curve, CI band, histogram of predictions)
#  10  keys                         ramp_key() (stepped colour bar for ordered groups), key_row() (colour key for the heading line)
#  11  schematic primitives         rrect(), sch_card(), sch_arrow(), sch_elbow()
#  12  output                       save_fig()

# ------------------------------------------------------------------ 1  type and line constants
FONT <- "Liberation Sans"          # metric-compatible with Arial (Arial is not installed)
S_BASE <- 8; S_AXIS <- 7; S_ANN <- 6.5; S_STRIP <- 7.5; S_HEAD <- 8; S_TAG <- 11     # font sizes, pt. Nothing below 6.5 pt.
T_BASE <- S_BASE / .pt; T_AX <- S_AXIS / .pt; T_ANN <- S_ANN / .pt                   # the same sizes for geom_text(size = )
pt_lw <- function(pt) pt / (.pt * 72.27 / 96)      # line width in points -> ggplot linewidth
LW_AXIS <- pt_lw(.4)    # axis lines and ticks
LW_GRID <- pt_lw(.3)    # light reference grid
LW_REF <- pt_lw(.4)     # reference lines (null value, ideal calibration, chance)
LW_LINE <- pt_lw(1.0)   # data lines (curves)
LW_THIN <- pt_lw(.7)    # secondary data lines
LW_CI <- pt_lw(.75)     # confidence-interval whiskers
P_SIZE <- 1.9           # ringed data point (shape 21, white stroke)
P_STROKE <- .45

# ------------------------------------------------------------------ 2  palette
# Colour = model or group identity, identical in every figure. Every hue has a light tint (backgrounds, CI bands, cards).
PAL <- c(ai = "#C1272D",       # HF-ECGNet-EF, HF-ECGNet-Mort; ECG positive
         clin = "#2166AC",     # Clinical model; ECG negative
         fus = "#762A83",      # Clinical + ECG model
         conv = "#E08214",     # Conventional ECG model
         agesex = "#A3A3A3",   # Age–sex model (neutral baseline: deliberately grey, always labelled, never in one panel with `bench`)
         bench = "#1B9E77")    # NT-proBNP
TINT <- c(ai = "#FBEBE9", clin = "#E8F0F8", fus = "#F2EAF5", conv = "#FDF1E1", agesex = "#F3F3F3", bench = "#E4F4EE")
MID <- c(ai = "#E9A39D", clin = "#9DBFE0", fus = "#C4A1CE", conv = "#F3C88F", agesex = "#D4D4D4", bench = "#9AD5C0")   # half-strength step
SHAPE <- c(ai = 21, clin = 24, fus = 23, conv = 22, agesex = 21, bench = 21)    # filled shapes; used when two models share a row
# Ordered groups: one hue, light -> dark (validated: monotone lightness, light end >= 2:1 on white)
RAMP <- list(red5 = c("#EB958B", "#D9574F", "#C1272D", "#8E1A20", "#5C0F14"), red3 = c("#EB958B", "#C1272D", "#6E1016"),
             blue5 = c("#83AFD8", "#5A93C8", "#2166AC", "#17487D", "#0D2B4E"), blue3 = c("#83AFD8", "#2166AC", "#0D2B4E"),
             purple3 = c("#C39BCF", "#9A5BAB", "#5E2169"))
# Cohorts are told apart by facet or position; when they must share a panel: neutral slate ramp (dark -> light) + shape
COHORT <- c("#1F2D3A", "#5B7085", "#9AA7B5", "#9AA7B5"); COHORT_SHAPE <- c(21, 22, 24, 23)
SLATE <- c(dark = "#34424F", mid = "#7C8C9C", light = "#C3CCD5", tint = "#EEF1F4")    # schematic headers, set roles
# Neutrals
INK <- "#1A1A1A"        # text
INK2 <- "#333333"       # axes
MUTED <- "#6B6B6B"      # secondary text (n, units, notes)
REF <- "#ABABAB"        # reference lines
GRID <- "#E6E6E3"       # light grid
BAND <- "#F5F5F2"       # alternating row band
HEADBAND <- "#E9ECEF"   # group-heading band, facet pill
CARD <- "#F8F8F6"       # callout / card background
HEAT_LOW <- "#FEF7F5"; HEAT_HIGH <- "#EDA49C"      # sequential fill for annotated tiles (text stays dark on every step)

# ------------------------------------------------------------------ 3  theme
# element_pill(): a rounded strip background for facet headers (use through strip_pill()).
element_pill <- S7::new_class("element_pill", parent = ggplot2::element_rect, properties = list(r = S7::class_any),
  constructor = function(fill = HEADBAND, r = grid::unit(2.5, "pt")) S7::new_object(ggplot2::element_rect(fill = fill, colour = NA), r = r))
S7::method(element_grob, element_pill) <- function(element, x = 0.5, y = 0.5, width = 1, height = 1, ...)
  grid::roundrectGrob(x, y, width, height, r = element@r, gp = grid::gpar(fill = element@fill, col = NA))

# theme_paper(grid): grid = "none" (default), "y", "x" or "xy" switches on the light reference grid — only where values are read off.
# Facet headers are left-aligned bold labels; add strip_pill() to turn them into tinted pills.
theme_paper <- function(grid = "none") {
  g <- element_line(colour = GRID, linewidth = LW_GRID)
  theme_classic(base_size = S_BASE, base_family = FONT) + theme(
    text = element_text(colour = INK, family = FONT), line = element_line(colour = INK2, linewidth = LW_AXIS),
    axis.line = element_line(colour = INK2, linewidth = LW_AXIS, lineend = "butt"),
    axis.ticks = element_line(colour = INK2, linewidth = LW_AXIS), axis.ticks.length = unit(2, "pt"),
    axis.text = element_text(size = S_AXIS, colour = INK), axis.title = element_text(size = S_AXIS + .5, colour = INK),
    axis.title.x = element_text(margin = margin(t = 3)), axis.title.y = element_text(margin = margin(r = 3)),
    panel.grid.major.x = if (grid %in% c("x", "xy")) g else element_blank(), panel.grid.major.y = if (grid %in% c("y", "xy")) g else element_blank(),
    panel.grid.minor = element_blank(),
    strip.background = element_blank(), strip.text = element_text(size = S_STRIP, face = "bold", colour = INK, hjust = 0, margin = margin(2, 3, 3, 0)),
    strip.clip = "off", panel.spacing = unit(9, "pt"),
    legend.title = element_text(size = S_AXIS, colour = INK), legend.text = element_text(size = S_AXIS, colour = INK), legend.position = "bottom",
    legend.key.size = unit(9, "pt"), legend.key.spacing.x = unit(6, "pt"), legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(3, "pt"),
    legend.background = element_blank(), legend.key = element_blank(),
    plot.title = element_text(size = S_HEAD, face = "bold", colour = INK, hjust = 0, margin = margin(t = 2.4, l = 14, b = 5)),
    plot.title.position = "plot", plot.subtitle = element_text(size = S_AXIS, colour = MUTED, margin = margin(l = 14, b = 3)),
    plot.caption = element_text(size = S_ANN, colour = MUTED, hjust = 0), plot.caption.position = "plot",
    plot.tag = element_text(size = S_TAG, face = "bold", colour = INK, hjust = 0, vjust = 1), plot.tag.position = c(0, 1), plot.tag.location = "plot",
    plot.margin = margin(1, 3, 1, 1), plot.background = element_blank(), panel.background = element_blank())
}
# theme_blank(): no axes at all (text columns, schematics)
theme_blank <- function() theme_void(base_size = S_BASE, base_family = FONT) + theme(plot.margin = margin(0, 0, 0, 0), text = element_text(colour = INK, family = FONT))
# strip_pill(fill): facet headers as rounded tinted pills (cohort names). Text stays left-aligned and bold.
strip_pill <- function(fill = HEADBAND) theme(strip.background = element_pill(fill = fill), strip.text = element_text(margin = margin(2.5, 4, 2.5, 4)))
# strip_md(): facet labels written in markdown — use facet_md(name, note) to get a bold name with a muted second line (n, events).
strip_md <- function(pill = TRUE) theme(strip.background = if (pill) element_pill() else element_blank(),
  strip.text = ggtext::element_markdown(size = S_STRIP, colour = INK, hjust = 0, lineheight = 1.15, margin = if (pill) margin(3, 4, 2.5, 4) else margin(2, 3, 3, 0)))
facet_md <- function(name, note = NULL) paste0("**", name, "**", if (!is.null(note)) paste0("<br><span style='color:", MUTED, ";font-size:", S_ANN, "pt'>", gsub("<", "&lt;", note, fixed = TRUE), "</span>"))

# ------------------------------------------------------------------ 4  text helpers
minus <- function(x) gsub("-", "−", x, fixed = TRUE)                       # true minus sign
lab_minus <- label_number(style_negative = "minus", big.mark = "")
# Numbers and intervals (AHA style): a negative value that rounds to zero gets more decimals until it is non-zero (−0.0004, never −0.000);
# an interval with a negative end is written "l to h" (−0.040 to 0.013), otherwise "l–h" (0.870–0.904).
num_txt <- function(x, d = 3, plus = FALSE) vapply(x, function(v) { if (is.na(v)) return("NA"); k <- d
    while (v < 0 && round(v, k) == 0 && k < 6) k <- k + 1
    minus(sprintf(paste0(if (plus) "%+." else "%.", k, "f"), v)) }, "")
rng_txt <- function(l, h, d = 3, plus = FALSE) ifelse(!is.na(l) & !is.na(h) & (l < 0 | h < 0) & (round(l, 9) < 0 | round(h, 9) < 0),
                                                     paste(num_txt(l, d, plus), "to", num_txt(h, d, plus)), paste0(num_txt(l, d, plus), "–", num_txt(h, d, plus)))
ci_txt <- function(e, l, h, d = 3) paste0(num_txt(e, d), " (", rng_txt(l, h, d), ")")            # 0.887 (0.870–0.904)
dci_txt <- function(e, l, h, sep = " ") paste0(num_txt(e, 3, plus = TRUE), sep, "(", rng_txt(l, h, 3), ")")   # +0.162 (0.137–0.187); +0.023 (−0.0004 to 0.047)
p_txt <- function(p, prefix = "P") ifelse(p < .001, paste(prefix, "< 0.001"), sprintf("%s = %.3f", prefix, p))
md_bold <- function(a, b = "") paste0("**", a, "**", b)                           # first part bold, for callout()

# ------------------------------------------------------------------ 5  panel assembly
# panel(p, letter, heading): wraps a plot (or a patchwork) as one panel with an 11-pt bold capital letter at upper left and a short
# bold 8-pt heading beside it. Assemble figures from panels with patchwork (| and /) and plot_layout(widths/heights).
# key = a key_row() to sit at the right end of the heading line (use it when series cannot be labelled directly; it replaces a legend).
panel <- function(p, letter, heading, key = NULL, key_below = FALSE) {
  if (!is.null(key) && key_below) {     # key on its own line under the heading, right-aligned (for headings too long to share the line)
    p <- (plot_spacer() + key + plot_layout(widths = unit(c(1, attr(key, "width_in")), c("null", "in")))) / p + plot_layout(heights = unit(c(.16, 1), c("in", "null")))
    key <- NULL
  }
  w <- wrap_elements(plot = p) + labs(tag = letter, title = heading) + theme(plot.margin = margin(3, 3, 3, 3))
  if (is.null(key)) return(w)
  kw <- attr(key, "width_in")
  wrap_elements(full = w + inset_element(key, left = unit(1, "npc") - unit(kw + .04, "in"), right = unit(1, "npc") - unit(.04, "in"), top = unit(1, "npc") - unit(3, "pt"),
                                         bottom = unit(1, "npc") - unit(15, "pt"), align_to = "full", clip = FALSE, on_top = TRUE))
}

# ------------------------------------------------------------------ 6  marks
# ring_point(): the standard data point — filled, with a white ring so it stays legible where it crosses lines or other points.
# Map `fill` (not colour) to the group, or pass fill = "<hex>".
ring_point <- function(mapping = NULL, data = NULL, ..., size = P_SIZE, shape = 21) geom_point(mapping, data, ..., shape = shape, colour = "white", stroke = P_STROKE, size = size)
# hbar()/vbar(): confidence-interval whiskers without end caps
hbar <- function(...) geom_errorbar(..., orientation = "y", width = 0, linewidth = LW_CI)
vbar <- function(...) geom_errorbar(..., width = 0, linewidth = LW_CI)
# ref_h()/ref_v(): solid thin grey reference line (null value, chance, zero net benefit). Never dashed.
ref_h <- function(y) geom_hline(yintercept = y, colour = REF, linewidth = LW_REF)
ref_v <- function(x) geom_vline(xintercept = x, colour = REF, linewidth = LW_REF)
# as_step(d, x): duplicates rows so that a ribbon follows a step function (survival-type curves on a time grid)
as_step <- function(d, x) {
  d <- d[order(d[[x]]), ]; n <- nrow(d); if (n < 2) return(d)
  i <- rep(seq_len(n), each = 2)[-1]; j <- rep(seq_len(n), each = 2)[-2 * n]
  o <- d[j, ]; o[[x]] <- d[[x]][i]; o
}
# spread_labels(y, gap, lo, hi): moves label positions apart so that neighbours are at least `gap` apart, keeping their order.
# `gap` is one value, or one value per pair of neighbours in increasing order of y (labels of different height).
spread_labels <- function(y, gap, lo = -Inf, hi = Inf) {
  n <- length(y); if (n < 2) return(pmin(pmax(y, lo), hi))
  o <- order(y); v <- y[o]; gap <- rep_len(gap, n - 1)
  for (it in 1:200) {
    moved <- FALSE
    for (i in seq_len(n - 1)) { d <- v[i + 1] - v[i]; if (d < gap[i] - 1e-9) { s <- (gap[i] - d) / 2; v[i] <- v[i] - s; v[i + 1] <- v[i + 1] + s; moved <- TRUE } }
    if (v[1] < lo) v <- v + (lo - v[1]); if (v[n] > hi) v <- v - (v[n] - hi)
    if (!moved) break
  }
  out <- y; out[o] <- v; out
}
# end_labels(d, x, y, label, by, gap): one row per series at its last point, with label positions `ly` spread within each facet (`by`).
# Use with geom_text(aes(x = <x> + offset, y = ly, label = <label>), hjust = 0) to label lines directly instead of a legend.
end_labels <- function(d, x, y, by = NULL, gap = .08, lo = -Inf, hi = Inf) {
  d %>% group_by(across(all_of(by))) %>% mutate(ly = spread_labels(.data[[y]], .env$gap, .env$lo, .env$hi)) %>% ungroup()
}
# callout(): the one style for key numbers inside a panel (HR, slope, rho, P): a soft rounded card, 6.5-pt text, markdown allowed
# (**bold** for the estimate, <br> for a new line). data needs the label column and any facet columns.
callout <- function(data, mapping, hjust = 0, vjust = 1, fill = CARD, size = T_ANN, ...) ggtext::geom_richtext(
  data = data, mapping = mapping, inherit.aes = FALSE, hjust = hjust, vjust = vjust, size = size, family = FONT, colour = INK, fill = fill, label.colour = NA,
  label.r = unit(2, "pt"), label.padding = unit(c(2.5, 3.5, 2.5, 3.5), "pt"), lineheight = 1.15, ...)

# ------------------------------------------------------------------ 7  row charts
# row_chart(): one ggplot for "label column | plot section | numeric columns" charts, so that alternating row bands run across the
# whole width. The x axis is a 0-1 canvas; the plot section occupies `sect` and values are mapped into it.
#   rows   one row per line, top to bottom, with `type` ("head" = group heading on a tinted band, "sub" = bold sub-heading, "row"),
#          `label`, optional `head_fill` (band colour of a heading), and the columns used by `marks` and `cols`
#   sect   c(left, right) of the plot section on the canvas;  limits/breaks/labels/trans describe its axis ("identity" or "log10")
#   cols   list of text columns: list(x = canvas position, col = column in rows, head = header text, hjust = 0)
#   marks  function(map, r): returns layers for the data rows r (r has y); map() converts values to canvas positions
#   key    optional data frame (label, fill, shape) drawn as a colour key in the header line above the plot section
row_chart <- function(rows, sect, limits, breaks, labels = NULL, trans = "identity", xlab = NULL, cols = list(), marks, key = NULL,
                      label_head = NULL, indent = .014, band = TRUE, grid = TRUE, size = T_AX, key_x = NULL) {
  tr <- if (trans == "log10") log10 else identity
  map <- function(v) sect[1] + (tr(v) - tr(limits[1])) / (tr(limits[2]) - tr(limits[1])) * (sect[2] - sect[1])
  if (!"head_fill" %in% names(rows)) rows$head_fill <- NA_character_
  has_sub <- any(rows$type == "sub")
  rows <- rows %>% mutate(y = row_number(), lx = .008 + indent * c(head = 0, sub = 1, row = if (has_sub) 2 else 1)[type],
                          run = cumsum(type != "row"), alt = ave(y, run, type, FUN = seq_along) %% 2 == 1)
  n <- nrow(rows); top <- if (length(cols) || !is.null(key) || !is.null(label_head)) 0 else 1
  r <- rows %>% filter(type == "row")
  bands <- bind_rows(rows %>% filter(type == "head") %>% transmute(y, fill = coalesce(head_fill, HEADBAND)),
                     if (band) r %>% filter(alt) %>% transmute(y, fill = BAND))
  p <- ggplot() + geom_rect(data = bands, aes(xmin = 0, xmax = 1, ymin = y - .5, ymax = y + .5, fill = fill)) + scale_fill_identity()
  if (grid) p <- p + annotate("segment", x = map(breaks), xend = map(breaks), y = min(r$y) - .5, yend = n + .5, colour = GRID, linewidth = LW_GRID)
  p <- p + marks(map, r) +
    geom_text(data = rows, aes(x = lx, y = y, label = label, fontface = c(head = "bold", sub = "bold", row = "plain")[type]), hjust = 0, size = size, colour = INK, family = FONT)
  for (cc in cols) {
    hj <- if (is.null(cc$hjust)) 0 else cc$hjust
    p <- p + annotate("text", x = cc$x, y = r$y, label = r[[cc$col]], hjust = hj, size = size, colour = if (is.null(cc$colour)) INK else cc$colour, family = FONT)
    if (!is.null(cc$head)) p <- p + annotate("text", x = cc$x, y = 0, label = cc$head, hjust = hj, size = size, fontface = "bold", colour = INK, family = FONT)
  }
  if (!is.null(label_head)) p <- p + annotate("text", x = .008, y = 0, label = label_head, hjust = 0, size = size, fontface = "bold", colour = INK, family = FONT)
  if (!is.null(key)) {
    kx <- if (is.null(key_x)) seq(sect[1], sect[2], length.out = nrow(key) + 1)[seq_len(nrow(key))] else key_x
    key$x <- kx; if (!"shape" %in% names(key)) key$shape <- 21
    p <- p + geom_point(data = key, aes(x = x + .012, y = 0, fill = fill, shape = shape), colour = "white", stroke = P_STROKE, size = P_SIZE) + scale_shape_identity() +
      geom_text(data = key, aes(x = x + .03, y = 0, label = label), hjust = 0, size = T_ANN, colour = INK, family = FONT)
  }
  p + scale_x_continuous(limits = c(0, 1), breaks = map(breaks), labels = if (is.null(labels)) breaks else labels, expand = c(0, 0), guide = guide_axis(cap = "both")) +
    scale_y_reverse(limits = c(n + .5, top - .5), expand = c(0, 0)) + labs(x = xlab, y = NULL) + coord_cartesian(clip = "off") +
    theme_paper() + theme(axis.line.y = element_blank(), axis.text.y = element_blank(), axis.ticks.y = element_blank(),
                          axis.title.x = element_text(hjust = mean(sect)), plot.margin = margin(0, 0, 0, 0))
}
# forest_banded(): estimates with 95% CI on a common axis (hazard ratios, differences), row-banded, with a numeric column.
#   rows needs est, lo, hi, col (point colour), txt (numeric column). ref = null value.
forest_banded <- function(rows, sect, limits, breaks, ref, xlab, col_head, labels = NULL, trans = "identity", txt_x = sect[2] + .03, ...) {
  marks <- function(map, r) { r <- r %>% filter(!is.na(est)); list(
    annotate("segment", x = map(ref), xend = map(ref), y = min(r$y) - .5, yend = max(r$y) + .5, colour = REF, linewidth = LW_REF),
    geom_segment(data = r, aes(x = map(pmax(lo, limits[1])), xend = map(pmin(hi, limits[2])), y = y, yend = y, colour = col), linewidth = LW_CI), scale_colour_identity(),
    ring_point(aes(x = map(est), y = y, fill = col), r)) }
  row_chart(rows, sect, limits, breaks, labels, trans, xlab, cols = list(list(x = txt_x, col = "txt", head = col_head)), marks = marks, ...)
}
# dumbbell(): paired comparison in each row — value of the reference model (`from`) and of the model of interest (`to`) joined by a
# bar; the difference and its CI go in the numeric column (`txt`). rows needs from, to, col_from, col_to and optionally
# from_lo/from_hi/to_lo/to_hi (thin CI whiskers) and shape_from/shape_to.
dumbbell <- function(rows, sect, limits, breaks, xlab, col_head = NULL, labels = NULL, txt_x = sect[2] + .03, whiskers = FALSE, link = "#C9C9C6", ...) {
  marks <- function(map, r) { r <- r %>% filter(!is.na(to))
    if (!"shape_from" %in% names(r)) r$shape_from <- 21; if (!"shape_to" %in% names(r)) r$shape_to <- 21
    off <- if (whiskers) .17 else 0
    c(if (!whiskers) list(geom_segment(data = r %>% filter(!is.na(from)), aes(x = map(from), xend = map(to), y = y, yend = y), colour = link, linewidth = pt_lw(2.2), lineend = "round")),
      if (whiskers) list(geom_segment(data = r %>% filter(!is.na(from)), aes(x = map(from_lo), xend = map(from_hi), y = y + off, yend = y + off, colour = col_from), linewidth = LW_CI),
                         geom_segment(data = r, aes(x = map(to_lo), xend = map(to_hi), y = y - off, yend = y - off, colour = col_to), linewidth = LW_CI)),
      list(scale_colour_identity(),
           geom_point(data = r %>% filter(!is.na(from)), aes(x = map(from), y = y + off, fill = col_from, shape = shape_from), colour = "white", stroke = P_STROKE, size = P_SIZE),
           geom_point(data = r, aes(x = map(to), y = y - off, fill = col_to, shape = shape_to), colour = "white", stroke = P_STROKE, size = P_SIZE), scale_shape_identity())) }
  cols <- if (is.null(col_head)) list() else list(list(x = txt_x, col = "txt", head = col_head))
  row_chart(rows, sect, limits, breaks, labels, "identity", xlab, cols = cols, marks = marks, ...)
}

# ------------------------------------------------------------------ 8  time-to-event curves
# cuminc_panel(): cumulative incidence or survival curves with a shaded 95% CI, direct labels at the line ends, an optional callout
# (HR, P) and a number-at-risk table under the axis. Returns a patchwork (curves over table) to pass to panel().
#   d        columns facet (factor), group (factor), x, est, lo, hi (NA = no band), at_risk
#   cols     named colours, one per group (names = levels of group)
#   labels   named vector group -> text of the direct label (default: the group name); `end_value = TRUE` appends the last estimate
#   risk_times  time points of the number-at-risk table; counts < 10 are printed as "<10". risk_names = short group names for the
#               table rows (they set the width of the left margin, so keep them short); risk = FALSE drops the table
#   callout_d   data frame with facet and label (markdown), drawn at `callout_xy` (fractions of the plot area)
cuminc_panel <- function(d, cols, x_breaks, xlab, ylab, y_lim = c(0, 1), y_breaks = waiver(), risk_times = x_breaks, labels = NULL, end_value = FALSE,
                         callout_d = NULL, callout_xy = c(.03, .98), label_pad = .24, label_gap = .09, min_risk = 10, risk_names = labels, x_labels = waiver(),
                         pill = TRUE, tab_title = "No. at risk", risk = TRUE) {
  grp <- levels(d$group); if (is.null(labels)) labels <- setNames(grp, grp); if (is.null(risk_names)) risk_names <- labels
  xmax <- max(x_breaks)
  xr <- c(0, xmax * (1 + label_pad)); yr <- diff(y_lim)
  x_scale <- scale_x_continuous(breaks = x_breaks, labels = x_labels, limits = xr, expand = c(0, 0), guide = guide_axis(cap = "upper"))
  dd <- d %>% filter(is.na(at_risk) | at_risk >= min_risk)
  st <- dd %>% filter(!is.na(lo)) %>% group_by(facet, group) %>% group_modify(~as_step(.x, "x")) %>% ungroup()
  ends <- dd %>% group_by(facet, group) %>% slice_max(x, n = 1, with_ties = FALSE) %>% ungroup() %>%
    mutate(lab = paste0(labels[as.character(group)], if (end_value) paste0("\n", percent(est, .1)) else ""), nl = lengths(strsplit(lab, "\n", fixed = TRUE)))
  ends <- end_labels(ends, "x", "est", by = "facet", gap = label_gap * yr * max(ends$nl), lo = y_lim[1] + .04 * yr, hi = y_lim[2] - .04 * yr)
  p <- ggplot(dd, aes(x, est, colour = group, fill = group)) +
    geom_ribbon(data = st, aes(ymin = pmax(lo, y_lim[1]), ymax = pmin(hi, y_lim[2])), alpha = .16, colour = NA) + geom_step(linewidth = LW_LINE) +
    geom_text(data = ends, aes(x = x + .025 * xr[2], y = ly, label = lab), hjust = 0, colour = INK, size = T_ANN, lineheight = .95, family = FONT) +
    facet_wrap(~facet, nrow = 1) + scale_colour_manual(values = cols, guide = "none") + scale_fill_manual(values = cols, guide = "none") +
    scale_y_continuous(labels = percent, limits = y_lim, breaks = y_breaks, expand = c(0, 0)) + x_scale +
    coord_cartesian(clip = "off") + labs(x = NULL, y = ylab) + theme_paper("y") + theme(plot.margin = margin(1, 3, 0, 1))
  if (pill) p <- p + strip_pill()
  if (!is.null(callout_d)) {     # a column xf in callout_d moves the callout of that facet sideways (fraction of the plot width)
    if (!"xf" %in% names(callout_d)) callout_d$xf <- callout_xy[1]
    p <- p + callout(callout_d, aes(x = xf * xr[2], y = y_lim[1] + callout_xy[2] * yr, label = label)) }
  if (!risk) return(p + labs(x = xlab) + theme(axis.title.x = element_text(hjust = .5 / (1 + label_pad))))
  # number-at-risk table (last value carried forward on the grid; beyond the last drawn point the count is below min_risk)
  key <- setNames(sprintf("<span style='color:%s'>■</span> %s", cols[grp], gsub("\n", " ", risk_names[grp])), grp)
  grid <- expand_grid(distinct(d, facet, group), x = risk_times)
  tab <- grid %>% rowwise() %>%
    mutate(n = { g <- dd[dd$facet == facet & dd$group == group, ]; g <- g[g$x <= x + 1e-9, ]; if (!nrow(g) || max(dd$x[dd$facet == facet & dd$group == group]) < x - 1e-6) NA_real_ else g$at_risk[which.max(g$x)] }) %>%
    ungroup() %>% mutate(lab = ifelse(is.na(n) | n < min_risk, "<10", comma(n)), gk = factor(key[as.character(group)], levels = rev(key)))
  has_any <- distinct(dd, facet, group)
  tab <- tab %>% semi_join(has_any, by = c("facet", "group"))
  t <- ggplot(tab, aes(x, gk, label = lab)) + geom_text(size = T_ANN, colour = INK, family = FONT, aes(alpha = lab == "<10")) + scale_alpha_manual(values = c(`FALSE` = 1, `TRUE` = .55), guide = "none") +
    facet_wrap(~facet, nrow = 1) + scale_x_continuous(limits = xr, expand = c(0, 0)) +
    scale_y_discrete(drop = FALSE, expand = expansion(add = .6)) + coord_cartesian(clip = "off") + labs(x = xlab, y = NULL, subtitle = tab_title) +
    theme_paper() + theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x = element_blank(), axis.text.y = ggtext::element_markdown(size = S_ANN, colour = INK, hjust = 0, margin = margin(r = 9)),
                          strip.text = element_blank(), strip.background = element_blank(), plot.subtitle = element_text(size = S_ANN, colour = MUTED, face = "bold", margin = margin(t = 1, b = 0, l = 0)),
                          plot.margin = margin(0, 3, 1, 1), axis.title.x = element_text(hjust = .5 / (1 + label_pad) , margin = margin(t = 2)))
  p / t + plot_layout(heights = unit(c(1, .12 * length(grp) + .1), c("null", "in")))
}

# ------------------------------------------------------------------ 9  calibration
# calibration_panel(): observed proportion against predicted probability by decile, with a 95% CI band, the ideal line, a callout
# (slope) and, under the zero line, a histogram of the predicted probabilities (heights relative to the largest bin of each facet).
#   dec   facet, predicted, observed, low, high        hist  facet, mid, frac (0-1), width        note  facet, label
#   lim   upper end of both axes (default 1); below 1 the ticks run 0, 0.2, ... lim and the histogram strip keeps its share of the panel
#   note_size  text size of the callout;  note_room  extra height above lim for the callout (the y axis still ends at lim)
calibration_panel <- function(dec, hist = NULL, note = NULL, col = PAL[["ai"]], tint = MID[["ai"]], xlab = "Predicted probability", ylab = "Observed proportion", pill = TRUE, lim = 1, note_size = T_ANN, note_room = 0) {
  base <- -.34 * lim; top <- -.08 * lim
  p <- ggplot(dec, aes(predicted, observed)) + annotate("segment", x = 0, xend = lim, y = 0, yend = lim, colour = REF, linewidth = LW_REF) +
    geom_ribbon(aes(ymin = low, ymax = high), fill = col, alpha = .16) + geom_line(colour = col, linewidth = LW_LINE) + ring_point(fill = col, size = P_SIZE * .8)
  if (!is.null(hist)) p <- p + geom_rect(data = hist, aes(xmin = mid - width / 2 + .006, xmax = mid + width / 2 - .006, ymin = base, ymax = base + (top - base) * frac), inherit.aes = FALSE, fill = tint) +
    annotate("segment", x = 0, xend = lim, y = base, yend = base, colour = REF, linewidth = LW_GRID)
  if (!is.null(note)) p <- p + callout(note, aes(x = .03 * lim, y = (.99 + note_room) * lim, label = label), size = note_size)     # note_room: blank space above 1 that holds the callout clear of the data
  br <- if (lim < 1) round(seq(0, lim + 1e-9, .2), 10) else c(0, .5, 1); bl <- if (lim < 1) c("0", sprintf("%.1f", br[-1])) else c("0", "0.5", "1")
  p <- p + facet_wrap(~facet, nrow = 1) + coord_fixed(xlim = c(0, lim), ylim = c(if (is.null(hist)) 0 else base, (1.02 + note_room) * lim), expand = FALSE, clip = "off") +
    scale_x_continuous(breaks = br, labels = bl) + scale_y_continuous(breaks = br, labels = bl, guide = guide_axis(cap = "both")) +
    labs(x = xlab, y = ylab) + theme_paper() + theme(panel.spacing = unit(10, "pt"), axis.title.y = element_text(hjust = if (is.null(hist)) .5 else .5 + .17))
  if (pill) p <- p + strip_pill()
  p
}

# ------------------------------------------------------------------ 10  keys
# ramp_key(): stepped colour bar for an ordered group (percentiles, thirds, LVEF bands): one swatch per level with one or two lines
# of text under it and a title at the left. Returns a small ggplot; stack it under the panel with patchwork
# (plot / key + plot_layout(heights = unit(c(1, .3), c("null", "in")))).
ramp_key <- function(cols, labels, sub = NULL, title = NULL, sub_title = NULL, width = .42, centre = .5) {
  n <- length(cols); x0 <- centre - width / 2; w <- width / n
  k <- tibble(i = seq_len(n), xmin = x0 + (i - 1) * w, xmax = xmin + w, col = unname(cols), lab = labels, sub = if (is.null(sub)) NA else sub)
  p <- ggplot(k) + geom_rect(aes(xmin = xmin + .001, xmax = xmax - .001, ymin = .78, ymax = 1, fill = col)) + scale_fill_identity() +
    geom_text(aes((xmin + xmax) / 2, .60, label = lab), size = T_ANN, vjust = 1, colour = INK, family = FONT)
  if (!is.null(title)) p <- p + annotate("text", x = x0 - .012, y = .60, label = title, hjust = 1, vjust = 1, size = T_ANN, colour = INK, family = FONT)
  if (!is.null(sub)) p <- p + geom_text(aes((xmin + xmax) / 2, .22, label = sub), size = T_ANN, vjust = 1, colour = MUTED, family = FONT)
  if (!is.null(sub_title)) p <- p + annotate("text", x = x0 - .012, y = .22, label = sub_title, hjust = 1, vjust = 1, size = T_ANN, colour = MUTED, family = FONT)
  p + coord_cartesian(xlim = c(0, 1), ylim = c(if (is.null(sub)) .3 else -.12, 1.02), expand = FALSE, clip = "off") + theme_blank()
}
# key_row(): a one-line colour key (points, lines or squares + text) laid out in inches; pass it to panel(key = ) to put it at the
# right end of the heading line. kind = "point", "line" or "square" (one value or one per entry); shapes for points; hollow = open points.
str_in <- function(x, size = S_ANN, face = "plain") systemfonts::string_width(x, family = FONT, size = size, res = 720, weight = if (face == "bold") "bold" else "normal") / 720   # text width, inches
# kind "ticks": short vertical lines, one per colour in ticks[[i]] (reference lines drawn in the colour of each model)
key_row <- function(labels, cols, kind = "point", shapes = 21, gap = .13, hollow = FALSE, ticks = list()) {
  n <- length(labels); kind <- rep_len(kind, n); mark <- .17; w <- mark + str_in(labels); x <- cumsum(c(0, head(w + gap, -1))); total <- sum(w) + gap * (n - 1)
  k <- tibble(x = x, lab = labels, col = unname(cols), shape = rep_len(shapes, n), kind = kind, hollow = rep_len(hollow, n)) %>% mutate(pf = ifelse(hollow, "white", col), pc = ifelse(hollow, col, "white"))
  p <- ggplot(k) + geom_segment(data = k[k$kind == "line", ], aes(x = x, xend = x + .13, y = .5, yend = .5, colour = col), linewidth = LW_LINE) + scale_colour_identity() +
    geom_point(data = k[k$kind == "square", ], aes(x + .065, .5, colour = col), shape = 15, size = 2.3) +
    geom_point(data = k[k$kind == "point", ], aes(x + .065, .5, fill = pf, colour = pc, shape = shape, stroke = ifelse(hollow, .7, P_STROKE), size = ifelse(hollow, P_SIZE * .8, P_SIZE))) +
    scale_fill_identity() + scale_shape_identity() + scale_size_identity() +
    geom_text(aes(x + mark, .5, label = lab), hjust = 0, size = T_ANN, colour = INK, family = FONT) + coord_cartesian(xlim = c(0, total), ylim = c(0, 1), expand = FALSE, clip = "off") + theme_blank()
  tk <- bind_rows(lapply(which(k$kind == "ticks"), function(i) { cc <- ticks[[as.character(i)]]; tibble(x = k$x[i] + .015 + (seq_along(cc) - 1) * min(.045, .12 / max(1, length(cc) - 1)), col = cc) }))
  if (nrow(tk)) p <- p + geom_segment(data = tk, aes(x = x, xend = x, y = .15, yend = .85, colour = col), linewidth = LW_LINE)
  attr(p, "width_in") <- total; p
}

# ------------------------------------------------------------------ 11  schematic primitives (design figures; coordinates in inches)
# rrect(): polygon of a rectangle with rounded corners; `corners` (tl, tr, br, bl) selects which corners are rounded.
rrect <- function(xmin, xmax, ymin, ymax, r = .06, corners = c(TRUE, TRUE, TRUE, TRUE), n = 8, id = 1) {
  r <- min(r, (xmax - xmin) / 2, (ymax - ymin) / 2); a <- seq(0, pi / 2, length.out = n)
  arc <- function(cx, cy, a0, on) if (on) cbind(cx + r * cos(a0 + a), cy + r * sin(a0 + a)) else NULL
  m <- rbind(if (corners[2]) arc(xmax - r, ymax - r, 0, TRUE) else c(xmax, ymax), if (corners[1]) arc(xmin + r, ymax - r, pi / 2, TRUE) else c(xmin, ymax),
             if (corners[4]) arc(xmin + r, ymin + r, pi, TRUE) else c(xmin, ymin), if (corners[3]) arc(xmax - r, ymin + r, 3 * pi / 2, TRUE) else c(xmax, ymin))
  data.frame(x = m[, 1], y = m[, 2], id = id)
}
# sch_card(): a rounded card with an optional coloured header band and header text; returns a list of layers.
#   fill = body colour, head = header band colour (NULL = no band), title in white on the band (or dark on the body when there is no band)
sch_card <- function(xmin, xmax, ymin, ymax, title = NULL, fill = CARD, head = NULL, border = NA, r = .07, head_h = .22, title_col = if (is.null(head)) INK else "white",
                     title_size = T_AX, sub = NULL) {
  out <- list(geom_polygon(data = rrect(xmin, xmax, ymin, ymax, r), aes(x, y), fill = fill, colour = border, linewidth = LW_AXIS))
  if (!is.null(head)) out <- c(out, list(geom_polygon(data = rrect(xmin, xmax, ymax - head_h, ymax, r, corners = c(TRUE, TRUE, FALSE, FALSE)), aes(x, y), fill = head, colour = NA)))
  if (!is.null(title)) out <- c(out, list(annotate("text", x = xmin + .08, y = ymax - head_h / 2, label = title, hjust = 0, vjust = .5, size = title_size, fontface = "bold", colour = title_col, family = FONT)))
  if (!is.null(sub)) out <- c(out, list(annotate("text", x = xmax - .08, y = ymax - head_h / 2, label = sub, hjust = 1, vjust = .5, size = T_ANN, colour = title_col, family = FONT)))
  out
}
# sch_arrow()/sch_elbow(): thin dark-grey connectors with a small closed head (straight; or horizontal-vertical-horizontal)
sch_arrow <- function(x, y, xend, yend, col = INK2, head = TRUE) annotate("segment", x = x, y = y, xend = xend, yend = yend, colour = col, linewidth = LW_AXIS * 1.3,
  arrow = if (head) arrow(length = unit(1.2, "mm"), type = "closed", angle = 25) else NULL, linejoin = "mitre")
sch_elbow <- function(x, y, xend, yend, xmid = (x + xend) / 2, col = INK2) list(
  annotate("path", x = c(x, xmid, xmid), y = c(y, y, yend), colour = col, linewidth = LW_AXIS * 1.3, linejoin = "round"), sch_arrow(xmid, yend, xend, yend, col))

# ------------------------------------------------------------------ 12  output
# save_fig(): PNG at 600 dpi (ragg) and PDF with live text (cairo), white background. w, h in inches; main figures are 7.2 in wide.
save_fig <- function(p, name, w, h, dir) {
  base <- file.path(dir, name)
  ragg::agg_png(paste0(base, ".png"), width = w, height = h, units = "in", res = 600, background = "white"); print(p); dev.off()
  cairo_pdf(paste0(base, ".pdf"), width = w, height = h, family = FONT, bg = "white"); print(p); dev.off()
  message("saved ", name, " (", w, " x ", h, " in)")
}

# Display names of the MIMIC-IV evaluation sets (the data files use the strings on the left as keys)
SET_RENAME <- c("MIMIC-IV test sets" = "MIMIC-Inpatient + Return-visit", "MIMIC-IV test" = "MIMIC-Inpatient test",
                "MIMIC-IV HF follow-up test" = "MIMIC-Return-visit test", "MIMIC-IV ED test" = "MIMIC-ED test")
rename_sets <- function(df) dplyr::mutate(df, dplyr::across(dplyr::where(is.character), ~ ifelse(.x %in% names(SET_RENAME), unname(SET_RENAME[.x]), .x)))

# ------------------------------------------------------------------ 12  shared panels
# lane_marks(): points with CI on the lanes of a row_chart (offset `off` from the row), hollow points allowed
lane_marks <- function(d, map, lim = c(-Inf, Inf), scales = TRUE) {
  if (!"hollow" %in% names(d)) d$hollow <- FALSE
  if (!"shape" %in% names(d)) d$shape <- 21
  d <- d %>% filter(!is.na(est)) %>% mutate(px = map(est), pl = map(pmax(lo, lim[1])), ph = map(pmin(hi, lim[2])), py = y + off)      # positions computed now, not when the plot is built
  c(list(geom_segment(data = d, aes(x = pl, xend = ph, y = py, yend = py, colour = col), linewidth = LW_CI),
         geom_point(data = d %>% filter(!hollow), aes(x = px, y = py, fill = col, shape = shape), colour = "white", stroke = P_STROKE, size = P_SIZE),
         geom_point(data = d %>% filter(hollow), aes(x = px, y = py, colour = col, shape = shape), fill = "white", stroke = .7, size = P_SIZE * .8)),
    if (scales) list(scale_colour_identity(), scale_shape_identity()))
}
# heldout_panel(): HF-ECGNet-EF in all ECG-echocardiogram pairs of held-out MIMIC-IV patients, by encounter of the ECG (Figure 2F).
# Returns list(B = plot, keyB = key, e = the ECG-level rows drawn in the panel).
heldout_panel <- function(sp) {
  sl <- c(all = "All held-out pairs", hf_admission = "ECG in an HF-coded admission", no_hf_code_at_encounter = "ECG without an HF code at the encounter", non_hf_admission = "     in a non-HF admission",
          no_admission = "     outside any admission", before_first_hf_admission = "ECG before the first HF admission")
  e <- sp %>% filter(stratum %in% names(sl), level == "ecg", !is.na(auroc)); pt <- sp %>% filter(stratum %in% names(sl), level == "patient", !is.na(auroc))
  fb <- e %>% mutate(ord = match(stratum, names(sl))) %>% arrange(ord) %>%
    transmute(type = "row", stratum, label = sl[stratum], ecgs = comma(as.numeric(n_ecgs)), pats = comma(as.numeric(n_patients)), rate = sprintf("%.0f%%", 100 * event_rate), est = auroc, lo = auroc_ci_low, hi = auroc_ci_high,
              txt = ci_txt(auroc, auroc_ci_low, auroc_ci_high)) %>% left_join(pt %>% transmute(stratum, p_est = auroc, p_lo = auroc_ci_low, p_hi = auroc_ci_high), by = "stratum")
  limB <- c(.82, .92); sectB <- c(.555, .815)
  marksB <- function(map, r) { d <- bind_rows(r %>% transmute(y, off = -.17, est, lo, hi, col = PAL[["ai"]], hollow = FALSE), r %>% transmute(y, off = .17, est = p_est, lo = p_lo, hi = p_hi, col = PAL[["ai"]], hollow = TRUE))
    lane_marks(d, map, limB) }
  B <- row_chart(fb, sectB, limB, seq(.82, .92, .02), labels = sprintf("%.2f", seq(.82, .92, .02)), xlab = "AUROC for LVEF <50% (95% CI)", marks = marksB, label_head = "Encounter of the ECG",
                 cols = list(list(x = .36, col = "ecgs", head = "ECGs", hjust = 1), list(x = .44, col = "pats", head = "Patients", hjust = 1), list(x = .535, col = "rate", head = "LVEF <50%", hjust = 1),
                             list(x = .84, col = "txt", head = "All ECGs")))
  keyB <- key_row(c("All ECGs", "One ECG per patient"), c(PAL[["ai"]], PAL[["ai"]]), hollow = c(FALSE, TRUE))
  list(B = B, keyB = keyB, e = e)
}
