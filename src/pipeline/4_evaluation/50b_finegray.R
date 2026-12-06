# R part of step 50: Fine–Gray model (survival::finegray + weighted coxph); event 1 = change of LVEF category, 2 = death before the event (competing event).
# Usage: Rscript 50b_finegray.R <analysis table csv>; the output is written as _result.csv under the same name (aggregates only).
suppressPackageStartupMessages(library(survival))
args <- commandArgs(TRUE); path <- args[1]
d <- read.csv(path)
d$status <- factor(d$fg_status, levels = 0:2, labels = c("censor", "event", "death"))
out <- list()
for (expo in c("positive", "per_0_1")) {
  f <- as.formula(paste("Surv(fg_time, status) ~", expo, "+ age + sex_male + lvef_low_band"))
  fg <- finegray(f, data = d, etype = "event")
  m <- coxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~", expo, "+ age + sex_male + lvef_low_band")), data = fg, weight = fgwt)
  s <- summary(m)$conf.int[expo, ]
  out[[expo]] <- data.frame(exposure = expo, est = s[["exp(coef)"]], lo = s[["lower .95"]], hi = s[["upper .95"]],
                            n = nrow(d), events = sum(d$fg_status == 1), deaths = sum(d$fg_status == 2))
}
write.csv(do.call(rbind, out), sub("\\.csv$", "_result.csv", path), row.names = FALSE)
