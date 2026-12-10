# Conventional inverse-variance random-effects synthesis with metafor.
args <- commandArgs(trailingOnly = TRUE)
suppressPackageStartupMessages(library(metafor))
d <- read.csv(args[1])
normal <- rma.uni(yi=yi, vi=vi, data=d, method="REML", test="z")
kh <- rma.uni(yi=yi, vi=vi, data=d, method="REML", test="knha")
stopifnot(isTRUE(all.equal(as.numeric(coef(normal)), as.numeric(coef(kh)))))
out <- data.frame(
  metafor_version = as.character(packageVersion("metafor")),
  k = nrow(d), mu = as.numeric(coef(kh)), tau = sqrt(kh$tau2),
  lower_knha = kh$ci.lb, upper_knha = kh$ci.ub,
  lower_z = normal$ci.lb, upper_z = normal$ci.ub,
  se_z = normal$se, se_knha = kh$se
)
write.csv(out,args[2],row.names=FALSE)
print(out)
