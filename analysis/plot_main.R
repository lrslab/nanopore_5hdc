# Plot model predictions and their performance against the study labels.
suppressPackageStartupMessages(library(ggplot2))
library(grid)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("Usage: Rscript analysis/plot_main.R <prediction-table-directory>")
out <- normalizePath(args[[1]], mustWork = TRUE)
read_table <- function(name) read.delim(file.path(out, name), check.names = FALSE)

cols <- c(Neg = "#697783", "1" = "#687FAF", "2" = "#217F85", "3" = "#BE603E")
samples <- names(cols)
dna <- c("Genome", "pET28a", "TK")
theme_set(theme_classic(base_size = 9, base_family = "Helvetica") + theme(
    axis.text = element_text(colour = "#263033", size = 8),
    axis.line = element_line(linewidth = .3), axis.ticks = element_line(linewidth = .3),
    plot.title = element_text(face = "bold", size = 11, hjust = 0),
    plot.subtitle = element_text(size = 8),
    strip.background = element_blank(), strip.text = element_text(face = "bold", size = 9),
    legend.position = "top", legend.title = element_blank(), legend.text = element_text(size = 8),
    legend.key.width = unit(4, "mm"), legend.margin = margin(1, 0, 1, 0),
    panel.spacing = unit(3, "mm"), plot.margin = margin(5, 6, 5, 5)
))

reads <- read_table("read_fractions.tsv")
reads$sample <- factor(reads$sample, levels = samples)
reads$DNA <- factor(reads$DNA, levels = dna)
set.seed(2026111075)
reads$x <- as.numeric(reads$sample) + runif(nrow(reads), -.25, .25)
high <- 4 * reads$model_C >= reads$C
sm <- subset(read_table("read_fraction_summary.tsv"), DNA != "Overall")
sm$DNA <- factor(sm$DNA, levels = dna)
sm$x <- match(sm$sample, samples)
sm$label <- sprintf("%.2f%%\nn=%s", 100 * sm$high_fraction, format(sm$reads, big.mark = ",", trim = TRUE))
missing_tk <- data.frame(DNA = factor("TK", levels = dna), x = 2, y = 53)
panel_a <- ggplot(reads, aes(x, 100 * model_fraction)) +
    geom_hline(yintercept = 25, linewidth = .3, linetype = 2, colour = "#59636D") +
    geom_point(data = reads[!high, ], colour = "#909CA3", alpha = .13, size = .45, stroke = 0) +
    geom_point(data = reads[high, ], aes(colour = sample), alpha = .73, size = .8, stroke = 0) +
    geom_text(data = sm, aes(x = x, y = 116, label = label), inherit.aes = FALSE, size = 2.4, lineheight = .96) +
    geom_text(data = missing_tk, aes(x, y), label = "N/A", inherit.aes = FALSE, colour = "#687783", size = 2.7) +
    facet_wrap(~DNA, ncol = 1) +
    scale_colour_manual(values = cols, guide = "none") +
    scale_x_continuous(breaks = 1:4, labels = samples, limits = c(.5, 4.5), expand = expansion(mult = 0)) +
    scale_y_continuous(limits = c(-3, 127), breaks = c(0, 25, 50, 75, 100), expand = expansion(mult = 0)) +
    labs(title = "a   Calls per read", subtitle = "Model score cutoff 0.995",
         x = "Sample", y = "Predicted modified C per read (%)")

stats <- read_table("test_performance.tsv")
metrics <- rbind(
    transform(stats, measure = "Recall", value = recall, lo = recall_lo, hi = recall_hi),
    transform(stats, measure = "Precision", value = precision, lo = precision_lo, hi = precision_hi)
)
row_order <- c("TK", "pET28a", "Genome", "Overall")
metrics$row <- match(metrics$DNA, row_order) + ifelse(metrics$measure == "Recall", .17, -.17)
metrics$measure <- factor(metrics$measure, levels = c("Recall", "Precision"))
panel_b <- ggplot(metrics, aes(100 * value, row, colour = measure)) +
    geom_errorbar(aes(xmin = 100 * lo, xmax = 100 * hi), orientation = "y", width = .12, linewidth = .4) +
    geom_point(size = 1.9) +
    geom_text(aes(x = 102.4, label = sprintf("%.1f", 100 * value)), size = 2.45, show.legend = FALSE) +
    scale_colour_manual(values = c(Recall = "#217F85", Precision = "#B25637")) +
    scale_y_continuous(breaks = 1:4, labels = row_order, limits = c(.55, 4.45), expand = expansion(mult = 0)) +
    scale_x_continuous(breaks = c(90, 95, 100), limits = c(89, 104), expand = expansion(mult = 0)) +
    labs(title = "b   Test performance", x = "Recall or precision (%)", y = NULL)

pooled <- read_table("pooled_counts.tsv")
pooled <- merge(expand.grid(sample = samples, DNA = dna), pooled, all.x = TRUE)
pooled$sample <- factor(pooled$sample, levels = samples)
pooled$DNA <- factor(pooled$DNA, levels = dna)
pooled$value <- 100 * pooled$C_fraction
labels <- subset(pooled, sample %in% c("2", "3"))
labels$label_y <- labels$value + ifelse(labels$DNA == "TK" & labels$sample == "3", -1.4, .65)
panel_c <- ggplot(pooled, aes(sample, value, colour = sample, group = 1)) +
    geom_line(colour = "#ACB7BC", linewidth = .4, na.rm = TRUE) +
    geom_point(size = 2.1, na.rm = TRUE) +
    geom_text(data = labels, aes(y = label_y, label = sprintf("%.2f", value)),
              vjust = 0, size = 2.55, show.legend = FALSE) +
    geom_text(data = subset(pooled, DNA == "TK" & sample == "1"), aes(y = 0),
              label = "N/A", vjust = -1.2, colour = "#687783", size = 2.3) +
    facet_wrap(~DNA, nrow = 1) +
    scale_colour_manual(values = cols, guide = "none") +
    scale_x_discrete(drop = FALSE, expand = expansion(add = .72)) +
    scale_y_continuous(limits = c(0, 14), breaks = c(0, 5, 10), expand = expansion(mult = c(.015, 0))) +
    labs(title = "c   Calls by sample", x = "Sample", y = "Predicted modified C (%)") +
    theme(panel.spacing = unit(2.5, "mm"), axis.text.x = element_text(angle = 45, hjust = 1))

profiles <- read_table("plasmid_profiles_50bp.tsv")
parts <- lapply(split(profiles, profiles$DNA), function(z) {
    bins <- expand.grid(sample = unique(z$sample), position = seq(25, max(z$position), 50))
    merged <- merge(bins, z, all.x = TRUE, sort = TRUE)
    merged$DNA <- z$DNA[1]
    merged
})
windows <- do.call(rbind, parts)
windows$sample <- factor(windows$sample, levels = samples)
windows$DNA <- factor(windows$DNA, levels = c("pET28a", "TK"))
panel_d <- ggplot(windows, aes(position, 100 * fraction, colour = sample, group = sample)) +
    geom_line(linewidth = .4, na.rm = TRUE) + facet_wrap(~DNA, ncol = 1) +
    scale_colour_manual(values = cols, breaks = samples, drop = FALSE) +
    scale_x_continuous(breaks = c(0, 2000, 4000, 6000), labels = c("0", "2,000", "4,000", "6,000"),
                       limits = c(0, 6600), expand = expansion(mult = c(.01, .02))) +
    scale_y_continuous(limits = c(0, NA), expand = expansion(mult = c(.015, .08))) +
    labs(title = "d   Plasmid profiles", subtitle = "50-bp shared-sequence windows",
         colour = "Sample", x = "Reference position (bp)", y = "Predicted modified C (%)") +
    theme(legend.title = element_text(size = 8), panel.spacing = unit(5, "mm"))

draw <- function() {
    grid.newpage()
    pushViewport(viewport(layout = grid.layout(2, 3, widths = unit(c(71, 75, 79), "mm"),
                                               heights = unit(c(61, 64), "mm"))))
    print(panel_a, vp = viewport(layout.pos.row = 1:2, layout.pos.col = 1))
    print(panel_b, vp = viewport(layout.pos.row = 1, layout.pos.col = 2))
    print(panel_c, vp = viewport(layout.pos.row = 2, layout.pos.col = 2))
    print(panel_d, vp = viewport(layout.pos.row = 1:2, layout.pos.col = 3))
    popViewport()
}

pdf(file.path(out, "model_predictions.pdf"), width = 225 / 25.4, height = 125 / 25.4,
    family = "Helvetica", useDingbats = FALSE)
draw()
invisible(dev.off())
ragg::agg_png(file.path(out, "model_predictions.png"), width = 225, height = 125,
              units = "mm", res = 300, background = "white")
draw()
invisible(dev.off())
