# STAT 226 Final Consulting Project -- Sean Le
# Part 2: Modeling

# Run Part 1 (Final__Project_CleanUp.R) first.
# It creates the two data sets we use here: 
#   stocks_full : one row per company, Sector + 8 predictors
#   sector_wide : daily returns for each sector + the market

# Models, in order:
#   1. k nearest neighbors   (supervised)
#   2. Naive Bayes           (supervised)
#   3. Random Forest         (supervised)
#   4. k-means clustering    (unsupervised)
#   5. Bootstrapping         (Sharpe ratio confidence intervals)

library(tidyverse)
library(tidymodels)
library(kknn)
library(discrim)
library(klaR)
library(randomForest)
library(mdsr)
library(mosaic)
library(yardstick)
library(ggplot2)

# tidymodels and klaR both have a select() function,
# so we tell R to use the dplyr (tidyverse) one

select <- dplyr::select

# Training and testing data
# keep only the response (Sector) and the 8
# numerical predictors

stocks_model <- stocks_full |>
  select(Sector, earn_yield, div_yield, log_mktcap,
         log_ps, log_pb, range52, vol, beta)
glimpse(stocks_model)

nrow(stocks_model)

# Take an 80:20 % split for training:testing

# training data : about 0.8*478 = Approx 381
# testing data  : about 478 - 381 = 97

# strata = Sector makes sure every sector shows up in
# both data sets in about the same proportion (some
# sectors only have 23-33 companies, so a purely random
# split could leave one sector nearly empty in testing)

set.seed(226)

stocks_split <- stocks_model |>
  initial_split(prop = 0.80, strata = Sector)

train <- stocks_split |>
  training()

test <- stocks_split |>
  testing()

list(train, test) |>
  map_int(nrow)

# break-it-down for me!

breakdown4 <- train |>
  count(Sector) |>
  mutate(pct = n / sum(n))
breakdown4

# the largest sector (Consumer Discretionary) is about
# 16.3% of the companies. The "null model" that always
# guesses Consumer Discretionary is right about 16.3% of
# the time, so that is the accuracy to beat

null_accuracy <- max(breakdown4$pct)
null_accuracy

# the model formula we'll use for every classifier:
# Sector predicted by all 8 numerical variables

form <- as.formula(
  "Sector ~ earn_yield + div_yield + log_mktcap +
  log_ps + log_pb + range52 + vol + beta")

# 1. k nearest neighbors
# we classify a company by looking at the sectors of its
# k nearest neighbors in 8-dimensional Euclidean space,
# and classify by majority rule.
# scale = TRUE standardizes the predictors first, so a
# variable with big numbers (like vol, ~25) doesn't
# overpower one with small numbers (like beta, ~1)

mod_knn <- nearest_neighbor(neighbors = 5,
                            mode = "classification") |>
  set_engine("kknn", scale = TRUE) |>
  fit(form, data = train)

pred_knn <- train |>
  bind_cols(predict(mod_knn, new_data = train,
                    type = "class")) |>
  rename(sector_knn = .pred_class)

head(pred_knn)

pred_knn |>
  conf_mat(Sector, sector_knn)

pred_knn |>
  accuracy(Sector, sector_knn)

# is there an optimal k?
# Careful: accuracy on the TRAINING data always favors
# k = 1 (each company's nearest neighbor is itself!).
# So instead we use 10-fold cross-validation: split the
# training data into 10 parts, train on 9 parts, test on
# the 10th, and rotate through all 10 parts

knn_fit <- function(.data, k) {
  nearest_neighbor(neighbors = k,
                   mode = "classification") |>
    set_engine("kknn", scale = TRUE) |>
    fit(form, data = .data)
}

knn_accuracy <- function(mod, .new_data) {
  mod |>
    predict(new_data = .new_data) |>
    mutate(Sector = .new_data$Sector) |>
    accuracy(Sector, .pred_class) |>
    pull(.estimate)
}

# make the 10 folds (once, so every k uses the same folds)

set.seed(226)
folds <- vfold_cv(train, v = 10, strata = Sector)

# cross-validated accuracy for one k = average accuracy
# over the 10 folds. analysis() is the 9 parts we train
# on, assessment() is the 1 part we test on

knn_cv_accuracy <- function(k) {
  map_dbl(folds$splits, function(s) {
    knn_fit(analysis(s), k) |>
      knn_accuracy(assessment(s))
  }) |>
    mean()
}

ks <- c(1:10, 13, 15, 17, 19, 23, 27, 31)

knn_tune <- tibble(
  k = ks,
  mod = map(k, knn_fit, .data = train),
  train_accuracy = map_dbl(mod, knn_accuracy,
                           .new_data = train),
  cv_accuracy = map_dbl(k, knn_cv_accuracy))
knn_tune

# plot both accuracies against k

knn_tune |>
  pivot_longer(c(train_accuracy, cv_accuracy),
               names_to = "type", values_to = "accuracy") |>
  ggplot(aes(x = k, y = accuracy, color = type)) +
  geom_point() +
  geom_line() +
  geom_hline(yintercept = null_accuracy, linetype = 3, lwd = 1) +
  ylab("Accuracy rate") +
  ggtitle("kNN: choosing k")

# pick the k with the highest cross-validated accuracy

best_k <- knn_tune$k[which.max(knn_tune$cv_accuracy)]
best_k

mod_knn_best <- knn_fit(train, best_k)

# can we apply the algorithm to the test data set?

pred_knn_test <- test |>
  bind_cols(predict(mod_knn_best, new_data = test,
                    type = "class")) |>
  rename(sector_knn_test = .pred_class)

head(pred_knn_test)

# confusion matrix for test data predictions,
# model trained on the training data set

pred_knn_test |>
  conf_mat(Sector, sector_knn_test)

# a heat-map version of the confusion matrix is
# easier to read with 10 sectors

pred_knn_test |>
  conf_mat(Sector, sector_knn_test) |>
  autoplot(type = "heatmap") +
  ggtitle("kNN confusion matrix (test data)") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# test accuracy

acc_knn <- pred_knn_test |>
  accuracy(Sector, sector_knn_test) |>
  pull(.estimate)
acc_knn

# 2. Naive Bayes
# Naive Bayes uses Bayes' rule:
# P(sector | predictors) is proportional to
# P(sector) * P(earn_yield | sector) * P(div_yield | sector) * ...
# The "naive" part: it treats the 8 predictors as
# independent within each sector

mod_nb <- naive_Bayes(mode = "classification") |>
  set_engine("klaR") |>
  fit(form, data = train)

pred_train_nb <- train |>
  bind_cols(predict(mod_nb, new_data = train,
                    type = "class")) |>
  rename(sector_nb = .pred_class)

head(pred_train_nb)

pred_train_nb |>
  conf_mat(Sector, sector_nb)

accuracy(pred_train_nb, Sector, sector_nb)

# how does the model do on the test data set

pred_test_nb <- test |>
  bind_cols(predict(mod_nb, new_data = test,
                    type = "class")) |>
  rename(sector_nb_test = .pred_class)

head(pred_test_nb)

pred_test_nb |>
  conf_mat(Sector, sector_nb_test)

acc_nb <- accuracy(pred_test_nb, Sector, sector_nb_test) |>
  pull(.estimate)
acc_nb

# note: the predictors are NOT really independent
# (vol and beta have correlation 0.69, see Part 1),
# which is one reason Naive Bayes may trail the others

# 3. Random Forest
# we are going to bootstrap a lot of trees, so for
# reproducibility set a seed.
# mtry = 3: each split looks at 3 randomly chosen
# predictors (about the square root of 8)

set.seed(226)

mod_forest <- rand_forest(
  mode = "classification",
  mtry = 3,
  trees = 500
) |>
  set_engine("randomForest") |>
  fit(form, data = train)

mod_forest

# training data predictions (we are in danger of
# overfitting here, so expect this to be very high)

pred_forest <- train |>
  bind_cols(predict(mod_forest, new_data = train,
                    type = "class")) |>
  rename(sector_rf = .pred_class)

accuracy(pred_forest, Sector, sector_rf)

# test data predictions -- this is the honest number

pred_forest_test <- test |>
  bind_cols(predict(mod_forest, new_data = test,
                    type = "class")) |>
  rename(sector_rf_test = .pred_class)

pred_forest_test |>
  conf_mat(Sector, sector_rf_test)

pred_forest_test |>
  conf_mat(Sector, sector_rf_test) |>
  autoplot(type = "heatmap") +
  ggtitle("Random Forest confusion matrix (test data)") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

acc_rf <- accuracy(pred_forest_test, Sector, sector_rf_test) |>
  pull(.estimate)
acc_rf

# which sectors does it get right?
# (share of each actual sector predicted correctly)

pred_forest_test |>
  group_by(Sector) |>
  summarize(n = n(),
            pct_correct = mean(Sector == sector_rf_test))

# which variables in our pool seem to be the
# most important?

randomForest::importance(mod_forest$fit) |>
  as_tibble(rownames = "variable") |>
  arrange(desc(MeanDecreaseGini))

randomForest::importance(mod_forest$fit) |>
  as_tibble(rownames = "variable") |>
  ggplot(aes(x = MeanDecreaseGini,
             y = reorder(variable, MeanDecreaseGini))) +
  geom_col(fill = "purple3") +
  ylab(NULL) +
  ggtitle("Random Forest variable importance")

# Does the price data help? Re-fit the forest with only
# the 6 financial-statement predictors (no vol or beta)

form_fin <- as.formula(
  "Sector ~ earn_yield + div_yield + log_mktcap +
  log_ps + log_pb + range52")

set.seed(226)

mod_forest_fin <- rand_forest(
  mode = "classification",
  mtry = 2,
  trees = 500
) |>
  set_engine("randomForest") |>
  fit(form_fin, data = train)

acc_rf_fin <- test |>
  bind_cols(predict(mod_forest_fin, new_data = test,
                    type = "class")) |>
  accuracy(Sector, .pred_class) |>
  pull(.estimate)
acc_rf_fin


# Comparing the three classifiers

model_compare <- tibble(
  model = c("Null model (always guess largest sector)",
            paste0("kNN (k = ", best_k, ")"),
            "Naive Bayes",
            "Random Forest (6 financial variables)",
            "Random Forest (all 8 variables)"),
  test_accuracy = c(null_accuracy, acc_knn, acc_nb,
                    acc_rf_fin, acc_rf))
model_compare

model_compare |>
  ggplot(aes(x = test_accuracy, y = reorder(model, test_accuracy))) +
  geom_col(fill = "purple3") +
  geom_text(aes(label = round(test_accuracy, 3)), hjust = -0.1) +
  xlim(0, 0.7) +
  ylab(NULL) +
  ggtitle("Test accuracy by model")

# keep in mind the test set is only about 97 companies,
# so each company is worth about 1 percentage point of
# accuracy. Differences of a few points between models
# could easily be luck of the split

# 4. k-means clustering
# k-means is "unsupervised": we give it only the 8
# numerical variables, NOT the sector, and let it find
# groups of similar companies on its own.
# We use the whole data set (no training/testing split)

stocks_num <- stocks_full |>
  select(earn_yield:beta)
head(stocks_num)

# k-means uses Euclidean distance, so we standardize
# each variable (subtract its mean, divide by its sd).
# Otherwise vol (~25) would dominate beta (~1)

stocks_scaled <- stocks_num |>
  scale() |>
  as.data.frame()
head(stocks_scaled)

# how many clusters? The "elbow" plot shows the total
# within-cluster sum of squares for k = 1 to 12.
# Look for the k where the curve stops dropping quickly

set.seed(226)

elbow <- tibble(
  k = 1:12,
  wss = map_dbl(k, function(k) {
    kmeans(stocks_scaled, centers = k, nstart = 25)$tot.withinss
  }))
elbow

ggplot(elbow, aes(x = k, y = wss)) +
  geom_point() +
  geom_line() +
  scale_x_continuous(breaks = 1:12) +
  ylab("Total within-cluster sum of squares") +
  ggtitle("Elbow plot")

# nstart = 25 runs k-means 25 times from different
# random starting centers and keeps the best result

# ---- k = 4 clusters: what kinds of companies are there?

set.seed(226)

stock_clusters4 <- stocks_scaled |>
  kmeans(centers = 4, nstart = 25) |>
  fitted("classes") |>
  as.character()

stocks_k4 <- stocks_full |>
  mutate(cluster = stock_clusters4)

# describe each cluster with the median of each
# variable (in original units, so we can interpret)

stocks_k4 |>
  group_by(cluster) |>
  summarize(n = n(), across(earn_yield:beta, median)) |>
  print(width = Inf)

# which sectors land in which cluster?

table(stocks_k4$cluster, stocks_k4$Sector)

# plot the clusters on two of the variables

stocks_k4 |>
  mutate(cluster = recode(cluster,
                          "1" = "Value",
                          "2" = "Money-losers",
                          "3" = "Growth",
                          "4" = "Income")) |>
  pivot_longer(c(earn_yield, div_yield, log_mktcap, log_ps,
                 log_pb, range52, vol),
               names_to = "variable", values_to = "value") |>
  ggplot(aes(x = value, y = beta)) +
  geom_point(aes(color = cluster), alpha = 0.6, size = 1) +
  facet_wrap(~variable, scales = "free_x", ncol = 4) +
  xlab(NULL) +
  ggtitle("Each variable vs beta, colored by k-means cluster")

stocks_k4 |>
  mutate(cluster = recode(cluster,
                          "1" = "Value",
                          "2" = "Money-losers",
                          "3" = "Growth",
                          "4" = "Income")) |>
  ggplot(aes(x = log_pb, y = beta)) +
  geom_point(aes(color = cluster), alpha = 0.7) +
  ggtitle("k-means clusters (k = 4): beta vs price/book")

# ---- k = 10 clusters: do the clusters match the 10 sectors?

set.seed(226)

stock_clusters10 <- stocks_scaled |>
  kmeans(centers = 10, nstart = 25) |>
  fitted("classes") |>
  as.character()

stocks_k10 <- stocks_full |>
  mutate(cluster = stock_clusters10)

table(stocks_k10$cluster, stocks_k10$Sector)

# now WE assign a sector to each cluster: the sector
# that shows up most often in that cluster (majority rule)

cluster_label <- stocks_k10 |>
  count(cluster, Sector) |>
  group_by(cluster) |>
  slice_max(n, n = 1, with_ties = FALSE) |>
  select(cluster, sector_kmeans = Sector)
cluster_label

stocks_k10 <- stocks_k10 |>
  left_join(cluster_label, by = "cluster") |>
  mutate(sector_kmeans = factor(sector_kmeans,
                                levels = levels(Sector)))

# the confusion matrix and accuracy -- we're a bit
# unsupervised AND supervised again

stocks_k10 |>
  conf_mat(truth = Sector, estimate = sector_kmeans)

accuracy(stocks_k10, Sector, sector_kmeans)

# 5. Bootstrapping the Sharpe ratio
# The Sharpe ratio measures return per unit of risk:
#
#   Sharpe = (mean daily return - risk-free rate) / sd(daily return)
#
# multiplied by sqrt(252) to put it in yearly terms.
# For the risk-free rate we use about 0.4% per year
# (roughly the average 3-month T-bill rate, 2013-2018)

rf_daily <- 0.004 / 252

sharpe <- function(r) {
  (mean(r) - rf_daily) / sd(r) * sqrt(252)
}

# the observed Sharpe ratio for each sector and
# the whole market

sector_cols <- setdiff(names(sector_wide), "date")

sharpe_obs <- sector_wide |>
  select(all_of(sector_cols)) |>
  map_dbl(sharpe)
round(sharpe_obs, 2)

# One Sharpe ratio from 5 years of data is just an
# estimate. How sure are we? We bootstrap: resample the
# 1258 trading days WITH replacement, recompute the
# Sharpe ratio, and repeat 5000 times.
#
# We resample whole DAYS (rows of sector_wide), so every
# sector gets the same resampled days. That lets us
# compare two sectors fairly later.

set.seed(226)

ndays <- nrow(sector_wide)
num_samp <- 5000

boot_sharpe <- matrix(NA, nrow = num_samp, ncol = length(sector_cols))
colnames(boot_sharpe) <- sector_cols

# the for loop which creates the bootstrap Sharpe ratios

for (i in 1:num_samp) {
  bootsample <- slice_sample(sector_wide, n = ndays, replace = TRUE)
  boot_sharpe[i, ] <- bootsample |>
    select(all_of(sector_cols)) |>
    map_dbl(sharpe)
}
boot_sharpe <- as.data.frame(boot_sharpe)
head(boot_sharpe)

# histogram of the bootstrap Sharpe ratios for
# Information Technology

ggplot(data = boot_sharpe, aes(x = `Information Technology`)) +
  geom_histogram(aes(y = after_stat(density)),
                 binwidth = 0.1, color = "black",
                 fill = "purple3") +
  stat_function(fun = dnorm,
                args = list(mean = mean(boot_sharpe$`Information Technology`),
                            sd = sd(boot_sharpe$`Information Technology`)),
                color = "red", lwd = 1) +
  ggtitle("Histogram of Bootstrap Sharpe Ratios: Info Tech") +
  xlab("bootstrap Sharpe ratio")

favstats(boot_sharpe$`Information Technology`)

# 95% confidence intervals for every sector

# CI Method 1: quantiles of the bootstrap distribution
# CI Method 2: estimate +/- 1.96 * (sd of the bootstrap distribution)

sharpe_ci <- tibble(
  sector  = sector_cols,
  sharpe  = sharpe_obs,
  lower_q = map_dbl(boot_sharpe, quantile, 0.025),
  upper_q = map_dbl(boot_sharpe, quantile, 0.975),
  lower_n = sharpe_obs - 1.96 * map_dbl(boot_sharpe, sd),
  upper_n = sharpe_obs + 1.96 * map_dbl(boot_sharpe, sd)) |>
  arrange(desc(sharpe))
sharpe_ci |>
  mutate(across(where(is.numeric), \(x) round(x, 2)))

# plot the Sharpe ratios with their 95% CIs

sharpe_ci |>
  filter(sector != "mkt_ret") |>
  ggplot(aes(x = sharpe, y = reorder(sector, sharpe))) +
  geom_errorbar(aes(xmin = lower_q, xmax = upper_q),
                width = 0.2, color = "purple3", lwd = 1,
                orientation = "y") +
  geom_point(size = 3, color = "navy") +
  geom_vline(xintercept = sharpe_obs["mkt_ret"],
             linetype = 2, color = "red") +
  geom_vline(xintercept = 0, color = "grey") +
  ylab(NULL) +
  xlab("Sharpe ratio (dashed line = whole market)") +
  ggtitle("Sharpe Ratio by Sector with 95% Bootstrap CIs")

# Is Info Tech's Sharpe ratio REALLY higher than Energy's?
# Because each bootstrap sample used the same days for
# every sector, we can just subtract column by column

boot_sharpe <- boot_sharpe |>
  mutate(tech_minus_energy = `Information Technology` - Energy)

diff_obs <- sharpe_obs["Information Technology"] - sharpe_obs["Energy"]
diff_obs

ggplot(data = boot_sharpe, aes(x = tech_minus_energy)) +
  geom_histogram(aes(y = after_stat(density)),
                 binwidth = 0.1, color = "black",
                 fill = "purple3") +
  geom_vline(xintercept = 0, color = "red", lwd = 1) +
  ggtitle("Bootstrap: Sharpe(Info Tech) - Sharpe(Energy)") +
  xlab("difference in Sharpe ratios")

c(quantile(boot_sharpe$tech_minus_energy, 0.025),
  quantile(boot_sharpe$tech_minus_energy, 0.975))

# if 0 is NOT inside this interval, the difference
# is statistically significant

# proportion of bootstrap samples where Tech beat Energy

mean(boot_sharpe$tech_minus_energy > 0)

# One caution: bootstrapping assumes the days are
# independent. Stock returns can be slightly related from
# one day to the next (autocorrelation). Check the
# correlation of each sector's return today with
# its return yesterday:

sector_wide |>
  select(all_of(sector_cols)) |>
  map_dbl(function(r) cor(r[-1], r[-length(r)])) |>
  round(3)

# these are all close to 0, so resampling single days
# is reasonable here

# that's a wrap!
