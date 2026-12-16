# STAT 226 Final Consulting Project -- Sean Le
# Appendix: R code
#
# Data (Kaggle): financials.csv (Fisher, 2018) and
# all_stocks_5yr.csv (Nugent, 2018)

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

# klaR loads the MASS package, which has its own select(),
# so tell R to use the dplyr (tidyverse) select()

select <- dplyr::select

#Step 1: Data cleaning

set.seed(226)

# bring in financials.csv

fin <- read.csv(file=file.choose())
head(fin,10)
glimpse(fin)
summary(fin)

breakdown1 <- fin |>
  count(Sector) |>
  mutate(pct = n / sum(n))
breakdown1

fin <- fin |>
  filter(Sector != "Telecommunication Services")

breakdown2 <- fin |>
  count(Sector) |>
  mutate(pct = n / sum(n))
breakdown2

sum(fin$X52.Week.Low > fin$X52.Week.High)

fin <- fin |>
  rename(wk52_high = X52.Week.Low,
         wk52_low  = X52.Week.High)

fin <- fin |>
  select(-EBITDA, -SEC.Filings)

sum(fin$Price.Earnings < 0, na.rm = TRUE)
sum(fin$Price.Earnings > 100, na.rm = TRUE)

trim <- function(x, p = 0.01) {
  q <- quantile(x, c(p, 1 - p), na.rm = TRUE)
  pmin(pmax(x, q[1]), q[2])
}

stocks <- fin |>
  mutate(earn_yield = trim(Earnings.Share / Price * 100),
         div_yield  = trim(Dividend.Yield),
         log_mktcap = log10(Market.Cap),
         log_ps     = log(Price.Sales),
         log_pb     = trim(log(Price.Book)),
         range52    = trim((wk52_high - wk52_low) / wk52_high * 100),
         Sector     = factor(Sector)) |>
  select(Symbol, Name, Sector, earn_yield, div_yield,
         log_mktcap, log_ps, log_pb, range52)

colSums(is.na(stocks))

stocks <- stocks |>
  drop_na()

nrow(stocks)
glimpse(stocks)

# bring in all_stocks_5yr.csv (about 619,000 rows)

prices <- read.csv(file=file.choose())
head(prices,10)
glimpse(prices)

prices <- prices |>
  mutate(date = as.Date(date)) |>
  rename(Symbol = Name)

range(prices$date)
n_distinct(prices$Symbol)

prices <- prices |>
  arrange(Symbol, date) |>
  group_by(Symbol) |>
  mutate(ret = close / lag(close) - 1) |>
  ungroup() |>
  filter(!is.na(ret))

prices |>
  filter(ret < -0.40 | ret > 0.60) |>
  select(Symbol, date, close, ret)

prices <- prices |>
  mutate(ret = ifelse(ret < -0.40 | (Symbol == "LNT" & ret > 0.60),
                      0, ret))

prices <- prices |>
  inner_join(stocks |> select(Symbol, Sector, div_yield),
             by = "Symbol")

n_distinct(prices$Symbol)

prices <- prices |>
  mutate(tot_ret = ret + div_yield / 100 / 252)

market <- prices |>
  group_by(date) |>
  summarize(mkt_ret = mean(tot_ret))

head(market)

risk <- prices |>
  inner_join(market, by = "date") |>
  group_by(Symbol) |>
  summarize(days = n(),
            vol  = sd(ret) * sqrt(252) * 100,
            beta = cov(ret, mkt_ret) / var(mkt_ret)) |>
  filter(days >= 750)

summary(risk)

stocks_full <- stocks |>
  inner_join(risk |> select(Symbol, vol, beta), by = "Symbol")

nrow(stocks_full)
glimpse(stocks_full)

sector_ret <- prices |>
  group_by(Sector, date) |>
  summarize(sec_ret = mean(tot_ret), .groups = "drop")

sector_wide <- sector_ret |>
  pivot_wider(names_from = Sector, values_from = sec_ret) |>
  inner_join(market, by = "date") |>
  arrange(date)

head(sector_wide)
nrow(sector_wide)

breakdown3 <- stocks_full |>
  count(Sector) |>
  mutate(pct = n / sum(n))
breakdown3

max(breakdown3$pct)

stocks_full |>
  group_by(Sector) |>
  summarize(across(earn_yield:beta, median)) |>
  print(width = Inf)

stocks_full |>
  select(earn_yield:beta) |>
  cor() |>
  round(2)

stocks_full |>
  pivot_longer(earn_yield:beta, names_to = "variable",
               values_to = "value") |>
  ggplot(aes(x = value, y = Sector)) +
  geom_boxplot(fill = "purple3", alpha = 0.6) +
  facet_wrap(~variable, scales = "free_x", ncol = 4) +
  labs(x = NULL, y = NULL) +
  ggtitle("Financial Profile by Sector")

sector_ret |>
  group_by(Sector) |>
  summarize(ann_ret = mean(sec_ret) * 252 * 100,
            ann_vol = sd(sec_ret) * sqrt(252) * 100) |>
  ggplot(aes(x = ann_vol, y = ann_ret)) +
  geom_point(color = "purple3", size = 3) +
  geom_text(aes(label = Sector), vjust = -0.8, size = 3) +
  labs(x = "Annualized volatility (%)",
       y = "Annualized return incl. dividends (%)") +
  ggtitle("Risk vs. Return by Sector, 2013-2018")

# ---- Step 2: Supervised models (kNN, Naive Bayes, Random Forest) ----

stocks_model <- stocks_full |>
  select(Sector, earn_yield, div_yield, log_mktcap,
         log_ps, log_pb, range52, vol, beta)
glimpse(stocks_model)

nrow(stocks_model)

set.seed(226)

stocks_split <- stocks_model |>
  initial_split(prop = 0.80, strata = Sector)

train <- stocks_split |>
  training()

test <- stocks_split |>
  testing()

list(train, test) |>
  map_int(nrow)

breakdown4 <- train |>
  count(Sector) |>
  mutate(pct = n / sum(n))
breakdown4

null_accuracy <- max(breakdown4$pct)
null_accuracy

form <- as.formula(
  "Sector ~ earn_yield + div_yield + log_mktcap +
  log_ps + log_pb + range52 + vol + beta")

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

set.seed(226)
folds <- vfold_cv(train, v = 10, strata = Sector)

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

knn_tune |>
  pivot_longer(c(train_accuracy, cv_accuracy),
               names_to = "type", values_to = "accuracy") |>
  ggplot(aes(x = k, y = accuracy, color = type)) +
  geom_point() +
  geom_line() +
  geom_hline(yintercept = null_accuracy, linetype = 3, lwd = 1) +
  ylab("Accuracy rate") +
  ggtitle("kNN: choosing k")

best_k <- knn_tune$k[which.max(knn_tune$cv_accuracy)]
best_k

mod_knn_best <- knn_fit(train, best_k)

pred_knn_test <- test |>
  bind_cols(predict(mod_knn_best, new_data = test,
                    type = "class")) |>
  rename(sector_knn_test = .pred_class)

head(pred_knn_test)

pred_knn_test |>
  conf_mat(Sector, sector_knn_test)

pred_knn_test |>
  conf_mat(Sector, sector_knn_test) |>
  autoplot(type = "heatmap") +
  ggtitle("kNN confusion matrix (test data)") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

acc_knn <- pred_knn_test |>
  accuracy(Sector, sector_knn_test) |>
  pull(.estimate)
acc_knn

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

set.seed(226)

mod_forest <- rand_forest(
  mode = "classification",
  mtry = 3,
  trees = 500
) |>
  set_engine("randomForest") |>
  fit(form, data = train)

mod_forest

pred_forest <- train |>
  bind_cols(predict(mod_forest, new_data = train,
                    type = "class")) |>
  rename(sector_rf = .pred_class)

accuracy(pred_forest, Sector, sector_rf)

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

pred_forest_test |>
  group_by(Sector) |>
  summarize(n = n(),
            pct_correct = mean(Sector == sector_rf_test))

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

#Step 3: k-means clustering

stocks_num <- stocks_full |>
  select(earn_yield:beta)
head(stocks_num)

stocks_scaled <- stocks_num |>
  scale() |>
  as.data.frame()
head(stocks_scaled)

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

set.seed(226)

stock_clusters4 <- stocks_scaled |>
  kmeans(centers = 4, nstart = 25) |>
  fitted("classes") |>
  as.character()

stocks_k4 <- stocks_full |>
  mutate(cluster = stock_clusters4)

stocks_k4 |>
  mutate(cluster = recode(cluster,
                          "1" = "Value",
                          "2" = "Money-losers",
                          "3" = "Growth",
                          "4" = "Income")) |>
  group_by(cluster) |>
  summarize(n = n(), across(earn_yield:beta, median)) |>
  print(width = Inf)

table(stocks_k4$cluster, stocks_k4$Sector)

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

set.seed(226)

stock_clusters10 <- stocks_scaled |>
  kmeans(centers = 10, nstart = 25) |>
  fitted("classes") |>
  as.character()

stocks_k10 <- stocks_full |>
  mutate(cluster = stock_clusters10)

table(stocks_k10$cluster, stocks_k10$Sector)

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

stocks_k10 |>
  conf_mat(truth = Sector, estimate = sector_kmeans)

accuracy(stocks_k10, Sector, sector_kmeans)

#Step 4: Bootstrapping the Sharpe ratio

rf_daily <- 0.004 / 252

sharpe <- function(r) {
  (mean(r) - rf_daily) / sd(r) * sqrt(252)
}

sector_cols <- setdiff(names(sector_wide), "date")

sharpe_obs <- sector_wide |>
  select(all_of(sector_cols)) |>
  map_dbl(sharpe)
round(sharpe_obs, 2)

set.seed(226)

ndays <- nrow(sector_wide)
num_samp <- 5000

boot_sharpe <- matrix(NA, nrow = num_samp, ncol = length(sector_cols))
colnames(boot_sharpe) <- sector_cols

for (i in 1:num_samp) {
  bootsample <- slice_sample(sector_wide, n = ndays, replace = TRUE)
  boot_sharpe[i, ] <- bootsample |>
    select(all_of(sector_cols)) |>
    map_dbl(sharpe)
}
boot_sharpe <- as.data.frame(boot_sharpe)
head(boot_sharpe)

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

mean(boot_sharpe$tech_minus_energy > 0)

sector_wide |>
  select(all_of(sector_cols)) |>
  map_dbl(function(r) cor(r[-1], r[-length(r)])) |>
  round(3)
